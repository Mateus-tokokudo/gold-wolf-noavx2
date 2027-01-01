//! Graphics pipelines from the title's PSO streams, with programs this
//! runtime compiles (`spirv`), bound through the shared native set; and
//! their draws.
//!
//! Interface rows link by semantic: a vertex attribute row to the input
//! layout element of its semantic, a pixel input row to the vertex output
//! row of its semantic (the pixel program's locations are moved to match).

use std::{
    collections::BTreeSet,
    ffi::CStr,
    ptr,
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use anyhow::{Context, Result, bail, ensure};
use ash::vk;
use smallvec::SmallVec;

use crate::{com::Ref, gpu::Gpu, record::Recording};

use super::super::{
    Device, List,
    bindless::{CompileTarget, ComputeCompiler, GraphicsVariants, Images, Keep, OwnedPipeline, Prepared, Shared, VariantFlags, VariantSlot, resolve_push},
    descriptors::Attachment,
    held::Held,
    reach::Reach,
};
use super::{Arguments, Range, Scissor, Viewport, scissor_rect};

pub(in crate::direct) mod deferred;
pub(crate) mod late;
pub(crate) mod tiny_capture;
pub(in crate::direct) mod town_probe;

/// Enable Extended Dynamic State 1/2/3 pipeline deduplication for graphics PSOs.
/// Set `OLDWOLF_GFX_EDS=0` to revert to static raster/blend/depth/stencil PSOs.
pub(crate) fn eds_enabled(gpu: &Gpu) -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    let on = *ENV.get_or_init(|| std::env::var_os("OLDWOLF_GFX_EDS").is_none_or(|v| v != "0"));
    on && gpu.eds3.is_some()
}

/// `OLDWOLF_FIXED_TARGETS=1`: a pipeline without depth has its state built in.
/// With live state the driver (AMD 25.8.1, Polaris) drew the last copy of
/// Series S with alpha-to-coverage once blended draws stood in front of it,
/// though nobody asks for it: only bright pixels of a 2x2 block were written.
fn fixed_state(rec: &super::precompile::RecordedGraphicsPso) -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    rec.dsv == 0 && !rec.mesh && *ENV.get_or_init(|| std::env::var_os("OLDWOLF_FIXED_TARGETS").is_some_and(|v| v == "1"))
}

/// Vertex formats: Vulkan format, bytes, integer (the attribute's shader
/// type becomes `uvec4`).
fn vertex_format(dxgi: u32) -> Result<(vk::Format, u32, bool)> {
    use vk::Format as F;
    Ok(match dxgi {
        2 => (F::R32G32B32A32_SFLOAT, 16, false),
        3 => (F::R32G32B32A32_UINT, 16, true),
        4 => (F::R32G32B32A32_SINT, 16, true),
        6 => (F::R32G32B32_SFLOAT, 12, false),
        7 => (F::R32G32B32_UINT, 12, true),
        8 => (F::R32G32B32_SINT, 12, true),
        10 => (F::R16G16B16A16_SFLOAT, 8, false),
        11 => (F::R16G16B16A16_UNORM, 8, false),
        12 => (F::R16G16B16A16_UINT, 8, true),
        13 => (F::R16G16B16A16_SNORM, 8, false),
        14 => (F::R16G16B16A16_SINT, 8, true),
        16 => (F::R32G32_SFLOAT, 8, false),
        17 => (F::R32G32_UINT, 8, true),
        18 => (F::R32G32_SINT, 8, true),
        24 => (F::A2B10G10R10_UNORM_PACK32, 4, false),
        25 => (F::A2B10G10R10_UINT_PACK32, 4, true),
        26 => (F::B10G11R11_UFLOAT_PACK32, 4, false),
        28 => (F::R8G8B8A8_UNORM, 4, false),
        30 => (F::R8G8B8A8_UINT, 4, true),
        31 => (F::R8G8B8A8_SNORM, 4, false),
        32 => (F::R8G8B8A8_SINT, 4, true),
        34 => (F::R16G16_SFLOAT, 4, false),
        35 => (F::R16G16_UNORM, 4, false),
        36 => (F::R16G16_UINT, 4, true),
        37 => (F::R16G16_SNORM, 4, false),
        38 => (F::R16G16_SINT, 4, true),
        41 => (F::R32_SFLOAT, 4, false),
        42 => (F::R32_UINT, 4, true),
        43 => (F::R32_SINT, 4, true),
        49 => (F::R8G8_UNORM, 2, false),
        50 => (F::R8G8_UINT, 2, true),
        51 => (F::R8G8_SNORM, 2, false),
        52 => (F::R8G8_SINT, 2, true),
        54 => (F::R16_SFLOAT, 2, false),
        56 => (F::R16_UNORM, 2, false),
        57 => (F::R16_UINT, 2, true),
        58 => (F::R16_SNORM, 2, false),
        59 => (F::R16_SINT, 2, true),
        61 => (F::R8_UNORM, 1, false),
        62 => (F::R8_UINT, 1, true),
        63 => (F::R8_SNORM, 1, false),
        64 => (F::R8_SINT, 1, true),
        87 => (F::B8G8R8A8_UNORM, 4, false),
        _ => bail!("vertex format {dxgi}"),
    })
}

struct VertexAttribute {
    location: u32,
    slot: u32,
    format: vk::Format,
    offset: u32,
}

/// Makes the attribute variables `vars` (float vec4, as compiled) integer
/// vectors: their loads and channel reads take the integer types, the
/// float-to-bits casts after them become copies.
fn integer_inputs(words: &mut [u32], vars: &[u32]) -> Result<()> {
    if vars.is_empty() {
        return Ok(());
    }
    // Pass 1: types.
    let (mut u32_ty, mut uvec4, mut ptr) = (None, None, None);
    let mut at = 5;
    while at < words.len() {
        let (n, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        ensure!(n > 0, "malformed module");
        match op {
            21 if words[at + 2] == 32 && words[at + 3] == 0 => u32_ty = Some(words[at + 1]),
            23 if Some(words[at + 2]) == u32_ty && words[at + 3] == 4 => {
                uvec4 = Some((words[at + 1], at));
            }
            32 if words[at + 2] == 1 && Some(words[at + 3]) == uvec4.map(|(id, _)| id) => {
                ptr = Some((words[at + 1], at));
            }
            _ => {}
        }
        at += n;
    }
    let u = u32_ty.context("no uint type")?;
    let (v, vector_at) = uvec4.context("no uvec4 type")?;
    let (p, pointer_at) = ptr.context("no input uvec4 pointer type")?;
    // Pass 2: the variables, their loads, channel reads and casts (each
    // defined after what it reads).
    let (mut loads, mut channels) = (Vec::new(), Vec::new());
    let mut first_input = None;
    let mut at = 5;
    while at < words.len() {
        let (n, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        match op {
            59 if words[at + 3] == 1 && vars.contains(&words[at + 2]) => {
                first_input.get_or_insert(at);
                words[at + 1] = p;
            }
            61 if vars.contains(&words[at + 3]) => {
                words[at + 1] = v;
                loads.push(words[at + 2]);
            }
            81 if loads.contains(&words[at + 3]) => {
                words[at + 1] = u;
                channels.push(words[at + 2]);
            }
            124 if words[at + 1] == u && channels.contains(&words[at + 3]) => {
                words[at] = (n as u32) << 16 | 83;
            }
            _ => {}
        }
        at += n;
    }
    let first_input = first_input.context("integer vertex inputs are missing from SPIR-V")?;
    // The generic shader can declare this pointer after its float inputs.
    // Keep its existing ID, but declare it before the first converted input.
    ensure!(vector_at < first_input, "integer vertex input vector type is declared too late");
    if pointer_at > first_input {
        let end = pointer_at + (words[pointer_at] >> 16) as usize;
        words[first_input..end].rotate_right(end - pointer_at);
    }
    Ok(())
}

/// One input layout element (`D3D12_INPUT_ELEMENT_DESC`).
#[derive(Clone, Debug, Hash)]
pub(crate) struct Element {
    pub(crate) name: String,
    pub(crate) index: u32,
    pub(crate) format: u32,
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) instance: bool,
}

/// The state a graphics PSO stream gives, with D3D12 defaults for what it
/// leaves out.
pub(in crate::direct) struct Desc<'a> {
    pub(in crate::direct) vs: &'a [u8],
    pub(in crate::direct) mesh: bool,
    pub(in crate::direct) ps: Option<&'a [u8]>,
    pub(in crate::direct) blend: [u32; 82],
    pub(in crate::direct) sample_mask: u32,
    pub(in crate::direct) raster: [u32; 11],
    pub(in crate::direct) depth: [u32; 13],
    pub(in crate::direct) depth_bounds: bool,
    pub(in crate::direct) inputs: Vec<Element>,
    pub(in crate::direct) topology: u32,
    pub(in crate::direct) formats: Vec<u32>,
    pub(in crate::direct) dsv: u32,
    pub(in crate::direct) samples: u32,
}

/// Whether the stencil test reads no bit that this draw writes, and leaves the
/// stencil alone where it fails.
fn tests_what_stays(face: &vk::StencilOpState) -> bool {
    face.compare_mask & face.write_mask == 0 && face.fail_op == vk::StencilOp::KEEP
}

/// Takes what means nothing out of the state: titles leave whatever was on
/// their stack in the blend of targets that are not there and in the padding
/// of the stencil masks, and each time it is another key for the same pipeline.
fn clean(desc: &mut Desc<'_>) {
    let own = desc.blend[1] != 0;
    for rt in 0..8 {
        let state = &mut desc.blend[2 + rt * 10..12 + rt * 10];
        if rt != 0 && (!own || rt >= desc.formats.len()) {
            state.copy_from_slice(&[0, 0, 2, 1, 1, 2, 1, 1, 4, 15]);
            continue;
        }
        state[9] &= 15;
        if state[0] == 0 {
            state[2..8].copy_from_slice(&[2, 1, 1, 2, 1, 1]);
        }
        if state[1] == 0 {
            state[8] = 4;
        }
    }
    desc.depth[4] &= 0xffff;
}

fn words<const N: usize>(record: &[u8], at: usize) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(record[at + 4 * i..at + 4 * i + 4].try_into().unwrap()))
}

/// The graphics state of a PSO stream; `None` for a stream with no vertex
/// program.
pub(in crate::direct) fn parse(data: &[u8]) -> Result<Option<Desc<'_>>> {
    parse_with_root(data, &mut 0)
}

pub(in crate::direct) fn parse_with_root<'a>(data: &'a [u8], root: &mut usize) -> Result<Option<Desc<'a>>> {
    let mut blend = [0u32; 82];
    for rt in 0..8 {
        // Blend off, ONE/ZERO/ADD, all channels written.
        let at = 2 + rt * 10;
        blend[at + 2..at + 8].copy_from_slice(&[2, 1, 1, 2, 1, 1]);
        blend[at + 8] = 4;
        blend[at + 9] = 15;
    }
    let mut desc = Desc {
        vs: &[],
        mesh: false,
        ps: None,
        blend,
        sample_mask: u32::MAX,
        // Solid, cull back, clockwise front, depth clip.
        raster: [3, 3, 0, 0, 0, 0, 1, 0, 0, 0, 0],
        // Depth on, write all, LESS, stencil off with KEEP/ALWAYS.
        depth: [1, 1, 2, 0, 0xffff, 1, 1, 1, 8, 1, 1, 1, 8],
        depth_bounds: false,
        inputs: Vec::new(),
        topology: 0,
        formats: Vec::new(),
        dsv: 0,
        samples: 1,
    };
    let mut at = 0;
    let mut vs = false;
    while at < data.len() {
        let tag = u32::from_le_bytes(data.get(at..at + 4).context("truncated stream tag")?.try_into().unwrap());
        let length = match tag {
            0 => 16,
            1..=6 | 12 | 19 | 23 | 24 => 24,
            7 | 15 => 40,
            8 => 336,
            10 => 48,
            11 => 56,
            17 => 16,
            21 => 64,
            22 => 32,
            9 | 13 | 14 | 16 | 18 | 20 => 8,
            _ => bail!("unknown pipeline subobject {tag} at byte {at}"),
        };
        let r = data.get(at..at + length).context("truncated pipeline subobject")?;
        let u64_at = |i: usize| u64::from_le_bytes(r[i..i + 8].try_into().unwrap());
        let code = || -> &[u8] {
            let (p, n) = (u64_at(8) as usize, u64_at(16) as usize);
            if p == 0 || n == 0 {
                &[]
            } else {
                // SAFETY: the title's bytecode, live through creation.
                unsafe { std::slice::from_raw_parts(ptr::with_exposed_provenance(p), n) }
            }
        };
        match tag {
            0 => *root = u64_at(8) as usize,
            1 => {
                desc.vs = code();
                vs = !desc.vs.is_empty();
            }
            2 => desc.ps = Some(code()).filter(|c| !c.is_empty()),
            3..=5 if !code().is_empty() => bail!("tessellation or geometry stage"),
            8 => desc.blend = words(r, 4),
            9 => desc.sample_mask = words::<1>(r, 4)[0],
            10 => desc.raster = words(r, 4),
            11 => desc.depth = words(r, 4),
            21 => {
                desc.depth = words(r, 4);
                desc.depth_bounds = words::<1>(r, 56)[0] != 0;
            }
            12 => {
                let (p, n) = (u64_at(8) as usize, u32::from_le_bytes(r[16..20].try_into().unwrap()) as usize);
                ensure!(n <= 32 && (n == 0 || p != 0), "invalid input layout");
                let mut appended = [0u32; 32];
                for i in 0..n {
                    // SAFETY: `n` elements of 32 bytes at `p`, live through creation.
                    let e: [u8; 32] = unsafe { ptr::with_exposed_provenance::<[u8; 32]>(p).add(i).read_unaligned() };
                    let name_ptr = u64::from_le_bytes(e[0..8].try_into().unwrap()) as usize;
                    ensure!(name_ptr != 0, "input element without a semantic");
                    let name = unsafe { CStr::from_ptr(ptr::with_exposed_provenance(name_ptr)) }.to_string_lossy().into_owned();
                    let [index, format, slot, offset, class, _rate] = words::<6>(&e, 8);
                    ensure!(slot < 32, "input slot {slot}");
                    let offset = if offset == u32::MAX { appended[slot as usize] } else { offset };
                    let size = vertex_format(format).map_or(16, |f| f.1);
                    appended[slot as usize] = offset + size;
                    desc.inputs.push(Element { name, index, format, slot, offset, instance: class == 1 });
                }
            }
            14 => desc.topology = words::<1>(r, 4)[0],
            15 => {
                let w = words::<9>(r, 4);
                ensure!(w[8] <= 8, "{} render targets", w[8]);
                desc.formats = w[..w[8] as usize].to_vec();
            }
            16 => desc.dsv = words::<1>(r, 4)[0],
            17 => desc.samples = words::<1>(r, 4)[0],
            7 if u64_at(8) != 0 => bail!("stream output"),
            23 if !code().is_empty() => {
                super::super::mesh::stream_stage(tag, code());
                bail!("amplification pipeline");
            }
            24 if !code().is_empty() => {
                super::super::mesh::stream_stage(tag, code());
                ensure!(super::super::mesh::configured(), "mesh pipeline");
                ensure!(!desc.mesh && !vs, "multiple graphics geometry stages");
                desc.mesh = true;
                desc.vs = code();
            }
            _ => {}
        }
        at += length;
    }
    ensure!(!desc.mesh || !vs, "mesh pipeline also has a vertex program");
    if crate::live::on(crate::live::Id::KeyClean) {
        clean(&mut desc);
    }
    Ok((vs || desc.mesh).then_some(desc))
}

/// `(register, semantic, index)` of a signature part's elements, system
/// values left out.
fn signature(container: &[u8], part: victory_shader::FourCC) -> Result<Vec<(u32, String, u32)>> {
    let c = victory_shader::Container::parse(container).map_err(|e| anyhow::anyhow!("{e}"))?;
    let Some(p) = c.part(part) else { return Ok(Vec::new()) };
    let d = p.data;
    let w = |i: usize| -> Result<u32> {
        Ok(u32::from_le_bytes(d.get(i..i + 4).context("truncated signature")?.try_into().unwrap()))
    };
    let (count, first) = (w(0)? as usize, w(4)? as usize);
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let e = first + 32 * k;
        let (name_at, index, system, register) = (w(e + 4)? as usize, w(e + 8)?, w(e + 12)?, w(e + 20)?);
        if system != 0 {
            continue;
        }
        let name = d.get(name_at..).context("signature name")?;
        let end = name.iter().position(|&b| b == 0).context("unterminated semantic")?;
        out.push((register, String::from_utf8_lossy(&name[..end]).into_owned(), index));
    }
    Ok(out)
}

fn semantic(sig: &[(u32, String, u32)], row: u32) -> Option<(&str, u32)> {
    sig.iter().find(|e| e.0 == row).map(|e| (e.1.as_str(), e.2))
}

/// Moves `Location` decorations of variables by id.
fn relocate(words: &mut [u32], moved: &[(u32, u32)]) {
    let mut at = 5;
    while at < words.len() {
        let (count, opcode) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if count == 0 {
            break;
        }
        if opcode == 71
            && count >= 4
            && words[at + 2] == 30
            && let Some(&(_, to)) = moved.iter().find(|m| m.0 == words[at + 1])
        {
            words[at + 3] = to;
        }
        at += count;
    }
}

/// A8 targets live as R8: each fragment's alpha for location `l` is
/// copied to its red before every return (D3D writes alpha there).
fn alpha_to_red(words: &mut Vec<u32>, locations: &[u32]) -> Result<()> {
    if locations.is_empty() {
        return Ok(());
    }
    let (mut float, mut uint, mut ptr) = (None, None, None);
    let (mut c0, mut c3) = (None, None);
    let mut located: Vec<(u32, u32)> = Vec::new();
    let mut outputs: Vec<u32> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let (n, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        ensure!(n > 0, "malformed module");
        match op {
            71 if words[at + 2] == 30 => located.push((words[at + 1], words[at + 3])),
            22 if words[at + 2] == 32 => float = Some(words[at + 1]),
            21 if words[at + 2] == 32 && words[at + 3] == 0 => uint = Some(words[at + 1]),
            32 if words[at + 2] == 3 && Some(words[at + 3]) == float => ptr = Some(words[at + 1]),
            43 if Some(words[at + 1]) == uint && words[at + 3] == 0 => c0 = Some(words[at + 2]),
            43 if Some(words[at + 1]) == uint && words[at + 3] == 3 => c3 = Some(words[at + 2]),
            59 if words[at + 3] == 3 => outputs.push(words[at + 2]),
            _ => {}
        }
        at += n;
    }
    let (float, ptr, c0, c3) = (
        float.context("no float type")?,
        ptr.context("no output float pointer")?,
        c0.context("no uint 0")?,
        c3.context("no uint 3")?,
    );
    let vars: Vec<u32> = located
        .iter()
        .filter(|(id, l)| locations.contains(l) && outputs.contains(id))
        .map(|&(id, _)| id)
        .collect();
    let mut out = Vec::with_capacity(words.len() + 32);
    out.extend_from_slice(&words[..5]);
    let mut next = words[3];
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if words[at] & 0xffff == 253 {
            for &var in &vars {
                let (a, v, b) = (next, next + 1, next + 2);
                next += 3;
                out.extend_from_slice(&[5 << 16 | 65, ptr, a, var, c3, 4 << 16 | 61, float, v, a]);
                out.extend_from_slice(&[5 << 16 | 65, ptr, b, var, c0, 3 << 16 | 62, b, v]);
            }
        }
        out.extend_from_slice(&words[at..at + n]);
        at += n;
    }
    out[3] = next;
    *words = out;
    Ok(())
}

/// Rewrites a fragment shader's `SV_Target1` (`Location 1` Output variable) into
/// Vulkan dual-source blending (`Location 0, Index 1`), and annotates `Location 0`
/// with explicit `Index 0`.
fn dual_src_output(words: &mut Vec<u32>) -> Result<()> {
    let mut outputs: Vec<u32> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let (n, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        ensure!(n > 0, "malformed module");
        if op == 59 && n >= 4 && words[at + 3] == 3 {
            outputs.push(words[at + 2]);
        }
        at += n;
    }
    if outputs.is_empty() {
        return Ok(());
    }
    let mut has_loc1 = false;
    let mut at = 5;
    while at < words.len() {
        let (n, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if op == 71 && n >= 4 && outputs.contains(&words[at + 1]) {
            if words[at + 2] == 32 {
                return Ok(());
            }
            if words[at + 2] == 30 && words[at + 3] == 1 {
                has_loc1 = true;
            }
        }
        at += n;
    }
    if !has_loc1 {
        return Ok(());
    }
    let mut out = Vec::with_capacity(words.len() + 8);
    out.extend_from_slice(&words[..5]);
    let mut at = 5;
    while at < words.len() {
        let (n, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if op == 71 && n >= 4 && words[at + 2] == 30 && outputs.contains(&words[at + 1]) {
            let var = words[at + 1];
            match words[at + 3] {
                0 => {
                    out.extend_from_slice(&words[at..at + n]);
                    out.extend_from_slice(&[(4 << 16) | 71, var, 32, 0]);
                }
                1 => {
                    out.extend_from_slice(&[(4 << 16) | 71, var, 30, 0]);
                    out.extend_from_slice(&[(4 << 16) | 71, var, 32, 1]);
                }
                _ => out.extend_from_slice(&words[at..at + n]),
            }
        } else {
            out.extend_from_slice(&words[at..at + n]);
        }
        at += n;
    }
    *words = out;
    Ok(())
}

fn is_dual_src_factor(factor: vk::BlendFactor) -> bool {
    matches!(
        factor,
        vk::BlendFactor::SRC1_COLOR
            | vk::BlendFactor::ONE_MINUS_SRC1_COLOR
            | vk::BlendFactor::SRC1_ALPHA
            | vk::BlendFactor::ONE_MINUS_SRC1_ALPHA
    )
}

fn blend_factor(v: u32) -> Result<vk::BlendFactor> {
    use vk::BlendFactor as B;
    Ok(match v {
        1 => B::ZERO,
        2 => B::ONE,
        3 => B::SRC_COLOR,
        4 => B::ONE_MINUS_SRC_COLOR,
        5 => B::SRC_ALPHA,
        6 => B::ONE_MINUS_SRC_ALPHA,
        7 => B::DST_ALPHA,
        8 => B::ONE_MINUS_DST_ALPHA,
        9 => B::DST_COLOR,
        10 => B::ONE_MINUS_DST_COLOR,
        11 => B::SRC_ALPHA_SATURATE,
        14 => B::CONSTANT_COLOR,
        15 => B::ONE_MINUS_CONSTANT_COLOR,
        16 => B::SRC1_COLOR,
        17 => B::ONE_MINUS_SRC1_COLOR,
        18 => B::SRC1_ALPHA,
        19 => B::ONE_MINUS_SRC1_ALPHA,
        20 => B::CONSTANT_ALPHA,
        21 => B::ONE_MINUS_CONSTANT_ALPHA,
        _ => bail!("blend factor {v}"),
    })
}

fn blend_op(v: u32) -> Result<vk::BlendOp> {
    use vk::BlendOp as B;
    Ok(match v {
        1 => B::ADD,
        2 => B::SUBTRACT,
        3 => B::REVERSE_SUBTRACT,
        4 => B::MIN,
        5 => B::MAX,
        _ => bail!("blend op {v}"),
    })
}

fn stencil_face(w: &[u32]) -> vk::StencilOpState {
    let op = |v: u32| vk::StencilOp::from_raw(v.saturating_sub(1) as i32);
    vk::StencilOpState {
        fail_op: op(w[0]),
        depth_fail_op: op(w[1]),
        pass_op: op(w[2]),
        compare_op: vk::CompareOp::from_raw(w[3].saturating_sub(1) as i32),
        ..Default::default()
    }
}

/// One stage's push words and static table reads.
#[derive(Clone)]
pub(in crate::direct) struct StageUse {
    pub(in crate::direct) push: Vec<crate::spirv::lower::PushWord>,
    pub(in crate::direct) base: u32,
    pub(in crate::direct) table_uses: Vec<(u32, u32)>,
}

/// What `vkCreateGraphicsPipelines` needs, shared between runtime and offline
/// `oldwolf.exe precompile` so cached pipelines match 100%.
pub(crate) struct GraphicsRecipe {
    // Per PSO, never looked up when emitting an ordinary draw.
    tiny: Option<Box<tiny_capture::Binaries>>,
    vk_key: [u8; 32],
    /// See [`Self::is_quarantined`].
    quarantined: OnceLock<bool>,
    /// See [`Self::needs_noopt`].
    needs_noopt: OnceLock<bool>,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) vs: Arc<Prepared>,
    pub(crate) ps: Option<Arc<Prepared>>,
    pub(crate) mesh_replay: Option<crate::spirv::lower::mesh::Replay>,
    /// Attribute variables made integer vectors.
    integer: Vec<u32>,
    /// Pixel input variables moved to the vertex output rows.
    moved: Vec<(u32, u32)>,
    missing_outputs: Vec<u32>,
    bindings: Vec<vk::VertexInputBindingDescription>,
    attributes: Vec<vk::VertexInputAttributeDescription>,
    raster: vk::PipelineRasterizationStateCreateInfo<'static>,
    sample_mask: u32,
    alpha_to_coverage: bool,
    blend: Vec<vk::PipelineColorBlendAttachmentState>,
    depth: vk::PipelineDepthStencilStateCreateInfo<'static>,
    colors: Vec<vk::Format>,
    depth_format: vk::Format,
    stencil_format: vk::Format,
    depth_bounds: bool,
    /// A rectangle list (topology type 19): completed by a geometry program.
    rect: bool,
    /// Target locations that are A8 (kept as R8).
    alpha: Vec<u32>,
    /// Target 0 is R9G9B9E5, drawn as its bits (`image::draws_shared_exponent`).
    shared_exponent: bool,
    /// Attachment 0 uses dual-source blending (`SRC1_*`); PS `Location 1` is
    /// patched to `Location 0, Index 1` and blend state is baked statically.
    dual_src: bool,
    /// Whether EDS 1/2/3 dynamic states are enabled on this Vulkan pipeline.
    eds: bool,
    /// `OLDWOLF_PS_EARLY_Z`: PS, depth/stencil attachment, no alpha-to-coverage;
    /// the PS gets `EarlyFragmentTests` if its module allows it.
    early_z: bool,
    /// Early tests although the PS kills: this pipeline writes no depth/stencil.
    early_z_kill: bool,
    /// The PS kills and depth is written: tests before and after the shader.
    early_late_kill: bool,
    /// The console tests before this PS, whatever it writes (`early_z::console_early`).
    console_early: bool,
    vertex_usage: bool,
    vertex_usage_v2: bool,
    direct_marks: bool,
    /// `GPU_SHADER_CLEANUP`: bit-exact SPIR-V cleanup + `direct_marks` fallback on `apply_v2 == None`.
    gpu_shader_cleanup: bool,
    /// Written depth lies on one side of the triangle's (`early_z::bound`).
    depth_bound: Option<super::super::early_z::Bound>,
    /// Key before the early-Z rekey: the world PSO list stays valid across
    /// `OLDWOLF_PS_EARLY_Z` on/off.
    world_key: [u8; 32],
}

/// A rendering scope, for a frame dump.
fn scope_text(first: &NativeDraw, layers: u32) -> String {
    use std::fmt::Write;
    let mut text = format!("{}x{} l{layers}", first.extent.width, first.extent.height);
    for view in &first.colors {
        let _ = write!(text, " c{}@{:x}", view.image().format.as_raw(), vk::Handle::as_raw(view.image().image) & 0xfffff);
    }
    if let Some(view) = &first.depth {
        let _ = write!(text, " d{}@{:x}", view.image().format.as_raw(), vk::Handle::as_raw(view.image().image) & 0xfffff);
    }
    text
}

impl NativeGraphics {
    /// Whether the picture shows which of two triangles of a draw came first.
    /// Where the nearest one stays, whatever is drawn before or after it, only
    /// two at the very same depth do. A stencil that counts sees how many were
    /// nearest for a while, and so does a pixel shader that writes memory.
    fn shows_order(&self) -> bool {
        let recipe = &self.vk.recipe;
        let (test, write, op, blend) = match &self.dyn_state {
            Some(s) => (
                s.depth_test_enable, s.depth_write_enable, s.depth_compare_op,
                s.color_blend_enables.contains(&vk::TRUE),
            ),
            None => (
                recipe.depth.depth_test_enable == vk::TRUE, recipe.depth.depth_write_enable == vk::TRUE,
                recipe.depth.depth_compare_op, false,
            ),
        };
        use vk::CompareOp as Op;
        let nearest = write && matches!(op, Op::LESS | Op::LESS_OR_EQUAL | Op::GREATER | Op::GREATER_OR_EQUAL);
        let (stencil, faces) = match &self.dyn_state {
            Some(s) => (s.stencil_test_enable, [s.stencil_front, s.stencil_back]),
            None => (recipe.depth.stencil_test_enable == vk::TRUE, [recipe.depth.front, recipe.depth.back]),
        };
        let counts = stencil && faces.iter().flat_map(|f| [f.fail_op, f.depth_fail_op, f.pass_op]).any(|op| {
            !matches!(op, vk::StencilOp::KEEP | vk::StencilOp::ZERO | vk::StencilOp::REPLACE)
        });
        let writes = recipe.ps.as_ref().and_then(|ps| ps.buffer_effects.get()).is_some_and(|e| e.may_write_any());
        blend
            || counts
            || writes
            || recipe.dual_src
            || self.dyn_state.is_none() && recipe.blend.iter().any(|b| b.blend_enable == vk::TRUE)
            || !test
            || !(nearest || op == Op::EQUAL)
    }

    /// What decides whether draws of this pipeline may change places.
    fn state_text(&self) -> String {
        let r = &self.vk.recipe;
        let d = &r.depth;
        format!(
            "z{}{}{} s{} b{} a{} {}",
            d.depth_test_enable, d.depth_write_enable, d.depth_compare_op.as_raw(), d.stencil_test_enable,
            r.blend.iter().any(|b| b.blend_enable != 0) as u8, r.alpha_to_coverage as u8,
            if r.console_early { "console" } else if r.early_z { "early" } else { "late" },
        )
    }
}

impl GraphicsRecipe {
    pub(crate) fn world_key(&self) -> [u8; 32] {
        self.world_key
    }

    pub(crate) fn crash_key(&self) -> blake3::Hash {
        crate::pipeline_journal::graphics_key(&self.vk_key)
    }

    /// Whether the driver crashed on it in an earlier run. Asked for every
    /// draw; the list is read once at the start, so the answer stays.
    pub(crate) fn is_quarantined(&self) -> Result<bool> {
        if let Some(&known) = self.quarantined.get() {
            return Ok(known);
        }
        let answer = crate::pipeline_journal::quarantined(self.crash_key())?;
        Ok(*self.quarantined.get_or_init(|| answer))
    }

    /// Whether an earlier optimized compile crashed inside the driver, so this
    /// pipeline must be probed and built with `DISABLE_OPTIMIZATION` and never
    /// upgraded to optimized.
    pub(crate) fn needs_noopt(&self) -> bool {
        *self.needs_noopt.get_or_init(|| {
            crate::pipeline_journal::needs_noopt(self.crash_key()).unwrap_or(false)
        })
    }

    pub(crate) fn word_count(&self) -> usize {
        self.vs.word_count() + self.ps.as_ref().map_or(0, |p| p.word_count())
    }
}

/// Per-PSO dynamic raster/blend/depth/stencil state emitted at draw time when
/// `OLDWOLF_GFX_EDS=1` deduplicates multiple D3D12 PSOs onto one Vulkan pipeline.
#[derive(Clone, Debug)]
struct DynamicState {
    polygon_mode: vk::PolygonMode,
    cull_mode: vk::CullModeFlags,
    front_face: vk::FrontFace,
    depth_bias_enable: bool,
    depth_bias_constant: f32,
    depth_bias_clamp: f32,
    depth_bias_slope: f32,
    sample_mask: u32,
    alpha_to_coverage: bool,
    color_blend_enables: Vec<vk::Bool32>,
    color_blend_equations: Vec<vk::ColorBlendEquationEXT>,
    color_write_masks: Vec<vk::ColorComponentFlags>,
    depth_test_enable: bool,
    depth_write_enable: bool,
    depth_compare_op: vk::CompareOp,
    depth_bounds_test_enable: bool,
    stencil_test_enable: bool,
    stencil_front: vk::StencilOpState,
    stencil_back: vk::StencilOpState,
}

enum GfxStage {
    Unbuilt,
    BuildingFast,
    FastReady(vk::Pipeline),
    Upgrading(vk::Pipeline),
    OptimizedReady(vk::Pipeline),
    Failed(String),
}

/// Shared Vulkan graphics pipeline handle (deduplicated across dynamic-state
/// variants when EDS 1/2/3 is enabled), with fast-first + background optimized
/// swap.
pub(in crate::direct) struct VkGraphicsHandle {
    variants: Option<Box<GraphicsVariants>>,
    /// With the second translation of the pixel program (`programs::short`), and
    /// whether that one draws while `SHORT_PIXEL_PROGRAMS` is on, or off.
    short: Option<(bool, Box<VariantSlot>)>,
    gpu: Arc<Gpu>,
    recipe: GraphicsRecipe,
    cache: Option<Arc<crate::pipeline_cache::SharedPipelineCache>>,
    shared: Option<Shared>,
    mesh_compute: std::sync::OnceLock<Result<vk::Pipeline, String>>,
    active: AtomicU64,
    stage: Mutex<GfxStage>,
    stage_cv: Condvar,
    retired_local: Mutex<Vec<vk::Pipeline>>,
    counted: AtomicBool,
    queued: AtomicBool,
    demanded: AtomicBool,
    upgrade_queued: AtomicBool,
    /// Cached early-Z verdict code (u8::MAX = unpopulated), avoids global mutex
    /// lookup in `early_z::describe` on every draw when markers are on.
    early_z_code: std::sync::atomic::AtomicU8,
    /// The neutral pipeline of `PIPE_BREAK` for these attachments.
    pipe_break: [OnceLock<Option<vk::Pipeline>>; 2],
    name: String,
}

impl Drop for VkGraphicsHandle {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        if let Some(Ok(pipeline)) = self.mesh_compute.get() {
            unsafe { d.destroy_pipeline(*pipeline, None) };
        }
        let st = self.stage.get_mut().unwrap_or_else(|e| e.into_inner());
        match *st {
            GfxStage::FastReady(p) | GfxStage::Upgrading(p) | GfxStage::OptimizedReady(p) => {
                unsafe { d.destroy_pipeline(p, None) };
            }
            _ => {}
        }
        for p in self.retired_local.get_mut().unwrap_or_else(|e| e.into_inner()).drain(..) {
            unsafe { d.destroy_pipeline(p, None) };
        }
    }
}

/// What the pipelines of this file leave to the command buffer. `blend`: the
/// blend state and write masks as well, with `eds`.
pub(super) fn dynamic_states(gpu: &Gpu, eds: bool, blend: bool, strides: bool, depth_bounds: bool) -> Vec<vk::DynamicState> {
    let mut states = vec![
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::PRIMITIVE_TOPOLOGY,
        vk::DynamicState::BLEND_CONSTANTS,
        vk::DynamicState::STENCIL_REFERENCE,
    ];
    if strides {
        states.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
    }
    if eds {
        states.extend_from_slice(&[
            vk::DynamicState::CULL_MODE,
            vk::DynamicState::FRONT_FACE,
            vk::DynamicState::DEPTH_BIAS_ENABLE,
            vk::DynamicState::DEPTH_BIAS,
            vk::DynamicState::DEPTH_TEST_ENABLE,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::DEPTH_COMPARE_OP,
            vk::DynamicState::STENCIL_TEST_ENABLE,
            vk::DynamicState::STENCIL_OP,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
        ]);
        if gpu.depth_bounds {
            states.push(vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE);
            states.push(vk::DynamicState::DEPTH_BOUNDS);
        }
        let caps = gpu.eds3_caps;
        if caps.polygon_mode {
            states.push(vk::DynamicState::POLYGON_MODE_EXT);
        }
        if caps.sample_mask {
            states.push(vk::DynamicState::SAMPLE_MASK_EXT);
        }
        if caps.alpha_to_coverage {
            states.push(vk::DynamicState::ALPHA_TO_COVERAGE_ENABLE_EXT);
        }
        if blend {
            states.push(vk::DynamicState::COLOR_BLEND_ENABLE_EXT);
            states.push(vk::DynamicState::COLOR_BLEND_EQUATION_EXT);
            states.push(vk::DynamicState::COLOR_WRITE_MASK_EXT);
        }
    } else if depth_bounds {
        states.push(vk::DynamicState::DEPTH_BOUNDS);
    }
    states
}

/// Creates a Vulkan graphics pipeline from `recipe` with `flags`. Shared by
/// runtime and offline `precompile` so pipeline keys match 100% in `vkpso`.
pub(crate) fn create_vk_graphics_pipeline(
    gpu: &Gpu,
    r: &GraphicsRecipe,
    vk_cache: vk::PipelineCache,
    flags: vk::PipelineCreateFlags,
) -> std::result::Result<(vk::Pipeline, bool), (vk::Result, anyhow::Error)> {
    create_graphics_variant(gpu, r, vk_cache, flags, VariantFlags::default(), None)
}

fn create_graphics_variant(
    gpu: &Gpu,
    r: &GraphicsRecipe,
    vk_cache: vk::PipelineCache,
    flags: vk::PipelineCreateFlags,
    variant: VariantFlags,
    // Another translation of the pixel program, in the place of the recipe's.
    // With where its root words stand in that one (`Prepared::fits`).
    short: Option<(&Prepared, &[(u32, u32)])>,
) -> std::result::Result<(vk::Pipeline, bool), (vk::Result, anyhow::Error)> {
    let d = &gpu.device;
    let mut vs_words = if let Some(replay) = r.mesh_replay {
        replay.vertex_shader(&r.vs.io_vars)
    } else {
        r.vs.load_words()
            .map_err(|e| (vk::Result::ERROR_UNKNOWN, anyhow::Error::msg(e)))?
    };
    integer_inputs(&mut vs_words, &r.integer)
        .and_then(|()| crate::spirv::validation::add_vertex_outputs(&mut vs_words, &r.missing_outputs))
        .map_err(|e| (vk::Result::ERROR_UNKNOWN, e))?;
    // The other translation names its variables anew and may order them anew.
    // Each place holds one of them, or `Prepared::fits` had said no.
    let moved: Vec<(u32, u32)> = match (short, r.ps.as_deref()) {
        (Some((short, _)), Some(first)) => r
            .moved
            .iter()
            .filter_map(|&(id, to)| {
                let at = first.io_vars.iter().find(|v| v.0 == id)?;
                Some((short.io_vars.iter().find(|v| (v.1, v.2) == (at.1, at.2))?.0, to))
            })
            .collect(),
        _ => r.moved.clone(),
    };
    let mut marks_changed = false;
    let mut tiled_light_changed = false;
    let mut ps_words = short
        .or(r.ps.as_deref().map(|p| (p, &[][..])))
        .map(|(p, roots)| {
            let mut w = p.load_words().map_err(anyhow::Error::msg)?;
            ensure!(roots.is_empty() || super::super::bindless::remap_push_indices(&mut w, roots), "a root word it reads has no place");
            relocate(&mut w, &moved);
            alpha_to_red(&mut w, &r.alpha)?;
            if r.shared_exponent {
                crate::picture::e5_pack(&mut w);
            }
            if r.dual_src {
                dual_src_output(&mut w)?;
            }
            if r.vertex_usage_v2 {
                let hoisted = super::super::early_z::vertex_usage::apply_v2(&mut vs_words, &mut w);
                if let Some(side) = r.depth_bound {
                    super::super::early_z::apply_bound(&mut w, side);
                } else if r.early_z
                    && hoisted != Some(super::super::early_z::vertex_usage::HoistOutcome::FullKill)
                {
                    super::super::early_z::apply_for_pipeline(&mut w, r.vk_key, r.early_z_kill);
                }
                if r.direct_marks
                    && (hoisted == Some(super::super::early_z::vertex_usage::HoistOutcome::Partial)
                        || ((r.gpu_shader_cleanup || variant.marks) && hoisted.is_none()))
                {
                    if variant.marks {
                        let (d, dd) = super::super::early_z::direct_marks::apply_dedup_expanded(&mut w);
                        marks_changed = d + dd > 0;
                    } else {
                        super::super::early_z::direct_marks::apply_dedup(&mut w);
                    }
                }
            } else if r.vertex_usage {
                // On failure neither stage changes. No forced early execution mode.
                let _ = super::super::early_z::vertex_usage::apply(&mut vs_words, &mut w);
            } else if let Some(side) = r.depth_bound {
                super::super::early_z::apply_bound(&mut w, side);
            } else if r.early_late_kill && super::super::early_z::apply_both(&mut w) {
            } else if r.early_z {
                super::super::early_z::apply_for_pipeline(&mut w, r.vk_key, r.early_z_kill);
            }
            if !r.vertex_usage_v2 {
                if variant.marks
                    && !r.vertex_usage
                    && !r.colors.is_empty()
                    && super::super::early_z::direct_marks::enabled()
                {
                    let (d, dd) = super::super::early_z::direct_marks::apply_dedup_expanded(&mut w);
                    marks_changed = d + dd > 0;
                } else if r.direct_marks {
                    super::super::early_z::direct_marks::apply(&mut w);
                }
            }
            if variant.tiled_light {
                tiled_light_changed = super::super::tiled_light_opt::apply(&mut w).changed();
            }
            if r.console_early {
                super::super::early_z::force(&mut w);
            }
            Ok::<_, anyhow::Error>(w)
        })
        .transpose()
        .map_err(|e| (vk::Result::ERROR_UNKNOWN, e))?;
    if crate::gpu::validation_fixes() && !gpu.shader_resource_min_lod
        && std::iter::once(vs_words.as_slice()).chain(ps_words.as_deref())
            .any(crate::spirv::validation::needs_min_lod)
    {
        let error = vk::Result::ERROR_FEATURE_NOT_PRESENT;
        return Err((error, anyhow::anyhow!("graphics shader requires shaderResourceMinLod")));
    }
    let module = |words: &[u32]| unsafe {
        d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
    };
    let tiny = r.tiny.as_ref().zip(ps_words.as_ref())
        .map(|(b, ps)| (b, vs_words.clone(), ps.clone()));
    let mut forwarded = 0;
    let mut saved = 0;
    for words in std::iter::once(&mut vs_words).chain(ps_words.iter_mut()) {
        if variant.packed {
            forwarded += super::super::packed_fields::forward(words);
        }
        if variant.uniform {
            saved += gpu.buffer_views.bound_uniform(words);
        } else {
            gpu.buffer_views.bound(words);
        }
    }
    let any_change = marks_changed
        || tiled_light_changed
        || (variant.uniform && saved > 0)
        || (variant.packed && forwarded > 0);
    if variant.slot_index().is_some() && !any_change {
        return Err((vk::Result::ERROR_UNKNOWN, anyhow::anyhow!("no variant changes")));
    }
    if r.gpu_shader_cleanup {
        super::super::gpu_fps::cleanup_spirv(&mut vs_words);
        if let Some(words) = &mut ps_words {
            super::super::gpu_fps::cleanup_spirv(words);
        }
    }
    let layout = gpu.buffer_views.layout_for(gpu, r.layout, &[&vs_words, ps_words.as_deref().unwrap_or_default()])
        .map_err(|e| (vk::Result::ERROR_UNKNOWN, e))?;
    let vsm = module(&vs_words).map_err(|e| (e, anyhow::Error::from(e)))?;
    let tiny = tiny.map(|(b, vs, ps)| (b, vs, ps, vs_words, ps_words.clone().unwrap()));
    // Rectangle lists: the geometry program over the vertex outputs.
    let gs_words = r.rect.then(|| {
        let rows: Vec<u32> = r.vs.io_vars.iter().filter(|v| !v.1).map(|v| v.2)
            .chain(r.missing_outputs.iter().copied()).collect();
        crate::spirv::rect::rect_list_gs(&rows)
    });
    let mut modules = vec![vsm];
    let mut stages = vec![
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vsm)
            .name(c"main"),
    ];
    for (words, stage) in [
        (gs_words.as_deref(), vk::ShaderStageFlags::GEOMETRY),
        (ps_words.as_deref(), vk::ShaderStageFlags::FRAGMENT),
    ] {
        let Some(words) = words else { continue };
        match module(words) {
            Ok(m) => {
                modules.push(m);
                stages.push(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(stage)
                        .module(m)
                        .name(c"main"),
                );
            }
            Err(e) => {
                for m in modules {
                    unsafe { d.destroy_shader_module(m, None) };
                }
                return Err((e, anyhow::Error::from(e)));
            }
        }
    }
    drop(gs_words);
    drop(ps_words);

    let vertex = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&r.bindings)
        .vertex_attribute_descriptions(&r.attributes);
    let input = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    let caps = gpu.eds3_caps;
    let default_raster = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(r.raster.depth_clamp_enable != 0)
        .polygon_mode(if r.eds && caps.polygon_mode {
            vk::PolygonMode::FILL
        } else {
            r.raster.polygon_mode
        })
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::CLOCKWISE)
        .line_width(1.0);
    let raster = if r.eds { &default_raster } else { &r.raster };

    let mask_val = [if r.eds && caps.sample_mask {
        u32::MAX
    } else {
        r.sample_mask
    }];
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1)
        .sample_mask(&mask_val)
        .alpha_to_coverage_enable(if r.eds && caps.alpha_to_coverage {
            false
        } else {
            r.alpha_to_coverage
        });

    let use_dyn_blend = r.eds && !r.colors.is_empty() && caps.blend_full() && !r.dual_src;
    let default_blend: Vec<vk::PipelineColorBlendAttachmentState> = if use_dyn_blend {
        vec![
            vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA);
            r.colors.len()
        ]
    } else {
        Vec::new()
    };
    let blend_slice = if use_dyn_blend {
        &default_blend
    } else {
        &r.blend
    };
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(blend_slice);

    let default_depth = vk::PipelineDepthStencilStateCreateInfo::default();
    let depth = if r.eds { &default_depth } else { &r.depth };

    let states = dynamic_states(gpu, r.eds, use_dyn_blend, !crate::gpu::validation_fixes() || !r.bindings.is_empty(), r.depth_bounds);

    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&r.colors)
        .depth_attachment_format(r.depth_format)
        .stencil_attachment_format(r.stencil_format);
    let mut feedback = vk::PipelineCreationFeedback::default();
    let mut report =
        vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut feedback);
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags)
        .layout(layout)
        .stages(&stages)
        .vertex_input_state(&vertex)
        .input_assembly_state(&input)
        .viewport_state(&viewport)
        .rasterization_state(raster)
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .depth_stencil_state(depth)
        .dynamic_state(&dynamic)
        .push_next(&mut rendering);
    if vk_cache != vk::PipelineCache::null() {
        info = info.push_next(&mut report);
    }
    // A failure of an optional variant must never quarantine the original.
    let key = if variant.slot_index().is_some() {
        let mut hash = blake3::Hasher::new();
        hash.update(variant.key_tag());
        hash.update(&r.vk_key);
        *hash.finalize().as_bytes()
    } else if short.is_some() {
        let mut hash = blake3::Hasher::new();
        hash.update(b"short program v1");
        hash.update(&r.vk_key);
        *hash.finalize().as_bytes()
    } else {
        r.vk_key
    };
    let label = format!("graphics vk={}", blake3::Hash::from_bytes(key));
    let crash_key = crate::pipeline_journal::graphics_key(&key);
    let created = unsafe { crate::pipeline_journal::graphics(d, vk_cache, crash_key, &label, &info) };
    for m in modules {
        unsafe { d.destroy_shader_module(m, None) };
    }
    let (result, pipeline) = created.map_err(|error| (vk::Result::ERROR_UNKNOWN, error))?;
    if result == vk::Result::SUCCESS && pipeline != vk::Pipeline::null() {
        if let Some((b, vs, ps, driver_vs, driver_ps)) = tiny {
            b.remember(pipeline, flags, vs, ps, driver_vs, driver_ps);
        }
        let hit = feedback.flags.contains(
            vk::PipelineCreationFeedbackFlags::VALID
                | vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT,
        );
        Ok((pipeline, hit))
    } else {
        if pipeline != vk::Pipeline::null() {
            unsafe { d.destroy_pipeline(pipeline, None) };
        }
        let error = if result == vk::Result::SUCCESS { vk::Result::ERROR_UNKNOWN } else { result };
        Err((error, anyhow::Error::from(error).context("native graphics pipeline")))
    }
}

fn build_trace_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_TRACE_GRAPHICS_BUILDS").is_none_or(|v| v != "0"))
}

impl VkGraphicsHandle {
    fn trace_build(&self, phase: &str, reason: std::fmt::Arguments<'_>) {
        if !build_trace_enabled() {
            return;
        }
        static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
        let index = match phase {
            "queued" => 0,
            "started" => 1,
            "built" => 2,
            _ => 3,
        };
        let total = COUNTS[index].fetch_add(1, Ordering::Relaxed) + 1;
        eprintln!("oldwolf graphics build | phase={phase} total={total} vk={} {} words={} {reason}",
            blake3::Hash::from_bytes(self.recipe.vk_key), self.name, self.word_count());
    }

    fn ready(&self) -> bool {
        if self.active.load(Ordering::Acquire) != 0 {
            return true;
        }
        matches!(*self.stage.lock().unwrap_or_else(|e| e.into_inner()), GfxStage::Failed(_))
    }

    fn current_pipeline(&self) -> Option<vk::Pipeline> {
        let raw = self.active.load(Ordering::Acquire);
        (raw != 0).then(|| vk::Handle::from_raw(raw))
    }

    #[inline]
    fn cached_early_z_code(&self) -> u8 {
        let c = self.early_z_code.load(Ordering::Relaxed);
        if c != u8::MAX {
            return c;
        }
        let code = super::super::early_z::describe_code(&self.recipe.vk_key);
        self.early_z_code.store(code, Ordering::Relaxed);
        code
    }

    fn word_count(&self) -> usize {
        self.recipe.word_count()
    }

    fn mark_counted(&self) {
        if !self.counted.swap(true, Ordering::Relaxed) {
            crate::status::count(&crate::status::PIPELINES);
            crate::status::count(&crate::status::GFX_BUILT);
        }
    }

    fn retire_pipeline(&self, old: vk::Pipeline) {
        if old == vk::Pipeline::null() {
            return;
        }
        if let Some(shared) = &self.shared {
            shared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retired
                .push(Keep::Pipeline(OwnedPipeline::new(self.gpu.clone(), old)));
        } else {
            self.retired_local
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(old);
        }
    }

    fn compute_mesh_pipeline(&self, demand: bool) -> Result<vk::Pipeline> {
        self.mesh_compute
            .get_or_init(|| {
                let words = self.recipe.vs.load_words()?;
                let vk_cache = self
                    .cache
                    .as_ref()
                    .map_or(vk::PipelineCache::null(), |c| c.handle());
                if self.gpu.pipeline_cache_control && vk_cache != vk::PipelineCache::null()
                    && let Ok(p) = super::super::mesh::replay::create_pipeline(
                        &self.gpu,
                        self.recipe.layout,
                        vk_cache,
                        &words,
                        c"main",
                        vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
                    )
                {
                    if let Some(c) = &self.cache {
                        c.note_live_result(true);
                    }
                    return Ok(p);
                }
                let _permit = (!demand).then(|| crate::pipeline_cache::compile_limiter().acquire());
                let vk_cache = self.cache.as_ref().map_or(vk_cache, |cache| cache.compile_handle());
                let pipeline = super::super::mesh::replay::create_pipeline(
                    &self.gpu,
                    self.recipe.layout,
                    vk_cache,
                    &words,
                    c"main",
                    vk::PipelineCreateFlags::empty(),
                )
                .map_err(|e| format!("{e:#}"))?;
                if let Some(cache) = &self.cache {
                    cache.note_live_result(false);
                }
                Ok(pipeline)
            })
            .clone()
            .map_err(anyhow::Error::msg)
    }

    fn try_cache_hit(&self, demand: bool) -> std::result::Result<bool, ()> {
        if !self.gpu.pipeline_cache_control {
            return Err(());
        }
        let Some(cache) = &self.cache else {
            return Err(());
        };
        if self.recipe.mesh_replay.is_some() && self.compute_mesh_pipeline(demand).is_err() {
            return Err(());
        }
        let vk_cache = cache.handle();
        let force_noopt = self.recipe.needs_noopt();
        let first_probe = if force_noopt {
            vk::PipelineCreateFlags::DISABLE_OPTIMIZATION
                | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
        } else {
            vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
        };
        if let Ok((pipe, _)) = create_vk_graphics_pipeline(
            &self.gpu,
            &self.recipe,
            vk_cache,
            first_probe,
        ) {
            cache.note_live_result(true);
            let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(*st, GfxStage::BuildingFast | GfxStage::Unbuilt) {
                self.active.store(vk::Handle::as_raw(pipe), Ordering::Release);
                *st = GfxStage::OptimizedReady(pipe);
                self.mark_counted();
                self.stage_cv.notify_all();
                return Ok(true);
            }
            unsafe { self.gpu.device.destroy_pipeline(pipe, None) };
            return Ok(true);
        }
        if !force_noopt
            && crate::pipeline_cache::fast_pso_enabled()
            && let Ok((pipe, _)) = create_vk_graphics_pipeline(
                &self.gpu,
                &self.recipe,
                vk_cache,
                vk::PipelineCreateFlags::DISABLE_OPTIMIZATION
                    | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
            )
        {
            cache.note_live_result(true);
            let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(*st, GfxStage::BuildingFast | GfxStage::Unbuilt) {
                self.active.store(vk::Handle::as_raw(pipe), Ordering::Release);
                *st = GfxStage::FastReady(pipe);
                self.mark_counted();
                self.stage_cv.notify_all();
                return Ok(false);
            }
            unsafe { self.gpu.device.destroy_pipeline(pipe, None) };
            return Ok(false);
        }
        Err(())
    }

    fn build_initial(&self, wait_if_busy: bool, demand: bool) -> bool {
        if self.active.load(Ordering::Acquire) != 0 {
            return false;
        }
        {
            let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                match &*st {
                    GfxStage::Unbuilt => {
                        *st = GfxStage::BuildingFast;
                        break;
                    }
                    GfxStage::BuildingFast => {
                        if !wait_if_busy {
                            return false;
                        }
                        st = self.stage_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    GfxStage::FastReady(_) => return true,
                    GfxStage::Upgrading(_) | GfxStage::OptimizedReady(_) | GfxStage::Failed(_) => {
                        return false;
                    }
                }
            }
        }

        let started = std::time::Instant::now();
        self.trace_build("started", format_args!("demand={demand} tid={}", unsafe {
            windows_sys::Win32::System::Threading::GetCurrentThreadId()
        }));
        let replay = self.recipe.mesh_replay.is_some()
            .then(|| self.compute_mesh_pipeline(demand).map(|_| ()));
        if replay.as_ref().is_none_or(Result::is_ok) && let Ok(is_opt) = self.try_cache_hit(demand) {
            self.trace_build("built", format_args!("cache_only=true optimized={is_opt} ms={}", started.elapsed().as_millis()));
            return !is_opt;
        }

        let clock = std::time::Instant::now();
        let mode = crate::pipeline_cache::fast_pso_mode();
        let words = self.word_count();
        let is_giant = words >= crate::pipeline_cache::GIANT_WORDS;
        let force_noopt = self.recipe.needs_noopt();
        // On AMD 25.8.1, DISABLE_OPTIMIZATION is slower than optimized for <200k-word shaders,
        // so only use it in DisableOpt mode, for giant graphics shaders, or after a driver crash.
        // Not where the driver crashed on just that.
        let use_disable_opt = !crate::pipeline_journal::needs_opt(self.recipe.crash_key()).unwrap_or(false)
            && (force_noopt
            || mode == crate::pipeline_cache::FastPsoMode::DisableOpt
            || (matches!(
                mode,
                crate::pipeline_cache::FastPsoMode::DisableOptGiants
                    | crate::pipeline_cache::FastPsoMode::Noop
            ) && is_giant));
        let mesh_res = replay.unwrap_or(Ok(()));
        let res = mesh_res.and_then(|()| {
            let kind = match (is_giant, use_disable_opt) {
                (false, _) => crate::pipeline_cache::CompileKind::Normal(words),
                (true, true) => crate::pipeline_cache::CompileKind::GiantFast(words),
                (true, false) => crate::pipeline_cache::CompileKind::GiantOpt(words),
            };
            let _permit = (!demand).then(|| crate::pipeline_cache::compile_limiter().acquire_kind(kind));
            let flags = if use_disable_opt {
                vk::PipelineCreateFlags::DISABLE_OPTIMIZATION
            } else {
                vk::PipelineCreateFlags::empty()
            };
            let vk_cache = self
                .cache
                .as_ref()
                .map_or(vk::PipelineCache::null(), |c| c.compile_handle());
            create_vk_graphics_pipeline(&self.gpu, &self.recipe, vk_cache, flags)
                .map_err(|(_, e)| e)
        });

        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
        let ms = clock.elapsed().as_secs_f64() * 1000.0;
        match res {
            Ok((pipe, cache_hit)) => {
                if let Some(cache) = &self.cache {
                    cache.note_live_result(cache_hit);
                }
                let wants_upgrade = use_disable_opt && !force_noopt;
                {
                    let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
                    self.active.store(vk::Handle::as_raw(pipe), Ordering::Release);
                    *st = if wants_upgrade {
                        GfxStage::FastReady(pipe)
                    } else {
                        GfxStage::OptimizedReady(pipe)
                    };
                    self.mark_counted();
                    self.stage_cv.notify_all();
                }
                self.trace_build("built", format_args!("cache_hit={cache_hit} fast={use_disable_opt} ms={}", started.elapsed().as_millis()));
                // A draw may stand still for a slow one. From these lines of all
                // players comes the list of what the preparation builds.
                if n <= 64 || n.is_power_of_two() || ms > 1000.0 || !cache_hit && ms > 30.0 {
                    println!(
                        "oldwolf native graphics | n={n} {} fast={use_disable_opt} hit={cache_hit} eds={} ms={ms:.1} targets={} words={words} demand={demand}",
                        self.name,
                        self.recipe.eds,
                        self.recipe.colors.len(),
                    );
                }
                wants_upgrade
            }
            Err(err) => {
                let msg = format!("{err:#}");
                let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
                *st = GfxStage::Failed(msg.clone());
                if !build_trace_enabled() {
                    self.mark_counted();
                }
                self.stage_cv.notify_all();
                drop(st);
                self.trace_build("failed", format_args!("ms={} reason={msg}", started.elapsed().as_millis()));
                println!(
                    "oldwolf native graphics | n={n} {} ms={ms:.1} failed: {msg}",
                    self.name,
                );
                false
            }
        }
    }

    fn build_optimized(&self) {
        if !crate::pipeline_cache::fast_pso_enabled() || self.recipe.needs_noopt() {
            return;
        }
        if !crate::pipeline_cache::compile_limiter().can_afford_upgrade(self.word_count()) {
            return;
        }
        let old_pipe = {
            let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
            match *st {
                GfxStage::FastReady(p) => {
                    *st = GfxStage::Upgrading(p);
                    p
                }
                _ => return,
            }
        };
        let words = self.word_count();
        let is_giant = words >= crate::pipeline_cache::GIANT_WORDS;
        let kind = if is_giant {
            crate::pipeline_cache::CompileKind::GiantOpt(words)
        } else {
            crate::pipeline_cache::CompileKind::Normal(words)
        };
        let _permit = crate::pipeline_cache::compile_limiter().acquire_kind(kind);
        let vk_cache = self
            .cache
            .as_ref()
            .map_or(vk::PipelineCache::null(), |c| c.compile_handle());
        match create_vk_graphics_pipeline(
            &self.gpu,
            &self.recipe,
            vk_cache,
            vk::PipelineCreateFlags::empty(),
        ) {
            Ok((opt_pipe, cache_hit)) => {
                if let Some(cache) = &self.cache {
                    cache.note_live_result(cache_hit);
                }
                {
                    let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
                    self.active
                        .store(vk::Handle::as_raw(opt_pipe), Ordering::Release);
                    *st = GfxStage::OptimizedReady(opt_pipe);
                }
                self.retire_pipeline(old_pipe);
            }
            Err((_, err)) => {
                let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
                *st = GfxStage::FastReady(old_pipe);
                eprintln!(
                    "oldwolf native graphics upgrade failed | {} | {err:#}",
                    self.name
                );
            }
        }
    }

    fn pipeline(&self, demand: bool) -> Result<vk::Pipeline> {
        if let Some(p) = self.current_pipeline() {
            return Ok(p);
        }
        let mut trace = crate::title::window_wait::Trace::new("graphics pipeline");
        let _watchdog = crate::title::watchdog::Wait::pipeline();
        if demand || (crate::pipeline_cache::background_title_pipelines() && self.queued.load(Ordering::Acquire)) {
            let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
            while matches!(*st, GfxStage::Unbuilt | GfxStage::BuildingFast) {
                let (next, timeout) = self.stage_cv.wait_timeout(st, std::time::Duration::from_millis(16))
                    .unwrap_or_else(|e| e.into_inner());
                st = next;
                if timeout.timed_out() {
                    drop(st);
                    trace.pending();
                    trace.pump();
                    st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
                }
            }
        } else {
            self.build_initial(true, false);
        }
        if let Some(p) = self.current_pipeline() {
            return Ok(p);
        }
        let st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
        match &*st {
            GfxStage::FastReady(p) | GfxStage::Upgrading(p) | GfxStage::OptimizedReady(p) => Ok(*p),
            GfxStage::Failed(e) => Err(anyhow::Error::msg(e.clone())),
            GfxStage::Unbuilt | GfxStage::BuildingFast => {
                Err(anyhow::anyhow!("graphics pipeline unavailable"))
            }
        }
    }
}

pub(in crate::direct) struct NativeGraphics {
    gpu: Arc<Gpu>,
    pub(in crate::direct) mesh: Option<crate::spirv::mesh::vertex::MeshMeta>,
    pub(in crate::direct) mesh_replay: Option<crate::spirv::lower::mesh::Replay>,
    vk: Arc<VkGraphicsHandle>,
    dyn_state: Option<DynamicState>,
    stages: Vec<StageUse>,
    /// OW-RTMEMORY: a stage reads raw title addresses through the page
    /// directory (`crate::title_memory`), so draws keep it filled.
    title_memory: bool,
    /// Whether each stage reads a table at a computed index.
    dynamic: Vec<bool>,
    push_dwords: u32,
    colors: Vec<vk::Format>,
    depth: vk::Format,
    /// Vertex buffer slots the attributes read.
    slots: Vec<u32>,
    instance_slots: u32,
    depth_bounds: bool,
    stencil: bool,
    rect: bool,
    pub(in crate::direct) name: String,
    skip: super::super::skip::SkipCache,
    resolve_logged: std::sync::atomic::AtomicU32,
    fits: Fits,
}

/// The same program for targets of other formats, see [`NativeGraphics::fitting`].
#[derive(Default)]
struct Fits {
    /// What it was made from; none for programs of tests.
    of: Option<Box<super::precompile::RecordedGraphicsPso>>,
    made: Mutex<Vec<(Vec<vk::Format>, Option<Arc<NativeGraphics>>)>>,
}

/// The number of a color format a pixel program writes floats to.
fn float_target(format: vk::Format) -> Option<u32> {
    // Without the typeless ones and A8, which shares R8 with 61.
    const TYPED: [u32; 24] = [
        2, 6, 10, 11, 13, 16, 24, 26, 28, 29, 31, 34, 35, 37, 41, 49, 51, 54, 56, 58, 61, 63, 88, 93,
    ];
    TYPED.into_iter().find(|&f| crate::image::format(f).is_some_and(|(known, _)| known == format))
}

impl NativeGraphics {
    /// This program for the targets that are bound. The console takes a
    /// target's format from its view; the pipeline only says what the pixel
    /// program exports, floats for all of `float_target`. The phone's camera
    /// draws its picture so: a pipeline for A2B10G10R10 into B10G11R11.
    pub(in crate::direct) fn fitting(
        self: Arc<Self>,
        device: &Device,
        bound: impl ExactSizeIterator<Item = vk::Format> + Clone,
    ) -> Arc<Self> {
        if bound.len() != self.colors.len() || bound.clone().eq(self.colors.iter().copied()) {
            return self;
        }
        let bound: Vec<_> = bound.collect();
        let mut made = self.fits.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, known)) = made.iter().find(|(formats, _)| *formats == bound) {
            return known.clone().unwrap_or_else(|| self.clone());
        }
        let new = self.refitted(device, &bound);
        println!(
            "oldwolf pipeline for other targets | {} {:?} -> {bound:?}: {}",
            self.name, self.colors, new.as_ref().map_or_else(|e| format!("{e:#}"), |_| "made".into()),
        );
        let new = new.ok().map(Arc::new);
        made.push((bound, new.clone()));
        drop(made);
        new.unwrap_or(self)
    }

    fn refitted(&self, device: &Device, bound: &[vk::Format]) -> Result<Self> {
        let mut rec = self.fits.of.as_deref().context("not made from a title's state")?.clone();
        for ((number, &old), &new) in rec.colors.iter_mut().zip(&self.colors).zip(bound) {
            if old != new {
                ensure!(*number != 65 && float_target(old).is_some(), "{old:?} is not written as floats");
                *number = float_target(new).with_context(|| format!("{new:?} is not written as floats"))?;
            }
        }
        let recipe = &self.vk.recipe;
        let built = build_recipe_core(
            &self.gpu, recipe.layout, &rec, recipe.vs.clone(), recipe.ps.clone(), eds_enabled(&self.gpu),
        )?;
        Ok(Self {
            gpu: self.gpu.clone(),
            mesh: self.mesh,
            mesh_replay: self.mesh_replay,
            colors: built.recipe.colors.clone(),
            depth: built.recipe.depth_format,
            vk: shared_handle(device, built.vk_key, built.recipe, self.vk.shared.clone(), &self.name),
            dyn_state: built.dyn_state,
            stages: self.stages.clone(),
            title_memory: self.title_memory,
            dynamic: self.dynamic.clone(),
            push_dwords: self.push_dwords,
            slots: built.slots,
            instance_slots: self.instance_slots,
            depth_bounds: built.depth_bounds,
            stencil: built.stencil,
            rect: self.rect,
            skip: super::super::skip::SkipCache::new(&self.name),
            name: self.name.clone(),
            resolve_logged: std::sync::atomic::AtomicU32::new(0),
            fits: Fits::default(),
        })
    }

    pub(in crate::direct) fn ready(&self) -> bool {
        self.vk.ready()
    }

    pub(in crate::direct) fn word_count(&self) -> usize {
        self.vk.word_count()
    }

    /// Which pipeline this is, for the line about a slow compile.
    pub(in crate::direct) fn compile_label(&self, kind: &str) -> String {
        format!("{kind} words={} vk={} {}", self.word_count(), blake3::Hash::from_bytes(self.vk.recipe.vk_key), self.name)
    }

    pub(in crate::direct) fn build_initial(&self, wait_if_busy: bool, demand: bool) -> bool {
        self.vk.build_initial(wait_if_busy, demand)
    }

    pub(in crate::direct) fn claim_upgrade_queue(&self) -> bool {
        !self.vk.upgrade_queued.swap(true, Ordering::Relaxed)
    }

    pub(in crate::direct) fn build_optimized(&self) {
        self.vk.build_optimized();
    }

    pub(in crate::direct) fn build_variant(&self, variant: VariantFlags) {
        let vk = &self.vk;
        let Some(slot) = vk.variants.as_deref().and_then(|v| v.slot(variant)) else { return };
        if vk.recipe.needs_noopt() || vk.recipe.is_quarantined().unwrap_or(true) {
            return;
        }
        let cache = vk.cache.as_ref().map_or(vk::PipelineCache::null(), |c| c.compile_handle());
        match create_graphics_variant(&vk.gpu, &vk.recipe, cache, vk::PipelineCreateFlags::empty(), variant, None) {
            Ok((pipeline, hit)) => {
                if let Some(cache) = &vk.cache { cache.note_live_result(hit); }
                slot.publish(vk.gpu.clone(), pipeline, variant, &self.name);
            }
            Err((_, why)) => eprintln!("oldwolf {} | keeping original {}: {why}", variant.log_name(), self.name),
        }
    }

    /// Builds the pipeline with the second translation of its pixel program
    /// (`programs::short`). Whatever goes wrong, the first one keeps drawing.
    pub(in crate::direct) fn build_short(&self) {
        let vk = &self.vk;
        let Some((_, slot)) = &vk.short else { return };
        let clock = std::time::Instant::now();
        let made = || -> Result<vk::Pipeline> {
            let first = vk.recipe.ps.as_ref().context("no pixel program")?;
            let code = short_code(&self.name).context("the title's program is gone")?;
            let dir = super::super::pipeline::shader_cache_directory()?.join("native");
            let short = crate::programs::with_short(|| Prepared::load(&dir, &code)).map_err(anyhow::Error::msg)?;
            let roots = first.fits(&short).context("it reads or writes something else")?;
            let cache = vk.cache.as_ref().map_or(vk::PipelineCache::null(), |c| c.compile_handle());
            let (pipeline, hit) = create_graphics_variant(&vk.gpu, &vk.recipe, cache, vk::PipelineCreateFlags::empty(), VariantFlags::default(), Some((&short, &roots)))
                .map_err(|(_, why)| why)?;
            if let Some(cache) = &vk.cache { cache.note_live_result(hit); }
            println!(
                "oldwolf short program | {} words={} instead of {} ms={}",
                self.name, short.word_count(), first.word_count(), clock.elapsed().as_millis()
            );
            Ok(pipeline)
        };
        match made() {
            Ok(pipeline) => slot.hand_over(vk.gpu.clone(), pipeline),
            Err(why) => eprintln!("oldwolf short program | keeping the first of {}: {why:#}", self.name),
        }
    }

    pub(in crate::direct) fn current_pipeline(&self) -> Option<vk::Pipeline> {
        self.vk.current_pipeline()
    }

    /// The Vulkan pipeline, made once by the background compiler or first draw.
    pub(in crate::direct) fn claim_queue(&self) -> bool {
        !self.vk.queued.swap(true, Ordering::AcqRel)
    }

    pub(in crate::direct) fn trace_queued(&self, source: &str) {
        self.vk.trace_build("queued", format_args!("source={source}"));
    }

    pub(in crate::direct) fn claim_demand(&self) -> bool {
        !self.vk.demanded.swap(true, Ordering::AcqRel)
    }

    pub(in crate::direct) fn pipeline(self: &Arc<Self>, compiler: &ComputeCompiler) -> Result<vk::Pipeline> {
        if let Some(pipeline) = self.current_pipeline() {
            return Ok(pipeline);
        }
        let demand = crate::pipeline_cache::demand_graphics_pso();
        if demand {
            compiler.request_graphics(self)?;
        }
        self.vk.pipeline(demand)
    }

    fn compute_mesh_pipeline(&self) -> Result<vk::Pipeline> {
        self.vk.compute_mesh_pipeline(false)
    }
}

/// The stream's program hashes, as pipeline names give them.
pub(in crate::direct) fn names(desc: &Desc<'_>) -> String {
    format!(
        "vs={} ps={}",
        &blake3::hash(desc.vs).to_hex()[..16],
        desc.ps.map_or("none".into(), |p| blake3::hash(p).to_hex()[..16].to_owned())
    )
}

pub(in crate::direct) fn key(desc: &Desc<'_>) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&[u8::from(desc.mesh)]);
    h.update(desc.vs);
    h.update(desc.ps.unwrap_or(&[]));
    for w in desc.blend.iter().chain(&desc.raster).chain(&desc.depth).chain(&desc.formats) {
        h.update(&w.to_le_bytes());
    }
    for w in [desc.sample_mask, u32::from(desc.depth_bounds), desc.topology, desc.dsv, desc.samples] {
        h.update(&w.to_le_bytes());
    }
    for e in &desc.inputs {
        h.update(e.name.as_bytes());
        for w in [e.index, e.format, e.slot, e.offset, u32::from(e.instance)] {
            h.update(&w.to_le_bytes());
        }
    }
    *h.finalize().as_bytes()
}

pub(in crate::direct) fn make_recorded(full_key: [u8; 32], desc: &Desc<'_>) -> Result<super::precompile::RecordedGraphicsPso> {
    use victory_shader::FourCC;
    let vs_hash = *blake3::hash(desc.vs).as_bytes();
    let ps_hash = desc.ps.map(|p| *blake3::hash(p).as_bytes());
    let vs_in_sig = if desc.mesh {
        Vec::new()
    } else {
        signature(desc.vs, FourCC::ISG1)?
    };
    let vs_out_sig = signature(desc.vs, FourCC::OSG1)?;
    let ps_in_sig = match desc.ps {
        Some(code) => signature(code, FourCC::ISG1)?,
        None => Vec::new(),
    };
    Ok(super::precompile::RecordedGraphicsPso {
        full_key,
        mesh: desc.mesh,
        rect: desc.topology == 19,
        samples: desc.samples,
        vs_hash,
        ps_hash,
        colors: desc.formats.clone(),
        dsv: desc.dsv,
        inputs: desc.inputs.clone(),
        vs_in_sig,
        vs_out_sig,
        ps_in_sig,
        blend: desc.blend,
        sample_mask: desc.sample_mask,
        raster: desc.raster,
        depth: desc.depth,
        depth_bounds: desc.depth_bounds,
    })
}

fn static_vk_key(
    gpu: &Gpu,
    rec: &super::precompile::RecordedGraphicsPso,
    bindings: &[vk::VertexInputBindingDescription],
    attributes: &[vk::VertexInputAttributeDescription],
    integer: &[u32],
    moved: &[(u32, u32)],
    eds: bool,
    dual_src: bool,
) -> [u8; 32] {
    if !eds {
        return rec.full_key;
    }
    let mut h = blake3::Hasher::new();
    h.update(b"OWVKEDS1");
    h.update(&[u8::from(rec.mesh), u8::from(rec.rect)]);
    h.update(&rec.samples.to_le_bytes());
    h.update(&rec.vs_hash);
    if let Some(ps) = rec.ps_hash {
        h.update(&[1]);
        h.update(&ps);
    } else {
        h.update(&[0]);
    }
    h.update(&(rec.colors.len() as u32).to_le_bytes());
    for &c in &rec.colors {
        h.update(&c.to_le_bytes());
    }
    h.update(&rec.dsv.to_le_bytes());
    h.update(&(bindings.len() as u32).to_le_bytes());
    for b in bindings {
        h.update(&b.binding.to_le_bytes());
        h.update(&b.input_rate.as_raw().to_le_bytes());
    }
    h.update(&(attributes.len() as u32).to_le_bytes());
    for a in attributes {
        h.update(&a.binding.to_le_bytes());
        h.update(&a.location.to_le_bytes());
        h.update(&a.format.as_raw().to_le_bytes());
        h.update(&a.offset.to_le_bytes());
    }
    h.update(&(integer.len() as u32).to_le_bytes());
    for &id in integer {
        h.update(&id.to_le_bytes());
    }
    h.update(&(moved.len() as u32).to_le_bytes());
    for &(id, to) in moved {
        h.update(&id.to_le_bytes());
        h.update(&to.to_le_bytes());
    }
    // Include any state not covered by EDS3 caps on this GPU.
    let caps = gpu.eds3_caps;
    if !caps.polygon_mode {
        h.update(&rec.raster[0].to_le_bytes());
    }
    if !caps.sample_mask {
        h.update(&rec.sample_mask.to_le_bytes());
    }
    if !caps.alpha_to_coverage {
        h.update(&rec.blend[0].to_le_bytes());
    }
    if !rec.colors.is_empty() && !caps.blend_full() {
        for &w in &rec.blend {
            h.update(&w.to_le_bytes());
        }
    }
    if !gpu.depth_bounds {
        h.update(&[u8::from(rec.depth_bounds)]);
    }
    if gpu.depth_clamp && rec.raster[6] == 0 {
        h.update(b"DCLAMP1");
    }
    if dual_src {
        h.update(b"DUALSRC1");
        for &w in &rec.blend {
            h.update(&w.to_le_bytes());
        }
    }
    *h.finalize().as_bytes()
}

struct BuiltRecipe {
    vk_key: [u8; 32],
    recipe: GraphicsRecipe,
    dyn_state: Option<DynamicState>,
    slots: Vec<u32>,
    depth_bounds: bool,
    stencil: bool,
}

fn build_recipe_core(
    gpu: &Gpu,
    layout: vk::PipelineLayout,
    rec: &super::precompile::RecordedGraphicsPso,
    vs: Arc<Prepared>,
    ps: Option<Arc<Prepared>>,
    eds: bool,
) -> Result<BuiltRecipe> {
    let eds = eds && !fixed_state(rec);
    ensure!(rec.samples == 1, "{} samples", rec.samples);
    ensure!(!rec.rect || gpu.geometry, "rectangle lists need geometry programs");
    let (mesh, mesh_replay) = (vs.mesh, vs.mesh_replay);
    ensure!(
        rec.mesh == (mesh.is_some() || mesh_replay.is_some()),
        "geometry stage does not match the pipeline"
    );
    ensure!(!rec.mesh || gpu.indexed_indirect_count, "mesh replay requires indexed indirect count");
    ensure!(mesh.is_none() || gpu.index_uint8, "cached mesh topology requires uint8 indices");
    ensure!(mesh_replay.is_none() || gpu.subgroup_size == 64, "mesh compute replay requires wave64");

    // Attributes by semantic.
    let mut attributes = Vec::new();
    for &row in &vs.attributes {
        let (name, index) = semantic(&rec.vs_in_sig, u32::from(row))
            .with_context(|| format!("attribute row {row} has no semantic"))?;
        let e = rec
            .inputs
            .iter()
            .find(|e| e.index == index && e.name.eq_ignore_ascii_case(name))
            .with_context(|| format!("no input element for {name}{index}"))?;
        let (format, _, integer) = vertex_format(e.format)?;
        attributes.push((
            VertexAttribute {
                location: u32::from(row),
                slot: e.slot,
                format,
                offset: e.offset,
            },
            e.instance,
            integer,
        ));
    }
    let integer: Vec<u32> = attributes
        .iter()
        .filter(|a| a.2)
        .filter_map(|a| vs.io_vars.iter().find(|v| v.1 && v.2 == a.0.location).map(|v| v.0))
        .collect();
    // Pixel inputs to the vertex output rows of their semantics.
    let mut moved = Vec::new();
    let mut missing_outputs = Vec::new();
    if let Some(ps) = ps.as_ref() {
        let taken: Vec<u32> = vs.io_vars.iter().filter(|v| !v.1).map(|v| v.2).collect();
        // Reserve the built-in position's four components before assigning
        // the unmatched locations. High unused locations can exceed the
        // vertex output limit even when most lower locations are empty.
        let output_limit = gpu.properties.limits.max_vertex_output_components.saturating_sub(4) / 4;
        let validation = crate::gpu::validation_fixes();
        let limit = if validation { 32.min(output_limit) } else { 32 };
        let mut free = (0..limit).filter(|l| !taken.contains(l));
        for &(id, input, row) in &ps.io_vars {
            if !input {
                continue;
            }
            let linked = semantic(&rec.ps_in_sig, row)
                .and_then(|(name, index)| {
                    rec.vs_out_sig
                        .iter()
                        .find(|o| o.2 == index && o.1.eq_ignore_ascii_case(name))
                        .map(|o| o.0)
                })
                .filter(|r| taken.contains(r));
            let to = linked
                .or_else(|| if validation { free.next() } else { free.next_back() })
                .context("no location left for a pixel input")?;
            if linked.is_none() && validation {
                missing_outputs.push(to);
            }
            if to != row {
                moved.push((id, to));
            }
        }
    }
    let mut slots: Vec<(u32, bool)> = Vec::new();
    for (a, instance, _) in &attributes {
        match slots.iter().find(|s| s.0 == a.slot) {
            Some(s) => ensure!(s.1 == *instance, "mixed vertex rates at slot {}", a.slot),
            None => slots.push((a.slot, *instance)),
        }
    }
    let bindings: Vec<_> = slots
        .iter()
        .map(|&(slot, instance)| {
            vk::VertexInputBindingDescription::default()
                .binding(slot)
                .input_rate(if instance {
                    vk::VertexInputRate::INSTANCE
                } else {
                    vk::VertexInputRate::VERTEX
                })
        })
        .collect();
    let vk_attributes: Vec<_> = attributes
        .iter()
        .map(|(a, _, _)| {
            vk::VertexInputAttributeDescription::default()
                .binding(a.slot)
                .location(a.location)
                .format(a.format)
                .offset(a.offset)
        })
        .collect();
    let [fill, cull, ccw, bias, bias_clamp, slope, clip, ..] = rec.raster;
    let depth_clamp_enable = gpu.depth_clamp && clip == 0;
    let polygon_mode = if fill == 2 {
        vk::PolygonMode::LINE
    } else {
        vk::PolygonMode::FILL
    };
    let cull_mode = match cull {
        2 => vk::CullModeFlags::FRONT,
        3 => vk::CullModeFlags::BACK,
        _ => vk::CullModeFlags::NONE,
    };
    let front_face = if ccw != 0 {
        vk::FrontFace::COUNTER_CLOCKWISE
    } else {
        vk::FrontFace::CLOCKWISE
    };
    let depth_bias_enable = bias != 0 || slope != 0;
    let depth_bias_constant = bias as i32 as f32;
    let depth_bias_clamp = if !crate::gpu::validation_fixes() || gpu.depth_bias_clamp {
        f32::from_bits(bias_clamp)
    } else {
        0.0
    };
    let depth_bias_slope = f32::from_bits(slope);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(depth_clamp_enable)
        .polygon_mode(polygon_mode)
        .cull_mode(cull_mode)
        .front_face(front_face)
        .depth_bias_enable(depth_bias_enable)
        .depth_bias_constant_factor(depth_bias_constant)
        .depth_bias_clamp(depth_bias_clamp)
        .depth_bias_slope_factor(depth_bias_slope)
        .line_width(1.0);
    let colors: Vec<vk::Format> = rec
        .colors
        .iter()
        .map(|&f| {
            if f == 0 {
                Ok(vk::Format::UNDEFINED)
            } else {
                crate::image::target_format(f)
                    .with_context(|| format!("render target format {f}"))
            }
        })
        .collect::<Result<_>>()?;
    let independent = rec.blend[1] != 0;
    let mut blend = Vec::with_capacity(colors.len());
    let mut color_blend_enables = Vec::with_capacity(colors.len());
    let mut color_blend_equations = Vec::with_capacity(colors.len());
    let mut color_write_masks = Vec::with_capacity(colors.len());
    let max_dual_src = gpu.properties.limits.max_fragment_dual_src_attachments;
    let mut dual_src = false;
    for rt in 0..colors.len() {
        let at = 2 + 10 * if independent { rt } else { 0 };
        let b = &rec.blend[at..at + 10];
        ensure!(b[1] == 0, "logic op blending");
        let a8 = rec.colors[rt] == 65;
        let mask_raw = if a8 { (b[9] >> 3) & 1 } else { b[9] & 15 };
        let mask = vk::ColorComponentFlags::from_raw(mask_raw);
        let mut a = vk::PipelineColorBlendAttachmentState::default().color_write_mask(mask);
        let mut eq = vk::ColorBlendEquationEXT::default()
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ZERO)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
            .alpha_blend_op(vk::BlendOp::ADD);
        // D3D12 ignores BlendEnable on integer/non-blendable render targets;
        // Vulkan requires blendEnable=VK_FALSE unless COLOR_ATTACHMENT_BLEND is supported.
        let mut enabled = b[0] != 0 && gpu.format_supports_blend(colors[rt]);
        if enabled && a8 {
            let factor = |v: u32| {
                blend_factor(match v {
                    7 => 9,
                    8 => 10,
                    v => v,
                })
            };
            let (src, dst) = (factor(b[5])?, factor(b[6])?);
            let op = blend_op(b[7])?;
            let rt_dual = is_dual_src_factor(src) || is_dual_src_factor(dst);
            if rt_dual && (rt as u32) >= max_dual_src {
                enabled = false;
            } else {
                if rt_dual {
                    ensure!(gpu.dual_src_blend, "dual-source blending unsupported");
                    dual_src = true;
                }
                a = a
                    .blend_enable(true)
                    .src_color_blend_factor(src)
                    .dst_color_blend_factor(dst)
                    .color_blend_op(op)
                    .src_alpha_blend_factor(src)
                    .dst_alpha_blend_factor(dst)
                    .alpha_blend_op(op);
                eq = vk::ColorBlendEquationEXT::default()
                    .src_color_blend_factor(src)
                    .dst_color_blend_factor(dst)
                    .color_blend_op(op)
                    .src_alpha_blend_factor(src)
                    .dst_alpha_blend_factor(dst)
                    .alpha_blend_op(op);
            }
        } else if enabled {
            let (sc, dc, co) = (blend_factor(b[2])?, blend_factor(b[3])?, blend_op(b[4])?);
            let (sa, da, ao) = (blend_factor(b[5])?, blend_factor(b[6])?, blend_op(b[7])?);
            let rt_dual = is_dual_src_factor(sc)
                || is_dual_src_factor(dc)
                || is_dual_src_factor(sa)
                || is_dual_src_factor(da);
            if rt_dual && (rt as u32) >= max_dual_src {
                enabled = false;
            } else {
                if rt_dual {
                    ensure!(gpu.dual_src_blend, "dual-source blending unsupported");
                    dual_src = true;
                }
                a = a
                    .blend_enable(true)
                    .src_color_blend_factor(sc)
                    .dst_color_blend_factor(dc)
                    .color_blend_op(co)
                    .src_alpha_blend_factor(sa)
                    .dst_alpha_blend_factor(da)
                    .alpha_blend_op(ao);
                eq = vk::ColorBlendEquationEXT::default()
                    .src_color_blend_factor(sc)
                    .dst_color_blend_factor(dc)
                    .color_blend_op(co)
                    .src_alpha_blend_factor(sa)
                    .dst_alpha_blend_factor(da)
                    .alpha_blend_op(ao);
            }
        }
        blend.push(a);
        color_blend_enables.push(if enabled { vk::TRUE } else { vk::FALSE });
        color_blend_equations.push(eq);
        color_write_masks.push(mask);
    }
    let (depth_format, aspect) = if rec.dsv == 0 {
        (vk::Format::UNDEFINED, vk::ImageAspectFlags::empty())
    } else {
        crate::image::format(rec.dsv).with_context(|| format!("depth format {}", rec.dsv))?
    };
    let has_depth = depth_format != vk::Format::UNDEFINED;
    let ds = &rec.depth;
    ensure!(!rec.depth_bounds || gpu.depth_bounds, "depth bounds unsupported");
    let stencil = has_depth && aspect.contains(vk::ImageAspectFlags::STENCIL) && ds[3] != 0;
    let (mut front, mut back) = (stencil_face(&ds[5..9]), stencil_face(&ds[9..13]));
    for f in [&mut front, &mut back] {
        f.compare_mask = ds[4] & 0xff;
        f.write_mask = (ds[4] >> 8) & 0xff;
    }
    let depth_test_enable = has_depth && ds[0] != 0;
    let depth_write_enable = has_depth && ds[0] != 0 && ds[1] != 0;
    let depth_compare_op = vk::CompareOp::from_raw(ds[2].saturating_sub(1) as i32);
    let depth_bounds_test_enable = has_depth && rec.depth_bounds;
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth_test_enable)
        .depth_write_enable(depth_write_enable)
        .depth_compare_op(depth_compare_op)
        .depth_bounds_test_enable(depth_bounds_test_enable)
        .stencil_test_enable(stencil)
        .front(front)
        .back(back);

    let vk_key = static_vk_key(gpu, rec, &bindings, &vk_attributes, &integer, &moved, eds, dual_src);
    // Early-Z candidates get their own key: an alpha-to-coverage PSO (late
    // tests) never shares a pipeline with one, even when EDS3 makes A2C dynamic.
    let early_z = super::super::early_z::enabled() && ps.is_some() && has_depth;
    let early_z = early_z && {
        let a2c = rec.blend[0] != 0;
        if a2c {
            super::super::early_z::note_alpha_to_coverage();
        }
        !a2c
    };
    let world_key = vk_key;
    let early_z_kill = early_z
        && super::super::early_z::kill_enabled()
        && !depth_write_enable
        && !stencil
        && ps.as_ref().is_some_and(|p| p.load_words().is_ok_and(|w| super::super::early_z::only_kill(&w)));
    let depth_bound = rec
        .ps_hash
        .filter(|_| early_z && gpu.early_and_late && depth_test_enable)
        .and_then(|h| super::super::early_z::bound(&h, depth_compare_op));
    // Without a test there is nothing to do first, and the old key stays.
    let console_early = early_z
        && (depth_test_enable || stencil || depth_bounds_test_enable)
        && !early_z_kill
        && depth_bound.is_none()
        && rec.ps_hash.zip(ps.as_ref()).is_some_and(|(h, p)| super::super::early_z::console_early(&h, || p.load_words().ok()));
    let early_late_kill = early_z
        && !early_z_kill
        && !console_early
        && depth_bound.is_none()
        && gpu.early_and_late
        && super::super::early_z::both_enabled()
        && depth_test_enable
        && (!stencil || super::super::early_z::failing_keeps_stencil([&front, &back]))
        && rec.ps_hash.zip(ps.as_ref()).is_some_and(|(h, p)| super::super::early_z::only_kill_of(&h, || p.load_words().ok()));
    let vertex_usage_v2 = early_z && depth_test_enable && !depth_bounds_test_enable
        && !early_z_kill && !early_late_kill
        && super::super::early_z::vertex_usage_v2_enabled()
        && (!stencil || super::super::early_z::failing_keeps_stencil([&front, &back]))
        && mesh_replay.is_none()
        && rec.ps_hash.zip(ps.as_ref()).is_some_and(|(h, p)| {
            super::super::early_z::changes_marks_v2(&rec.vs_hash, &h, || {
                let (Ok(mut v), Ok(mut f)) = (vs.load_words(), p.load_words()) else { return false };
                super::super::early_z::vertex_usage::apply_v2(&mut v, &mut f).is_some()
            })
        });
    let vertex_usage = !vertex_usage_v2
        && early_z && depth_test_enable && !depth_bounds_test_enable
        && depth_bound.is_none() && !early_z_kill && !early_late_kill
        && super::super::early_z::vertex_usage_enabled()
        && (!stencil || super::super::early_z::failing_keeps_stencil([&front, &back]))
        && mesh_replay.is_none()
        && rec.ps_hash.zip(ps.as_ref()).is_some_and(|(h, p)| {
            super::super::early_z::changes_marks(Some(&rec.vs_hash), &h, || {
                let (Ok(mut v), Ok(mut f)) = (vs.load_words(), p.load_words()) else { return false };
                super::super::early_z::vertex_usage::apply(&mut v, &mut f).is_some()
            })
        });
    let vk_key = if vertex_usage_v2 {
        let base = if depth_bound.is_some() { super::super::early_z::key_bound(vk_key) } else { vk_key };
        super::super::early_z::key_vertex_usage_v2(base)
    } else if vertex_usage {
        super::super::early_z::key_vertex_usage(vk_key)
    } else if early_late_kill {
        super::super::early_z::key_both(vk_key)
    } else if depth_bound.is_some() {
        super::super::early_z::key_bound(vk_key)
    } else if early_z_kill {
        super::super::early_z::key_kill(vk_key)
    } else if early_z {
        super::super::early_z::key(vk_key)
    } else {
        vk_key
    };
    // Vertex usage removes every PS mark, leaving no direct marks to change.
    // Under v2, partial hoists still use deduplicated direct marks on remaining marks.
    let direct_marks = if vertex_usage_v2 {
        !colors.is_empty() && super::super::early_z::direct_marks::enabled()
    } else {
        !vertex_usage && !colors.is_empty() && super::super::early_z::direct_marks::enabled()
            && rec.ps_hash.zip(ps.as_ref()).is_some_and(|(h, p)| {
                super::super::early_z::changes_marks(None, &h, || {
                    p.load_words().is_ok_and(|mut w| super::super::early_z::direct_marks::apply(&mut w) != 0)
                })
            })
    };
    let vk_key = if direct_marks { super::super::early_z::direct_marks::key(vk_key) } else { vk_key };
    let gpu_shader_cleanup = crate::live::on(crate::live::Id::GpuShaderCleanup);
    let vk_key = if gpu_shader_cleanup { super::super::gpu_fps::key(vk_key) } else { vk_key };
    let vk_key = if console_early { super::super::early_z::key_console(vk_key) } else { vk_key };
    let dyn_state = eds.then(|| DynamicState {
        polygon_mode,
        cull_mode,
        front_face,
        depth_bias_enable,
        depth_bias_constant,
        depth_bias_clamp,
        depth_bias_slope,
        sample_mask: rec.sample_mask,
        alpha_to_coverage: rec.blend[0] != 0,
        color_blend_enables,
        color_blend_equations,
        color_write_masks,
        depth_test_enable,
        depth_write_enable,
        depth_compare_op,
        depth_bounds_test_enable,
        stencil_test_enable: stencil,
        stencil_front: front,
        stencil_back: back,
    });
    let recipe = GraphicsRecipe {
        tiny: tiny_capture::binaries(&rec.vs_hash, rec.ps_hash.as_ref()),
        quarantined: OnceLock::new(),
        needs_noopt: OnceLock::new(),
        vk_key,
        layout,
        vs,
        ps,
        mesh_replay,
        integer,
        moved,
        missing_outputs,
        bindings,
        attributes: vk_attributes,
        raster,
        sample_mask: rec.sample_mask,
        alpha_to_coverage: rec.blend[0] != 0,
        blend,
        depth,
        colors,
        depth_format,
        stencil_format: if aspect.contains(vk::ImageAspectFlags::STENCIL) {
            depth_format
        } else {
            vk::Format::UNDEFINED
        },
        depth_bounds: depth_bounds_test_enable,
        rect: rec.rect,
        alpha: rec
            .colors
            .iter()
            .enumerate()
            .filter(|f| *f.1 == 65)
            .map(|f| f.0 as u32)
            .collect(),
        shared_exponent: rec.colors.first() == Some(&67) && crate::image::draws_shared_exponent()
            || !crate::image::shared_exponent_by_target()
                && rec.ps_hash.is_some_and(|h| crate::programs::get(&blake3::Hash::from_bytes(h).to_hex()).has("e5")),
        dual_src,
        eds,
        early_z,
        early_z_kill,
        early_late_kill,
        console_early,
        vertex_usage,
        vertex_usage_v2,
        direct_marks,
        gpu_shader_cleanup,
        depth_bound,
        world_key,
    };
    Ok(BuiltRecipe {
        vk_key,
        recipe,
        dyn_state,
        slots: slots.into_iter().map(|s| s.0).collect(),
        depth_bounds: depth_bounds_test_enable,
        stencil,
    })
}

/// Offline helper called by `direct::graphics::precompile::run()`.
pub(crate) fn build_recipe_from_recorded(
    gpu: &Gpu,
    layout: vk::PipelineLayout,
    rec: &super::precompile::RecordedGraphicsPso,
    vs: Arc<Prepared>,
    ps: Option<Arc<Prepared>>,
    eds: bool,
) -> Result<([u8; 32], GraphicsRecipe)> {
    let built = build_recipe_core(gpu, layout, rec, vs, ps, eds)?;
    Ok((built.vk_key, built.recipe))
}

/// The pipeline for a stream's graphics state: one per state for the
/// device; its Vulkan pipeline is deduplicated via EDS 1/2/3 when enabled
/// and built on demand or via offline precompile.
pub(in crate::direct) fn get(device: &Device, desc: &Desc<'_>) -> Result<Arc<NativeGraphics>, String> {
    let k = key(desc);
    if let Some(known) = device.native_graphics.lock().unwrap_or_else(|e| e.into_inner()).get(&k) {
        return known.clone();
    }
    // Record translator-independent PSO key before shader translation so even
    // currently-failing shaders get precompiled once the translator supports them.
    if super::precompile::record_enabled()
        && let Ok(rec) = make_recorded(k, desc)
    {
        super::precompile::record_pso(&rec);
    }
    let r = build(device, k, desc).map(Arc::new).map_err(|e| format!("{e:#}"));
    // Never enqueue the full creation stream. A matching live recipe and
    // a completed world draw from a previous run are both required.
    if let Ok(program) = &r
        && let Some(world) = device.compute_compiler.world(&device.gpu)
        && world.contains(&program.vk.recipe.world_key)
        && matches!(program.vk.recipe.is_quarantined(), Ok(false))
    {
        device.compute_compiler.warm_graphics(program);
    }
    if let Err(why) = &r
        && why.contains("native set unavailable")
    {
        return r;
    }
    let mut map = device.native_graphics.lock().unwrap_or_else(|e| e.into_inner());
    let entry = map.entry(k).or_insert(r).clone();
    let total = map.len();
    drop(map);
    crate::loading::states(total + device.late_graphics.lock().unwrap_or_else(|e| e.into_inner()).len());
    if total >= 64 && total.is_power_of_two() {
        let vk_total = device.native_graphics_vk.lock().unwrap_or_else(|e| e.into_inner()).len();
        let pct = if total > 0 {
            100.0 * (1.0 - vk_total as f64 / total as f64)
        } else {
            0.0
        };
        println!(
            "oldwolf graphics eds dedup | full_psos={total} vk_pipelines={vk_total} eds={} reduction={pct:.1}%",
            eds_enabled(&device.gpu)
        );
    }
    entry
}

/// A vertex or pixel program, shared by every state that uses it: from
/// memory, else the disk cache, else compiled.
fn program(device: &Device, code: &[u8], stage: u32) -> Result<(blake3::Hash, Arc<Prepared>)> {
    let hash = blake3::hash(code);
    if stage == 1 && crate::programs::short(&hash.to_hex()).is_some() {
        let mut known = SHORT_CODE.lock().unwrap_or_else(|e| e.into_inner());
        if !known.iter().any(|(h, _)| *h == hash) {
            known.push((hash, code.into()));
        }
    }
    program_of(device, hash, Some(code), stage)
}

/// The title's own bytes of the programs that have a second translation.
static SHORT_CODE: Mutex<Vec<(blake3::Hash, Arc<[u8]>)>> = Mutex::new(Vec::new());

/// Those of the pixel program in a pipeline's name.
fn short_code(name: &str) -> Option<Arc<[u8]>> {
    let ps = name.split_once("ps=")?.1;
    let known = SHORT_CODE.lock().unwrap_or_else(|e| e.into_inner());
    known.iter().find(|(h, _)| h.to_hex().starts_with(ps)).map(|(_, code)| Arc::clone(code))
}

/// If the pixel program in a pipeline's name has a second translation: whether
/// that is the one of the switch on.
fn second_draws_while(name: &str) -> Option<bool> {
    let ps = name.split_once("ps=")?.1;
    crate::programs::short(ps).map(|_| crate::programs::was(ps).is_none())
}

/// [`program`] by its hash; without its bytes only from memory.
fn program_of(device: &Device, hash: blake3::Hash, code: Option<&[u8]>, stage: u32) -> Result<(blake3::Hash, Arc<Prepared>)> {
    let known = device.native_programs.lock().unwrap_or_else(|e| e.into_inner()).get(hash.as_bytes()).cloned();
    let r = match known {
        Some(r) => r,
        None => {
            let code = code.context("a program whose bytes are gone")?;
            let dir = super::super::pipeline::shader_cache_directory()?.join("native");
            let r = Prepared::load(&dir, code)
                .and_then(|p| {
                    if !p.samplers.is_empty() {
                        super::super::bindless::sync_constants(device)?;
                    }
                    Ok(p)
                })
                .map(Arc::new);
            device.native_programs.lock().unwrap_or_else(|e| e.into_inner()).entry(*hash.as_bytes()).or_insert(r).clone()
        }
    };
    let p = r.map_err(|e| anyhow::anyhow!("{} program: {e}", ["vertex", "pixel"][stage as usize]))?;
    ensure!(p.stage == stage, "a stage {} program in the {stage} slot", p.stage);
    Ok((hash, p))
}

/// The Vulkan pipeline of a key, one for all programs that come to it.
fn shared_handle(
    device: &Device,
    key: [u8; 32],
    recipe: GraphicsRecipe,
    shared: Option<Shared>,
    name: &str,
) -> Arc<VkGraphicsHandle> {
    let mut known = device.native_graphics_vk.lock().unwrap_or_else(|e| e.into_inner());
    known
        .entry(key)
        .or_insert_with(|| {
            let can_marks = !recipe.colors.is_empty()
                && !recipe.vertex_usage
                && super::super::early_z::direct_marks::enabled()
                && super::super::early_z::direct_marks::expand_candidate(name);
            Arc::new(VkGraphicsHandle {
                gpu: device.gpu.clone(),
                recipe,
                cache: device.pipeline_cache.clone(),
                shared,
                mesh_compute: std::sync::OnceLock::new(),
                active: AtomicU64::new(0),
                stage: Mutex::new(GfxStage::Unbuilt),
                stage_cv: Condvar::new(),
                retired_local: Mutex::new(Vec::new()),
                counted: AtomicBool::new(false),
                queued: AtomicBool::new(false),
                demanded: AtomicBool::new(false),
                upgrade_queued: AtomicBool::new(false),
                early_z_code: std::sync::atomic::AtomicU8::new(u8::MAX),
                pipe_break: Default::default(),
                variants: GraphicsVariants::for_graphics(name, can_marks),
                short: second_draws_while(name).map(|on| (on, Box::default())),
                name: name.to_owned(),
            })
        })
        .clone()
}

fn build(device: &Device, full_key: [u8; 32], desc: &Desc<'_>) -> Result<NativeGraphics> {
    let set = native_set(device)?;
    check_shape(desc)?;
    let vs = program(device, desc.vs, 0)?;
    let ps = desc.ps.map(|code| program(device, code, 1)).transpose()?;
    build_from(device, set, make_recorded(full_key, desc)?, vs, ps)
}

/// Whether we draw what a state has as its primitives and samples.
fn check_shape(desc: &Desc<'_>) -> Result<()> {
    ensure!(desc.samples == 1, "{} samples", desc.samples);
    ensure!(
        desc.topology == 3 || desc.topology == 19 && !desc.mesh || desc.mesh && desc.topology == 0,
        "primitive type {}",
        desc.topology
    );
    Ok(())
}

/// The layout of the native set, how many push dwords it takes, and what its
/// programs share.
fn native_set(device: &Device) -> Result<(vk::PipelineLayout, u32, Shared)> {
    let views = device.views.lock().unwrap_or_else(|e| e.into_inner());
    let b = views.bindless.as_ref().context("native set unavailable")?;
    Ok((b.layout, b.push_bytes / 4, b.shared.clone()))
}

/// The pipeline of a state with its programs.
fn build_from(
    device: &Device,
    (layout, push_limit, shared): (vk::PipelineLayout, u32, Shared),
    rec: super::precompile::RecordedGraphicsPso,
    (vs_hash, vs): (blake3::Hash, Arc<Prepared>),
    ps: Option<(blake3::Hash, Arc<Prepared>)>,
) -> Result<NativeGraphics> {
    let rect = rec.rect;
    let (mesh, mesh_replay) = (vs.mesh, vs.mesh_replay);
    let name = format!(
        "vs={} ps={}",
        &vs_hash.to_hex()[..16],
        ps.as_ref()
            .map_or("none".into(), |p| p.0.to_hex()[..16].to_owned())
    );
    let ps = ps.map(|p| p.1);
    let push_dwords = vs.push_dwords.max(ps.as_ref().map_or(0, |p| p.push_dwords));
    ensure!(push_dwords <= push_limit, "{push_dwords} push dwords");

    let eds = eds_enabled(&device.gpu);
    let mut stages = vec![StageUse {
        push: vs.push.clone(),
        base: 0,
        table_uses: vs.table_uses.clone(),
    }];
    if let Some(p) = &ps {
        stages.push(StageUse {
            push: p.push.clone(),
            base: p.push_base,
            table_uses: p.table_uses.clone(),
        });
    }
    let (recipe_vs_dynamic, recipe_ps_dynamic) =
        (vs.dynamic_tables, ps.as_ref().map(|p| p.dynamic_tables));
    let title_memory = crate::title_memory::is_variant(vs.cached_path())
        || ps.as_ref().is_some_and(|p| crate::title_memory::is_variant(p.cached_path()));
    let built = build_recipe_core(&device.gpu, layout, &rec, vs, ps, eds)?;
    let colors = built.recipe.colors.clone();
    let depth = built.recipe.depth_format;

    let vk = shared_handle(device, built.vk_key, built.recipe, Some(shared), &name);

    Ok(NativeGraphics {
        instance_slots: rec.inputs.iter().filter(|element| element.instance)
            .fold(0, |mask, element| mask | 1u32.checked_shl(element.slot).unwrap_or(0)),
        gpu: device.gpu.clone(),
        mesh,
        mesh_replay,
        vk,
        dyn_state: built.dyn_state,
        dynamic: std::iter::once(&recipe_vs_dynamic)
            .chain(recipe_ps_dynamic.as_ref())
            .copied()
            .collect(),
        stages,
        title_memory,
        push_dwords,
        colors,
        depth,
        slots: built.slots,
        depth_bounds: built.depth_bounds,
        stencil: built.stencil,
        rect,
        skip: super::super::skip::SkipCache::new(&name),
        resolve_logged: std::sync::atomic::AtomicU32::new(0),
        fits: Fits { of: Some(Box::new(rec)), made: Mutex::default() },
        name,
    })
}

/// Expand dynamic descriptor tables before taking the descriptor locks.
/// `OLDWOLF_UNLOCKED_DYNAMIC_READS=0` = expand under the locks as before.
/// A draw with a [`NativeGraphics`] pipeline: its state resolved when the
/// list records it, its images when the batch is.
pub(in crate::direct) struct NativeDraw {
    program: Held<Arc<NativeGraphics>>,
    colors: SmallVec<[Held<Arc<Attachment>>; 8]>,
    depth: Option<Held<Arc<Attachment>>>,
    extent: vk::Extent2D,
    indirect: Option<super::super::indirect::Batch>,
    viewport: vk::Viewport,
    scissor: vk::Rect2D,
    topology: vk::PrimitiveTopology,
    depth_bounds: [f32; 2],
    blend_factor: [f32; 4],
    stencil_ref: u32,
    vertices: SmallVec<[(u32, Range, u64); 2]>,
    index: Option<(Range, vk::IndexType)>,
    push: SmallVec<[u32; 32]>,
    _root_buffers: super::super::bindless::RootBuffers,
    reads: SmallVec<[u64; 16]>,
    table_bindings: Vec<super::super::binding_validate::TableBinding>,
    table_spans: Vec<super::super::binding_validate::TableSpan>,
    dynamic_sync: Reach,
    copy_writes: Reach,
    arguments: Arguments,
    mesh: Option<super::super::mesh::MeshDraw>,
    replay: Option<super::super::mesh::replay::Draw>,
    black_diag: Option<Box<BlackDiag>>,
    tree_diag: Option<Box<TreeDiag>>,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    device: Held<Ref<Device>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SkipPipelineFilter {
    Any,
    ReplayOnly,
    MeshOnly,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SkipPipelineRule {
    vs: String,
    ps: String,
    filter: SkipPipelineFilter,
}

fn parse_skip_pipeline_rules(raw: &str) -> Vec<SkipPipelineRule> {
    let mut rules = Vec::new();
    for entry in raw.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        if entry.eq_ignore_ascii_case("replay") {
            rules.push(SkipPipelineRule {
                vs: "*".to_owned(),
                ps: "*".to_owned(),
                filter: SkipPipelineFilter::ReplayOnly,
            });
            continue;
        }
        if entry.eq_ignore_ascii_case("mesh") {
            rules.push(SkipPipelineRule {
                vs: "*".to_owned(),
                ps: "*".to_owned(),
                filter: SkipPipelineFilter::MeshOnly,
            });
            continue;
        }
        let (vs_raw, ps_raw) = match entry.split_once(',') {
            Some((v, p)) => (v.trim(), p.trim()),
            None => (entry.trim(), "*"),
        };
        let norm = |s: &str, prefix: &str| -> String {
            let s = s.strip_prefix(prefix).unwrap_or(s).trim().to_ascii_lowercase();
            if s.is_empty() { "*".to_owned() } else { s }
        };
        rules.push(SkipPipelineRule {
            vs: norm(vs_raw, "vs="),
            ps: norm(ps_raw, "ps="),
            filter: SkipPipelineFilter::Any,
        });
    }
    rules
}

fn skip_pipeline_rules() -> &'static [SkipPipelineRule] {
    static RULES: OnceLock<Vec<SkipPipelineRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        std::env::var("OLDWOLF_SKIP_PIPELINE")
            .map(|v| parse_skip_pipeline_rules(&v))
            .unwrap_or_default()
    })
}

fn match_skip_pipeline(
    rules: &[SkipPipelineRule],
    program_name: &str,
    is_replay: bool,
    is_mesh: bool,
) -> bool {
    if rules.is_empty() {
        return false;
    }
    let mut vs = "";
    let mut ps = "";
    for part in program_name.split_whitespace() {
        if let Some(v) = part.strip_prefix("vs=") {
            vs = v;
        } else if let Some(p) = part.strip_prefix("ps=") {
            ps = p;
        }
    }
    let vs_l = vs.to_ascii_lowercase();
    let ps_l = ps.to_ascii_lowercase();
    let matches_part = |pat: &str, val: &str| -> bool {
        pat == "*" || (!val.is_empty() && val.starts_with(pat))
    };
    rules.iter().any(|r| {
        let kind_ok = match r.filter {
            SkipPipelineFilter::Any => true,
            SkipPipelineFilter::ReplayOnly => is_replay,
            SkipPipelineFilter::MeshOnly => is_mesh,
        };
        kind_ok && matches_part(&r.vs, &vs_l) && matches_part(&r.ps, &ps_l)
    })
}

fn should_skip_pipeline(program: &NativeGraphics) -> bool {
    let rules = skip_pipeline_rules();
    if !match_skip_pipeline(
        rules,
        &program.name,
        program.mesh_replay.is_some(),
        program.mesh.is_some(),
    ) {
        return false;
    }
    static LOGGED: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());
    let mut logged = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
    let n = match logged.iter_mut().find(|(name, _)| name == &program.name) {
        Some((_, count)) => {
            *count += 1;
            *count
        }
        None => {
            logged.push((program.name.clone(), 1));
            1
        }
    };
    if n == 1 || n.is_power_of_two() && n >= 64 {
        eprintln!(
            "oldwolf skip pipeline | {} replay={} mesh={} skipped={n}",
            program.name,
            program.mesh_replay.is_some(),
            program.mesh.is_some(),
        );
    }
    true
}

impl NativeDraw {
    pub(in crate::direct) fn shader_name(&self) -> &str {
        &self.program.name
    }

    pub(in crate::direct) fn checkpoint_label(&self) -> String {
        format!(
            "graphics pass first={} mesh={} replay={} extent={}x{}",
            self.program.name, self.mesh.is_some(), self.replay.is_some(),
            self.scissor.extent.width, self.scissor.extent.height,
        )
    }

    pub(super) fn program_ids(&self) -> (usize, usize) {
        (Arc::as_ptr(&self.program.vk).addr(), Arc::as_ptr(&self.program).addr())
    }

    /// The rule by which this draw may change places with others of its pass:
    /// it writes depth, compared one way, covers what lies behind and leaves
    /// nothing else. `None`: its place can be seen. `tests`: a stencil test may
    /// be among it if it reads no bit that it writes: draws of one rule write
    /// the same bits, so the test comes out the same wherever it stands.
    pub(super) fn order_free(&self, tests: bool) -> Option<super::group::Free> {
        use vk::{CompareOp as Op, StencilOp};
        let s = self.program.dyn_state.as_ref()?;
        let one_way = matches!(s.depth_compare_op, Op::LESS | Op::LESS_OR_EQUAL | Op::GREATER | Op::GREATER_OR_EQUAL);
        if !(one_way && s.depth_test_enable && s.depth_write_enable && self.depth.is_some())
            || s.depth_bounds_test_enable
            || self.program.depth_bounds
            || self.program.vk.recipe.dual_src
            || self.colors.len() > 8
            || self.may_write_shader_memory()
        {
            return None;
        }
        let mut masks = [0u8; 8];
        for (at, mask) in masks.iter_mut().enumerate().take(self.colors.len()) {
            if s.color_blend_enables.get(at).is_none_or(|&on| on != vk::FALSE) {
                return None;
            }
            *mask = s.color_write_masks.get(at)?.as_raw() as u8;
        }
        let stencil = if s.stencil_test_enable {
            // The nearest draw's value stays, like a color.
            let sets = |o: &vk::StencilOpState| {
                (o.compare_op == Op::ALWAYS || tests && tests_what_stays(o))
                    && o.pass_op == StencilOp::REPLACE
                    && o.depth_fail_op == StencilOp::KEEP
            };
            if !sets(&s.stencil_front) || !sets(&s.stencil_back) {
                return None;
            }
            Some([s.stencil_front.write_mask, s.stencil_back.write_mask])
        } else {
            None
        };
        Some(super::group::Free {
            compare: s.depth_compare_op,
            seen: masks != [0; 8] || stencil.is_some(),
            masks,
            stencil,
        })
    }

    pub(in crate::direct) fn is_mesh_draw(&self) -> bool {
        self.mesh.is_some() || self.replay.is_some()
    }

    pub(in crate::direct) fn has_mesh_list(&self) -> bool {
        self.mesh.as_ref().is_some_and(|m| m.list.is_some())
    }

    pub(super) fn prepare(
        list: &List,
        state: &mut super::super::ListState,
        program: Held<Arc<NativeGraphics>>,
        arguments: Arguments,
    ) -> Result<Option<Self>> {
        ensure!(program.mesh.is_none() && program.mesh_replay.is_none(), "mesh pipeline requires a mesh dispatch");
        let arguments = match arguments {
            Arguments::Linear { count, instances, start, instance } => {
                let (count, instances) =
                    super::super::indirect_guard::clamp_direct_draw(count, instances, &program.name);
                if count == 0 || instances == 0 {
                    return Ok(None);
                }
                Arguments::Linear { count, instances, start, instance }
            }
            Arguments::Indexed { count, instances, start, vertex, instance } => {
                let (count, instances) =
                    super::super::indirect_guard::clamp_direct_draw(count, instances, &program.name);
                if count == 0 || instances == 0 {
                    return Ok(None);
                }
                Arguments::Indexed { count, instances, start, vertex, instance }
            }
        };
        Self::prepare_inner(list, state, program, arguments, None, None)
    }

    pub(super) fn prepare_indirect(
        list: &List,
        state: &mut super::super::ListState,
        program: Held<Arc<NativeGraphics>>,
        batch: super::super::indirect::Batch,
    ) -> Result<Option<Self>> {
        use crate::signature::IndirectKind;
        ensure!(program.mesh.is_none() && program.mesh_replay.is_none(), "mesh pipeline requires mesh arguments");
        let arguments = match batch.kind {
            IndirectKind::Draw => Arguments::Linear { count: 0, instances: 0, start: 0, instance: 0 },
            IndirectKind::DrawIndexed => Arguments::Indexed { count: 0, instances: 0, start: 0, vertex: 0, instance: 0 },
            _ => bail!("non-draw indirect arguments"),
        };
        Self::prepare_inner(list, state, program, arguments, None, Some(batch))
    }

    pub(in crate::direct) fn prepare_mesh(
        list: &List,
        state: &mut super::super::ListState,
        program: Held<Arc<NativeGraphics>>,
        launch: super::super::mesh::MeshLaunch,
    ) -> Result<Option<Self>> {
        ensure!(program.mesh.is_some() || program.mesh_replay.is_some(), "non-mesh pipeline in mesh dispatch");
        let launch = match launch {
            super::super::mesh::MeshLaunch::Direct { groups } => {
                let groups = super::super::indirect_guard::clamp_direct_mesh_groups(groups, &program.name);
                if groups == 0 {
                    return Ok(None);
                }
                super::super::mesh::MeshLaunch::Direct { groups }
            }
            other => other,
        };
        Self::prepare_inner(
            list,
            state,
            program,
            Arguments::Linear { count: 0, instances: 0, start: 0, instance: 0 },
            Some(launch),
            None,
        )
    }

    fn prepare_inner(
        list: &List,
        state: &mut super::super::ListState,
        program: Held<Arc<NativeGraphics>>,
        arguments: Arguments,
        mesh_launch: Option<super::super::mesh::MeshLaunch>,
        indirect: Option<super::super::indirect::Batch>,
    ) -> Result<Option<Self>> {
        if program.skip.should_skip(crate::copy_backing::frame_number()) {
            super::super::checkpoints::note_skip_or_miss("gfx_skip", &program.name, "skip_list");
            super::super::skip::note_skipped(false, &program.name);
            return Ok(None);
        }
        if should_skip_pipeline(&program) {
            super::super::checkpoints::note_skip_or_miss("gfx_skip", &program.name, "explicit_skip");
            crate::status::skip(&crate::status::SKIPPED_DRAWS, "graphics_explicit_skip");
            return Ok(None);
        }
        let g = &state.graphics;
        if super::super::binding_validate::validate_bindings() {
            use super::super::binding_validate as validation;
            let mut valid = true;
            if g.targets.colors.len() != program.colors.len() {
                validation::log_mismatch("render_target", "color_target_count", &program.name, "color",
                    &format!("{} attachments", program.colors.len()), &format!("{} attachments", g.targets.colors.len()), "skip-draw");
                valid = false;
            }
            for (slot, (view, expected)) in g.targets.colors.iter().zip(&program.colors).enumerate() {
                if view.format != *expected {
                    validation::log_mismatch("render_target", "format_mismatch", &program.name, &format!("color[{slot}]"),
                        &format!("{expected:?}"), &format!("{:?} resource={:p}", view.format, &*view.resource), "skip-draw");
                    valid = false;
                }
            }
            if program.depth != vk::Format::UNDEFINED
                && g.targets.depth.as_ref().is_none_or(|view| view.format != program.depth)
            {
                validation::log_mismatch("render_target", "missing_or_wrong_depth_format", &program.name, "depth",
                    &format!("{:?}", program.depth), &format!("{:?}", g.targets.depth.as_ref().map(|view| view.format)), "skip-draw");
                valid = false;
            }
            if !valid && validation::skip_invalid_bindings() {
                return Ok(None);
            }
        }
        ensure!(g.targets.colors.len() == program.colors.len(), "{} targets bound for {}", g.targets.colors.len(), program.colors.len());
        let mut extent = None;
        for (view, &format) in g.targets.colors.iter().zip(&program.colors) {
            ensure!(view.format == format, "target format {:?} for {format:?}", view.format);
            ensure!(extent.is_none_or(|e| e == view.extent), "targets of different sizes");
            extent = Some(view.extent);
        }
        let depth = if program.depth == vk::Format::UNDEFINED {
            None
        } else {
            let view = state.holds.of(g.targets.depth.as_ref().context("no depth target")?);
            ensure!(view.format == program.depth, "depth format {:?} for {:?}", view.format, program.depth);
            static CLIP: OnceLock<bool> = OnceLock::new();
            let clip = *CLIP.get_or_init(|| std::env::var_os("OLDWOLF_CLIP_ATTACHMENT_EXTENT").is_none_or(|v| v != "0"));
            let depth_extent = view.extent;
            if let Some(color_extent) = extent.filter(|&size| size != depth_extent) {
                ensure!(clip, "depth size differs");
                extent = Some(vk::Extent2D {
                    width: color_extent.width.min(depth_extent.width),
                    height: color_extent.height.min(depth_extent.height),
                });
                static LOGGED: AtomicU64 = AtomicU64::new(0);
                let n = LOGGED.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 4 || n.is_power_of_two() {
                    eprintln!("oldwolf clipped depth rendering area | n={n} shader={} color={color_extent:?} depth={depth_extent:?} render={extent:?}", program.name);
                }
            } else {
                extent = Some(depth_extent);
            }
            Some(view)
        };
        let Viewport { x, y, width, height, min, max } = g.viewport.context("no viewport")?;
        ensure!(width > 0.0 && height > 0.0 && [x, y, width, height].iter().all(|v| v.is_finite())
            && (0.0..=1.0).contains(&min) && (0.0..=1.0).contains(&max), "invalid viewport");
        // A PSO with no attachments can still run shaders with storage side
        // effects. Vulkan only needs the raster area and a layer count.
        let extent = extent.unwrap_or_else(|| {
            let limits = &list.device.gpu.properties.limits;
            vk::Extent2D {
                width: ((x + width).ceil() as u32).clamp(1, limits.max_framebuffer_width),
                height: ((y + height).ceil() as u32).clamp(1, limits.max_framebuffer_height),
            }
        });
        let viewport = vk::Viewport { x, y: y + height, width, height: -height, min_depth: min, max_depth: max };
        let scissor = scissor_rect(g.scissor.unwrap_or(Scissor { left: 0, top: 0, right: i32::MAX, bottom: i32::MAX }), extent);
        if scissor.extent.width == 0 || scissor.extent.height == 0 {
            return Ok(None);
        }
        let topology = if mesh_launch.is_some() {
            vk::PrimitiveTopology::TRIANGLE_LIST
        } else {
            match g.topology {
                4 => vk::PrimitiveTopology::TRIANGLE_LIST,
                5 => vk::PrimitiveTopology::TRIANGLE_STRIP,
                // Rectangles (as legacy `draw.rs`): a triangle each, completed
                // by the pipeline's geometry program.
                17 if program.rect => vk::PrimitiveTopology::TRIANGLE_LIST,
                t => bail!("topology {t}"),
            }
        };
        let device = &list.device;
        let mut vertices = SmallVec::new();
        for &slot in &program.slots {
            let b = g.vertices[slot as usize].with_context(|| format!("vertex slot {slot} unbound"))?;
            vertices.push((slot, Range::new_cached(device, &mut state.vb_cache, &state.holds, b.address, b.size)?, u64::from(b.stride_or_format)));
        }
        let index = if mesh_launch.is_none()
            && let Arguments::Indexed { .. } = arguments
        {
            let b = g.index.context("no index buffer")?;
            let kind = match b.stride_or_format {
                42 => vk::IndexType::UINT32,
                57 => vk::IndexType::UINT16,
                f => bail!("index format {f}"),
            };
            Some((Range::new_cached(device, &mut state.vb_cache, &state.holds, b.address, b.size)?, kind))
        } else {
            None
        };
        let _descriptor_gate = device.descriptor_mutation();
        let _mappings = crate::guest::root_host::enabled().then(super::super::held::title_memory_reading);
        if program.title_memory {
            crate::title_memory::prepare();
        }
        let mut views = super::super::descriptors::Look::new(device);
        let (set, layout) = views.native().context("native set unavailable")?;
        let heaps = state.bound_heaps.each_ref().map(|h| h.as_ref().map_or(0, |h| h.start));
        let mut push: SmallVec<[u32; 32]> = smallvec::smallvec![0u32; program.push_dwords as usize];
        let mut root_buffers = super::super::bindless::RootBuffers::default();
        root_buffers.retain_heaps(&state.bound_heaps, &state.holds);
        let mut mesh_push = [0; 32];
        let mut reads: SmallVec<[u64; 16]> = SmallVec::with_capacity(program.stages.iter().map(|stage| stage.table_uses.len()).sum());
        use super::super::binding_validate::{self as validation, TableBinding};
        let mut table_bindings = Vec::new();
        let mut table_spans = Vec::new();
        let mut dynamic_sync = Reach::default();
        let mut copy_writes = Reach::default();
        let lazy = crate::image::lazy_textures_on();
        let validate = validation::validate_bindings() || validation::guard_gpu_writes();
        for stage in &program.stages {
            root_buffers.admit_in_place_roots(device, &state.roots[1], &program.name, &stage.push)?;
        }
        let record_log = record_log_key(&program.name).filter(|k| record_log_first(k));
        let mut record_uses: Vec<(String, u64)> = Vec::new();
        // The list is only looked at here: each title thread keeps one.
        thread_local!(static RANGES: std::cell::Cell<Vec<(u32, usize, u64)>> = const { std::cell::Cell::new(Vec::new()) });
        let mut ranges = RANGES.take();
        for (i, s) in program.stages.iter().enumerate() {
            let writes_before_stage = copy_writes.mark();
            ranges.clear();
            resolve_push(
                device,
                &views,
                &state.roots[1],
                heaps,
                &program.name,
                &s.push,
                s.base,
                if i == 0 && program.mesh_replay.is_some() { &mut mesh_push } else { &mut push },
                &mut ranges,
                &mut root_buffers,
                &state.holds,
                true,
            )
            .with_context(|| format!("graphics shader stage {i} ({})", program.name))?;
            if crate::live::on(crate::live::Id::FastDispatchPrep) {
                let mut slot_map: [Option<(usize, u64)>; 32] = [None; 32];
                for &(idx, root_slot, base) in &ranges {
                    let k = idx as usize;
                    if k < slot_map.len() && slot_map[k].is_none() {
                        slot_map[k] = Some((root_slot, base));
                    }
                }
                let copy_on = crate::copy_backing::enabled();
                for &(index, offset) in &s.table_uses {
                    let found = if (index as usize) < slot_map.len() {
                        slot_map[index as usize]
                    } else {
                        ranges.iter().find(|r| r.0 == index).map(|&(_, rs, b)| (rs, b))
                    };
                    if let Some((root_slot, base)) = found {
                        let at = base + u64::from(offset) * 32;
                        reads.push(at);
                        if record_log.is_some() {
                            record_uses.push((format!("stage={i} table={index:?} entry={offset:?} root_slot={root_slot:?}"), at));
                        }
                        if copy_on
                            && super::super::bindless::table_may_write(&state.roots[1], root_slot, offset)
                        {
                            copy_writes.push(at);
                        }
                        if validate {
                            let binding = TableBinding { base, root_slot, index: offset,
                                class: state.roots[1].table_entry_class(root_slot, offset) };
                            if !table_bindings.contains(&binding) {
                                table_bindings.push(binding);
                            }
                        }
                    }
                }
            } else {
                for &(index, offset) in &s.table_uses {
                    if let Some(&(_, root_slot, base)) = ranges.iter().find(|r| r.0 == index) {
                        let at = base + u64::from(offset) * 32;
                        reads.push(at);
                        if record_log.is_some() {
                            record_uses.push((format!("stage={i} table={index:?} entry={offset:?} root_slot={root_slot:?}"), at));
                        }
                        if crate::copy_backing::enabled()
                            && super::super::bindless::table_may_write(&state.roots[1], root_slot, offset)
                        {
                            copy_writes.push(at);
                        }
                        if validate {
                            let binding = TableBinding { base, root_slot, index: offset,
                                class: state.roots[1].table_entry_class(root_slot, offset) };
                            if !table_bindings.contains(&binding) {
                                table_bindings.push(binding);
                            }
                        }
                    }
                }
            }
            let dynamic = program.dynamic.get(i) == Some(&true);
            if validate {
                validation::add_table_spans(&state.roots[1], &ranges, dynamic, &mut table_spans);
            }
            if dynamic {
                super::super::bindless::dynamic_reads(&state.roots[1], &s.push, &mut dynamic_sync, &mut copy_writes);
                if !lazy {
                    reads.extend(std::mem::take(&mut dynamic_sync).iter());
                }
            }
            // A writing pixel shader does not promote vertex-only UAVs
            // (or vice versa). Missing module metadata stays conservative.
            let recipe = &program.vk.recipe;
            let stage = if i == 0 { Some(&recipe.vs) } else { recipe.ps.as_ref() };
            if stage.and_then(|stage| stage.buffer_effects.get()).is_some_and(|e| !e.may_write()) {
                copy_writes.cut(writes_before_stage);
            }
        }
        RANGES.set(ranges);
        let (mesh, replay_launch) = match (program.mesh, mesh_launch) {
            (Some(meta), Some(launch)) => (Some(super::super::mesh::resolve_mesh_draw(
                meta, device, &mut views, &state.roots[1], heaps, launch, program.shows_order(), &mut dynamic_sync,
            )?), None),
            (None, launch) => (None, launch),
            _ => (None, None),
        };
        // Pieces that are in order each: a merge, and no sorting.
        if crate::live::on(crate::live::Id::FastDispatchPrep) {
            if reads.len() > 1 && reads.windows(2).any(|w| w[0] >= w[1]) {
                reads.sort_unstable();
                reads.dedup();
            }
        } else {
            reads.sort();
            reads.dedup();
        }
        dynamic_sync.settle();
        copy_writes.settle();
        // Observe raw CPU-copied records before the source descriptor slots
        // can be overwritten. Submission rechecks the volatile record words.
        views.finish(device, &reads, &dynamic_sync);
        let black_diag = black_diag_match(&program.name).map(|ps_key| {
            Box::new(capture_black_diag(&ps_key, &state.roots[1], &views))
        });
        if super::super::placed::swap::asks(&program.name) {
            find_swapped(&state.roots[1], &views);
        }
        let tree_diag = tree_diag_match(&program.name).map(|vs_key| {
            Box::new(capture_tree_diag(&vs_key, &state.roots[1], &views, mesh.as_ref()))
        });
        if let Some(key) = &record_log {
            eprintln!("oldwolf record log | ps={key} program={} push={:?}", program.name, push);
            for (what, at) in &record_uses {
                eprintln!("oldwolf record log | ps={key} {what} at={at:#x} {}", views.describe(*at));
            }
            for at in dynamic_sync.iter() {
                eprintln!("oldwolf record log | ps={key} dynamic at={at:#x} {}", views.describe(at));
            }
        }
        // Bring-up: what each pipeline's first draws resolve.
        // Read-only fast path once logged so hot draws avoid a shared atomic RMW.
        if program.resolve_logged.load(Ordering::Relaxed) < 2 {
            let n = program.resolve_logged.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 2 {
                use super::super::descriptors::Slot;
                let images: Vec<String> = reads
                    .iter()
                    .map(|&at| {
                        let kind = match views.slot(at) {
                            Some(Slot::Image(v)) => {
                                let res_img = v.resident_image();
                                format!(
                                    "image {:?} res-format={} init={} {}",
                                    res_img.as_ref().map(|i| (i.format, i.extent)),
                                    v.resource.desc.format,
                                    res_img.as_ref().is_some_and(|i| i.is_initialized()),
                                    v.placed.as_ref().map_or("committed".into(), |p| p.state())
                                )
                            }
                            Some(Slot::Buffer(_) | Slot::Plain { .. }) => "buffer".into(),
                            Some(Slot::Constant { .. }) => "constant".into(),
                            Some(Slot::Sampler(_)) => "sampler".into(),
                            Some(Slot::Null) => "null".into(),
                            Some(Slot::Address { .. }) => "title-address".into(),
                            None => "none".into(),
                        };
                        format!("{at:#x}={kind}")
                    })
                    .collect();
                println!(
                    "oldwolf native draw resolve | {} uses={:?} dynamic={:?} reads={} slots={:?} heaps={heaps:x?}",
                    program.name,
                    program.stages.iter().map(|s| s.table_uses.clone()).collect::<Vec<_>>(),
                    program.dynamic,
                    reads.len(),
                    images
                );
            }
        }
        drop(views);
        drop(_descriptor_gate);
        if super::super::pipeline::stubbing() && !super::super::pipeline::wait_for_pending()
            && !crate::image_memory::scratch_budget() && !program.ready()
        {
            device.compute_compiler.enqueue_graphics(&program);
            super::super::checkpoints::note_skip_or_miss("gfx_pending", &program.name, "compiling");
            crate::status::skip(&crate::status::SKIPPED_DRAWS, "graphics_pending");
            return Ok(None);
        }
        if program.vk.recipe.is_quarantined()? {
            super::super::checkpoints::note_skip_or_miss("gfx_quarantined", &program.name, "quarantined");
            crate::status::skip(&crate::status::SKIPPED_DRAWS, "graphics_quarantined");
            return Ok(None);
        }
        static DEFER_RASTER: OnceLock<bool> = OnceLock::new();
        let defer_raster = *DEFER_RASTER.get_or_init(|| {
            std::env::var_os("OLDWOLF_DEFER_RASTER_DRAWS").is_none_or(|v| v != "0")
        });
        if crate::pipeline_cache::demand_graphics_pso() {
            device.compute_compiler.request_graphics(&program)?;
            if !crate::pipeline_cache::parallel_title_pipelines() && defer_raster
                && indirect.is_none() && program.mesh.is_none() && program.mesh_replay.is_none()
                && !program.ready() && !g.targets.colors.is_empty() && depth.is_none()
                && copy_writes.is_empty() && !program.dynamic.iter().any(|&dynamic| dynamic)
                && std::iter::once(&program.vk.recipe.vs).chain(program.vk.recipe.ps.iter()).all(|stage|
                    stage.buffer_effects.get().is_some_and(|effects| !effects.may_write()))
            {
                crate::status::count(&crate::status::GFX_WAITING_DRAWS);
                return Ok(None);
            }
        } else {
            program.pipeline(&device.compute_compiler)?;
        }
        let replay = program.mesh_replay.zip(replay_launch).map(|(replay, launch)| {
            super::super::mesh::replay::Draw::new(replay, set, layout, mesh_push, launch)
        });
        Ok(Some(Self {
            program,
            colors: g.targets.colors.iter().map(|view| state.holds.of(view)).collect(),
            depth,
            extent,
            indirect,
            viewport,
            scissor,
            topology,
            depth_bounds: g.depth_bounds.unwrap_or([0.0, 1.0]),
            blend_factor: g.blend_factor.unwrap_or([1.0; 4]),
            stencil_ref: g.stencil_ref,
            vertices,
            index,
            push,
            _root_buffers: root_buffers,
            reads,
            table_bindings,
            table_spans,
            dynamic_sync,
            copy_writes,
            arguments,
            mesh,
            replay,
            black_diag,
            tree_diag,
            set,
            layout,
            device: state.holds.of(device),
        }))
    }

    pub(in crate::direct) fn pipeline_pending(&self) -> bool {
        self.program.current_pipeline().is_none() && !self.program.ready()
    }

    /// Waits for this draw's graphics pipeline to finish compiling (or fail)
    /// without holding any shared device/queue locks, so other lanes continue.
    pub(in crate::direct) fn wait_pipeline_ready(&self, shutdown: &AtomicBool) {
        if !self.pipeline_pending() {
            return;
        }
        if !self.program.vk.queued.load(Ordering::Acquire)
            && !self.program.vk.demanded.load(Ordering::Acquire)
        {
            let _ = self.device.compute_compiler.request_graphics(&self.program);
        }
        let mut st = self.program.vk.stage.lock().unwrap_or_else(|e| e.into_inner());
        while matches!(*st, GfxStage::Unbuilt | GfxStage::BuildingFast)
            && !shutdown.load(Ordering::Acquire)
        {
            let (next, _) = self
                .program
                .vk
                .stage_cv
                .wait_timeout(st, std::time::Duration::from_millis(5))
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }
    }

    pub(in crate::direct) fn pending_pipeline_key(&self) -> blake3::Hash {
        blake3::Hash::from_bytes(self.program.vk.recipe.vk_key)
    }

    #[cfg(test)]
    pub(in crate::direct) fn test_pending_draw(
        device: &Ref<Device>,
        target: Arc<Attachment>,
    ) -> Result<(Self, Arc<NativeGraphics>)> {
        let (set, layout) = {
            let mut views = device.views.lock().unwrap_or_else(|e| e.into_inner());
            views.ensure_test_bindless(device);
            let b = views.bindless.as_ref().context("native set unavailable")?;
            (b.set, b.layout)
        };
        let spv_words = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let rename_entry = |words: &mut Vec<u32>| {
            let mut at = 5;
            while at < words.len() {
                let (n, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
                if n == 0 {
                    break;
                }
                if op == 15 && n >= 4 {
                    let mut out = Vec::with_capacity(words.len());
                    out.extend_from_slice(&words[..at]);
                    let mut k = at + 3;
                    while k < at + n {
                        let w = words[k];
                        k += 1;
                        if (w & 0xff) == 0
                            || (w & 0xff00) == 0
                            || (w & 0xff0000) == 0
                            || (w & 0xff000000) == 0
                        {
                            break;
                        }
                    }
                    let iface = &words[k..at + n];
                    let new_len = 3 + 2 + iface.len();
                    out.push(((new_len as u32) << 16) | 15);
                    out.push(words[at + 1]);
                    out.push(words[at + 2]);
                    out.push(u32::from_le_bytes(*b"main"));
                    out.push(0);
                    out.extend_from_slice(iface);
                    out.extend_from_slice(&words[at + n..]);
                    *words = out;
                    return;
                }
                at += n;
            }
        };
        let mut vs_words =
            spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_present_probe.vs.spv")));
        let mut ps_words =
            spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_present_probe.ps.spv")));
        rename_entry(&mut vs_words);
        rename_entry(&mut ps_words);
        let mk_prep = |words: Vec<u32>, stage: u32| -> Arc<Prepared> {
            let word_count = words.len();
            Arc::new(Prepared {
                buffer_effects: OnceLock::new(),
                words,
                word_count,
                threads: [1, 1, 1],
                cache_path: None,
                push: Vec::new(),
                push_dwords: 0,
                table_uses: Vec::new(),
                dynamic_tables: false,
                stage,
                push_base: 0,
                io_vars: Vec::new(),
                attributes: Vec::new(),
                colors: 1,
                writes_depth: false,
                samplers: Vec::new(),
                mesh: None,
                mesh_replay: None,
            })
        };
        let vs = mk_prep(vs_words, 0);
        let ps = mk_prep(ps_words, 1);
        let mut blend = [0u32; 82];
        for rt in 0..8 {
            let at = 2 + rt * 10;
            blend[at + 2..at + 8].copy_from_slice(&[2, 1, 1, 2, 1, 1]);
            blend[at + 8] = 4;
            blend[at + 9] = 15;
        }
        let rec = super::precompile::RecordedGraphicsPso {
            full_key: [0x5Au8; 32],
            mesh: false,
            rect: false,
            samples: 1,
            vs_hash: [0x31u8; 32],
            ps_hash: Some([0x32u8; 32]),
            colors: vec![28],
            dsv: 0,
            inputs: Vec::new(),
            vs_in_sig: Vec::new(),
            vs_out_sig: Vec::new(),
            ps_in_sig: Vec::new(),
            blend,
            sample_mask: u32::MAX,
            raster: [3, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            depth: [0, 0, 8, 0, 0xffff, 1, 1, 1, 8, 1, 1, 1, 8],
            depth_bounds: false,
        };
        let (_, recipe) = build_recipe_from_recorded(
            &device.gpu,
            layout,
            &rec,
            vs,
            Some(ps),
            eds_enabled(&device.gpu),
        )?;
        let vk = Arc::new(VkGraphicsHandle {
            gpu: device.gpu.clone(),
            recipe,
            cache: None,
            shared: None,
            mesh_compute: OnceLock::new(),
            active: AtomicU64::new(0),
            stage: Mutex::new(GfxStage::Unbuilt),
            stage_cv: Condvar::new(),
            retired_local: Mutex::new(Vec::new()),
            counted: AtomicBool::new(false),
            queued: AtomicBool::new(true),
            demanded: AtomicBool::new(true),
            upgrade_queued: AtomicBool::new(false),
            early_z_code: std::sync::atomic::AtomicU8::new(u8::MAX),
            pipe_break: Default::default(),
            variants: None,
            short: None,
            name: "test_pending_gfx".to_owned(),
        });
        let program = Arc::new(NativeGraphics {
            gpu: device.gpu.clone(),
            mesh: None,
            mesh_replay: None,
            vk,
            dyn_state: None,
            stages: Vec::new(),
            title_memory: false,
            dynamic: Vec::new(),
            push_dwords: 0,
            colors: vec![target.format],
            depth: vk::Format::UNDEFINED,
            slots: Vec::new(),
            instance_slots: 0,
            depth_bounds: false,
            stencil: false,
            rect: false,
            name: "test_pending_gfx".to_owned(),
            skip: super::super::skip::SkipCache::new("test_pending_gfx"),
            resolve_logged: std::sync::atomic::AtomicU32::new(0),
            fits: Fits::default(),
        });
        let extent = target.extent;
        let draw = Self {
            program: Held::own(program.clone()),
            colors: smallvec::smallvec![Held::own(target)],
            depth: None,
            extent,
            indirect: None,
            viewport: vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: extent.width as f32,
                height: extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            },
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            depth_bounds: [0.0, 1.0],
            blend_factor: [1.0; 4],
            stencil_ref: 0,
            vertices: SmallVec::new(),
            index: None,
            push: SmallVec::new(),
            _root_buffers: super::super::bindless::RootBuffers::default(),
            reads: SmallVec::new(),
            table_bindings: Vec::new(),
            table_spans: Vec::new(),
            dynamic_sync: Reach::default(),
            copy_writes: Reach::default(),
            arguments: Arguments::Linear {
                count: 3,
                instances: 1,
                start: 0,
                instance: 0,
            },
            mesh: None,
            replay: None,
            black_diag: None,
            tree_diag: None,
            set,
            layout,
            device: Held::own(device.clone()),
        };
        Ok((draw, program))
    }

    #[cfg(test)]
    pub(in crate::direct) fn test_bench_program(
        device: &Ref<Device>,
        target: &Attachment,
        variant: u32,
        cull_mode: u32,
    ) -> Result<(Arc<NativeGraphics>, vk::DescriptorSet, vk::PipelineLayout)> {
        let (set, layout) = {
            let mut views = device.views.lock().unwrap_or_else(|e| e.into_inner());
            views.ensure_test_bindless(device);
            let b = views.bindless.as_ref().context("native set unavailable")?;
            (b.set, b.layout)
        };
        let spv_words = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let rename_entry = |words: &mut Vec<u32>| {
            let mut at = 5;
            while at < words.len() {
                let (n, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
                if n == 0 {
                    break;
                }
                if op == 15 && n >= 4 {
                    let mut out = Vec::with_capacity(words.len());
                    out.extend_from_slice(&words[..at]);
                    let mut k = at + 3;
                    while k < at + n {
                        let w = words[k];
                        k += 1;
                        if (w & 0xff) == 0
                            || (w & 0xff00) == 0
                            || (w & 0xff0000) == 0
                            || (w & 0xff000000) == 0
                        {
                            break;
                        }
                    }
                    let iface = &words[k..at + n];
                    let new_len = 3 + 2 + iface.len();
                    out.push(((new_len as u32) << 16) | 15);
                    out.push(words[at + 1]);
                    out.push(words[at + 2]);
                    out.push(u32::from_le_bytes(*b"main"));
                    out.push(0);
                    out.extend_from_slice(iface);
                    out.extend_from_slice(&words[at + n..]);
                    *words = out;
                    return;
                }
                at += n;
            }
        };
        let mut vs_words =
            spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_present_probe.vs.spv")));
        let mut ps_words =
            spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_present_probe.ps.spv")));
        rename_entry(&mut vs_words);
        rename_entry(&mut ps_words);
        let mk_prep = |words: Vec<u32>, stage: u32| -> Arc<Prepared> {
            let word_count = words.len();
            Arc::new(Prepared {
                buffer_effects: OnceLock::new(),
                words,
                word_count,
                threads: [1, 1, 1],
                cache_path: None,
                push: Vec::new(),
                push_dwords: 16,
                table_uses: Vec::new(),
                dynamic_tables: false,
                stage,
                push_base: 0,
                io_vars: Vec::new(),
                attributes: Vec::new(),
                colors: 1,
                writes_depth: false,
                samplers: Vec::new(),
                mesh: None,
                mesh_replay: None,
            })
        };
        let vs = mk_prep(vs_words, 0);
        let ps = mk_prep(ps_words, 1);
        let mut blend = [0u32; 82];
        for rt in 0..8 {
            let at = 2 + rt * 10;
            blend[at + 2..at + 8].copy_from_slice(&[2, 1, 1, 2, 1, 1]);
            blend[at + 8] = 4;
            blend[at + 9] = 15;
        }
        let mut full_key = [0x5Au8; 32];
        full_key[0..4].copy_from_slice(&variant.to_le_bytes());
        let rec = super::precompile::RecordedGraphicsPso {
            full_key,
            mesh: false,
            rect: false,
            samples: 1,
            vs_hash: [0x31u8; 32],
            ps_hash: Some([0x32u8; 32]),
            colors: vec![28],
            dsv: 0,
            inputs: Vec::new(),
            vs_in_sig: Vec::new(),
            vs_out_sig: Vec::new(),
            ps_in_sig: Vec::new(),
            blend,
            sample_mask: u32::MAX,
            raster: [3, cull_mode, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            depth: [0, 0, 8, 0, 0xffff, 1, 1, 1, 8, 1, 1, 1, 8],
            depth_bounds: false,
        };
        let built = build_recipe_core(
            &device.gpu,
            layout,
            &rec,
            vs,
            Some(ps),
            eds_enabled(&device.gpu),
        )?;
        let name = format!("vs={:016x} ps={:016x}", 0x1000_0000_0000_0000u64 + u64::from(variant), 0x2000_0000_0000_0000u64 + u64::from(variant));
        let vk = Arc::new(VkGraphicsHandle {
            gpu: device.gpu.clone(),
            recipe: built.recipe,
            cache: None,
            shared: None,
            mesh_compute: OnceLock::new(),
            active: AtomicU64::new(0),
            stage: Mutex::new(GfxStage::Unbuilt),
            stage_cv: Condvar::new(),
            retired_local: Mutex::new(Vec::new()),
            counted: AtomicBool::new(false),
            queued: AtomicBool::new(false),
            demanded: AtomicBool::new(false),
            upgrade_queued: AtomicBool::new(false),
            early_z_code: std::sync::atomic::AtomicU8::new(u8::MAX),
            pipe_break: Default::default(),
            variants: None,
            short: None,
            name: name.clone(),
        });
        let program = Arc::new(NativeGraphics {
            gpu: device.gpu.clone(),
            mesh: None,
            mesh_replay: None,
            vk,
            dyn_state: built.dyn_state,
            stages: Vec::new(),
            title_memory: false,
            dynamic: Vec::new(),
            push_dwords: 16,
            colors: vec![target.format],
            depth: vk::Format::UNDEFINED,
            slots: Vec::new(),
            instance_slots: 0,
            depth_bounds: false,
            stencil: false,
            rect: false,
            skip: super::super::skip::SkipCache::new(&name),
            name,
            resolve_logged: std::sync::atomic::AtomicU32::new(0),
            fits: Fits { of: Some(Box::new(rec)), made: Mutex::default() },
        });
        let _ = program.build_initial(true, true);
        assert!(program.current_pipeline().is_some(), "bench graphics PSO build failed");
        Ok((program, set, layout))
    }

    /// Shaders of `program` write no memory, as nearly all of the title's do.
    #[cfg(test)]
    pub(in crate::direct) fn test_writes_nothing(program: &NativeGraphics) {
        let nothing = super::super::bindless::BufferEffects {
            raw: false, typed: false, image: false, physical_stores: 0, raw_title_address: false,
        };
        let recipe = &program.vk.recipe;
        for stage in std::iter::once(&recipe.vs).chain(recipe.ps.as_ref()) {
            let _ = stage.buffer_effects.set(nothing);
        }
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::direct) fn test_bench_program_with_stages(
        device: &Ref<Device>,
        target: &Attachment,
        depth: Option<&Attachment>,
        variant: u32,
        cull_mode: u32,
        stages: Vec<StageUse>,
        dynamic: Vec<bool>,
        push_dwords: u32,
        slots: Vec<u32>,
        mesh: Option<crate::spirv::mesh::vertex::MeshMeta>,
    ) -> Result<(Arc<NativeGraphics>, vk::DescriptorSet, vk::PipelineLayout)> {
        let (set, layout) = {
            let mut views = device.views.lock().unwrap_or_else(|e| e.into_inner());
            views.ensure_test_bindless(device);
            let b = views.bindless.as_ref().context("native set unavailable")?;
            (b.set, b.layout)
        };
        let spv_words = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let rename_entry = |words: &mut Vec<u32>| {
            let mut at = 5;
            while at < words.len() {
                let (n, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
                if n == 0 {
                    break;
                }
                if op == 15 && n >= 4 {
                    let mut out = Vec::with_capacity(words.len());
                    out.extend_from_slice(&words[..at]);
                    let mut k = at + 3;
                    while k < at + n {
                        let w = words[k];
                        k += 1;
                        if (w & 0xff) == 0
                            || (w & 0xff00) == 0
                            || (w & 0xff0000) == 0
                            || (w & 0xff000000) == 0
                        {
                            break;
                        }
                    }
                    let iface = &words[k..at + n];
                    let new_len = 3 + 2 + iface.len();
                    out.push(((new_len as u32) << 16) | 15);
                    out.push(words[at + 1]);
                    out.push(words[at + 2]);
                    out.push(u32::from_le_bytes(*b"main"));
                    out.push(0);
                    out.extend_from_slice(iface);
                    out.extend_from_slice(&words[at + n..]);
                    *words = out;
                    return;
                }
                at += n;
            }
        };
        let mut vs_words =
            spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_present_probe.vs.spv")));
        let mut ps_words =
            spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_present_probe.ps.spv")));
        rename_entry(&mut vs_words);
        rename_entry(&mut ps_words);
        let mk_prep = |words: Vec<u32>, stage: u32| -> Arc<Prepared> {
            let word_count = words.len();
            Arc::new(Prepared {
                buffer_effects: OnceLock::new(),
                words,
                word_count,
                threads: [1, 1, 1],
                cache_path: None,
                push: Vec::new(),
                push_dwords,
                table_uses: Vec::new(),
                dynamic_tables: false,
                stage,
                push_base: 0,
                io_vars: Vec::new(),
                attributes: Vec::new(),
                colors: 1,
                writes_depth: depth.is_some(),
                samplers: Vec::new(),
                mesh,
                mesh_replay: None,
            })
        };
        let vs = mk_prep(vs_words, 0);
        let ps = mk_prep(ps_words, 1);
        let mut blend = [0u32; 82];
        for rt in 0..8 {
            let at = 2 + rt * 10;
            blend[at + 2..at + 8].copy_from_slice(&[2, 1, 1, 2, 1, 1]);
            blend[at + 8] = 4;
            blend[at + 9] = 15;
        }
        let mut full_key = [0x6Bu8; 32];
        full_key[0..4].copy_from_slice(&variant.to_le_bytes());
        let dsv_dxgi = if depth.is_some() { 20 } else { 0 };
        let depth_state = if depth.is_some() {
            [1, 1, 2, 0, 0xffff, 1, 1, 1, 8, 1, 1, 1, 8]
        } else {
            [0, 0, 8, 0, 0xffff, 1, 1, 1, 8, 1, 1, 1, 8]
        };
        let rec = super::precompile::RecordedGraphicsPso {
            full_key,
            mesh: mesh.is_some(),
            rect: false,
            samples: 1,
            vs_hash: [0x41u8; 32],
            ps_hash: Some([0x42u8; 32]),
            colors: vec![28],
            dsv: dsv_dxgi,
            inputs: Vec::new(),
            vs_in_sig: Vec::new(),
            vs_out_sig: Vec::new(),
            ps_in_sig: Vec::new(),
            blend,
            sample_mask: u32::MAX,
            raster: [3, cull_mode, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            depth: depth_state,
            depth_bounds: false,
        };
        let built = build_recipe_core(
            &device.gpu,
            layout,
            &rec,
            vs,
            Some(ps),
            eds_enabled(&device.gpu),
        )?;
        let name = format!(
            "vs={:016x} ps={:016x}",
            0x3000_0000_0000_0000u64 + u64::from(variant),
            0x4000_0000_0000_0000u64 + u64::from(variant)
        );
        let vk = Arc::new(VkGraphicsHandle {
            gpu: device.gpu.clone(),
            recipe: built.recipe,
            cache: None,
            shared: None,
            mesh_compute: OnceLock::new(),
            active: AtomicU64::new(0),
            stage: Mutex::new(GfxStage::Unbuilt),
            stage_cv: Condvar::new(),
            retired_local: Mutex::new(Vec::new()),
            counted: AtomicBool::new(false),
            queued: AtomicBool::new(false),
            demanded: AtomicBool::new(false),
            upgrade_queued: AtomicBool::new(false),
            early_z_code: std::sync::atomic::AtomicU8::new(u8::MAX),
            pipe_break: Default::default(),
            variants: None,
            short: None,
            name: name.clone(),
        });
        let program = Arc::new(NativeGraphics {
            gpu: device.gpu.clone(),
            mesh,
            mesh_replay: None,
            vk,
            dyn_state: built.dyn_state,
            stages,
            title_memory: false,
            dynamic,
            push_dwords,
            colors: vec![target.format],
            depth: depth.map_or(vk::Format::UNDEFINED, |d| d.format),
            slots,
            instance_slots: 0,
            depth_bounds: false,
            stencil: false,
            rect: false,
            skip: super::super::skip::SkipCache::new(&name),
            name,
            resolve_logged: std::sync::atomic::AtomicU32::new(2),
            fits: Fits { of: Some(Box::new(rec)), made: Mutex::default() },
        });
        let _ = program.build_initial(true, true);
        assert!(program.current_pipeline().is_some(), "bench graphics PSO build failed");
        Ok((program, set, layout))
    }

    #[cfg(test)]
    pub(in crate::direct) fn test_bench_draw(
        device: &Ref<Device>,
        program: Arc<NativeGraphics>,
        target: Arc<Attachment>,
        set: vk::DescriptorSet,
        layout: vk::PipelineLayout,
        push: Vec<u32>,
        reads: Vec<u64>,
    ) -> Self {
        let extent = target.extent;
        Self {
            program: Held::own(program),
            colors: smallvec::smallvec![Held::own(target)],
            depth: None,
            extent,
            indirect: None,
            viewport: vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: extent.width as f32,
                height: extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            },
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            depth_bounds: [0.0, 1.0],
            blend_factor: [1.0; 4],
            stencil_ref: 0,
            vertices: SmallVec::new(),
            index: None,
            push: push.into(),
            _root_buffers: super::super::bindless::RootBuffers::default(),
            reads: reads.into(),
            table_bindings: Vec::new(),
            table_spans: Vec::new(),
            dynamic_sync: Reach::default(),
            copy_writes: Reach::default(),
            arguments: Arguments::Linear {
                count: 3,
                instances: 1,
                start: 0,
                instance: 0,
            },
            mesh: None,
            replay: None,
            black_diag: None,
            tree_diag: None,
            set,
            layout,
            device: Held::own(device.clone()),
        }
    }

    pub(in crate::direct) fn check_pipeline(&self) -> Result<()> {
        if self.program.current_pipeline().is_some() {
            return Ok(());
        }
        let stage = self.program.vk.stage.lock().unwrap_or_else(|e| e.into_inner());
        match &*stage {
            GfxStage::Failed(error) => Err(anyhow::Error::msg(error.clone())),
            _ => anyhow::bail!("graphics submission reached an uncompiled pipeline"),
        }
    }

    /// Why `next` cannot join this draw's rendering scope, or `None` when it can.
    pub(in crate::direct) fn pass_split(&self, next: &Self) -> Option<&'static str> {
        let unified = crate::live::on(crate::live::Id::UnifiedPass);
        if !unified {
            let batched = |draw: &Self| match draw.mesh_launch() {
                Some(super::super::mesh::MeshLaunch::Batched { batch, .. }) => Some(Arc::as_ptr(batch)),
                _ => None,
            };
            let both_non_mesh = self.mesh_launch().is_none() && next.mesh_launch().is_none();
            let indirect_mesh_ok = |draw: &Self| {
                !matches!(draw.mesh_launch(), Some(super::super::mesh::MeshLaunch::Indirect { .. }))
                    || ((super::super::core2::waits::title_only()
                        || !self.may_write_shader_memory() && !next.may_write_shader_memory())
                        && self.mesh.is_some() == next.mesh.is_some()
                        && self.replay.is_some() == next.replay.is_some())
            };
            if !(both_non_mesh || (self.indirect.is_none() && next.indirect.is_none())) {
                return Some("mesh_indirect");
            }
            if self.is_mesh_draw() != next.is_mesh_draw() {
                return Some("mesh_kind");
            }
            if self.extent != next.extent {
                return Some("extent");
            }
            if batched(self) != batched(next) {
                return Some("batch");
            }
            // A single indirect mesh/replay launch reads its title argument
            // buffer before this pass starts. Allow batching consecutive
            // read-only indirect mesh or replay draws of the same kind since
            // neither writes shader memory; or any, where the title's barriers
            // are the only order there is.
            if !indirect_mesh_ok(self) || !indirect_mesh_ok(next) {
                return Some("indirect_mesh");
            }
        } else {
            if self.extent != next.extent {
                return Some("extent");
            }
            if !super::super::core2::waits::title_only()
                && (self.may_write_shader_memory() || next.may_write_shader_memory())
            {
                return Some("indirect_mesh");
            }
        }
        let merge = pass_stats::merge_on();
        let same = |a: &Arc<super::super::descriptors::Attachment>, b: &Arc<super::super::descriptors::Attachment>| {
            Arc::ptr_eq(a, b) || (merge && same_target(a, b))
        };
        let colors_ok = self.colors.len() == next.colors.len()
            && self.colors.iter().zip(&next.colors).all(|(a, b)| same(a, b));
        let depth_ok = match (&self.depth, &next.depth) {
            (Some(a), Some(b)) => same(a, b),
            (None, None) => true,
            _ => false,
        };
        if colors_ok && depth_ok {
            return None;
        }
        let value_equal = self.colors.len() == next.colors.len()
            && self.colors.iter().zip(&next.colors).all(|(a, b)| same_target(a, b))
            && match (&self.depth, &next.depth) {
                (Some(a), Some(b)) => same_target(a, b),
                (None, None) => true,
                _ => false,
            };
        Some(if value_equal { "target_alias" } else { "target" })
    }

    pub(in crate::direct) fn indirect_staging_bytes(&self) -> u64 {
        let non_mesh = self.indirect.as_ref().map_or(0, |batch| {
            u64::from(batch.max) * u64::from(super::super::indirect_guard::COMMAND_STRIDE)
        });
        let mesh_count = if crate::live::on(crate::live::Id::UnifiedPass)
            && self.mesh.is_some()
            && matches!(
                self.mesh_launch(),
                Some(
                    super::super::mesh::MeshLaunch::Indirect { .. }
                        | super::super::mesh::MeshLaunch::Batched { .. }
                )
            ) {
            16
        } else {
            0
        };
        non_mesh + mesh_count
    }

    pub(in crate::direct) fn may_write_shader_memory(&self) -> bool {
        if self.has_root_uav() || !self.copy_writes.is_empty() {
            return true;
        }
        let recipe = &self.program.vk.recipe;
        let may_write = |stage: &Prepared| stage.buffer_effects.get().is_none_or(|effect| effect.may_write_any());
        may_write(&recipe.vs) || recipe.ps.as_deref().is_some_and(may_write)
    }

    pub(in crate::direct) fn mesh_launch(&self) -> Option<&super::super::mesh::MeshLaunch> {
        self.mesh.as_ref().map(|draw| &draw.launch)
            .or_else(|| self.replay.as_ref().map(|draw| &draw.launch))
    }

    pub(in crate::direct) fn validate_bindings(
        &self,
        views: &super::super::descriptors::Tables,
        pass: &mut super::super::binding_validate::ValidationPass,
    ) -> bool {
        let mut valid = self._root_buffers.validate(&self.device, self.shader_name(), pass);
        for binding in &self.table_bindings {
            valid &= binding.check(&self.device, views, self.shader_name(), pass, false);
        }
        for span in &self.table_spans {
            span.check(&self.device, views, self.shader_name(), pass, &self.table_bindings);
        }
        if super::super::binding_validate::validate_bindings() {
            if let Some(mesh) = &self.mesh {
                valid &= mesh.validate(&self.device, views, self.shader_name(), pass);
            }
            for (slot, range, _) in &self.vertices {
                valid &= range.validate(&self.device, self.shader_name(), &format!("vertex[{slot}]"));
            }
            if let Some((range, _)) = &self.index {
                valid &= range.validate(&self.device, self.shader_name(), "index");
            }
        }
        if let Some(batch) = &self.indirect {
            use super::super::binding_validate as validation;
            valid &= validation::check_buffer(&self.device, &batch.arguments, batch.offset, batch.bytes(),
                false, "indirect_draw_args", self.shader_name(), "argument buffer");
            if let Some((counter, offset)) = &batch.count {
                valid &= validation::check_buffer(&self.device, counter, *offset, 4,
                    false, "indirect_draw_args", self.shader_name(), "count buffer");
            }
        }
        let launch = self.mesh_launch();
        if let Some(super::super::mesh::MeshLaunch::Indirect { arguments, offset }) = launch {
            valid &= super::super::binding_validate::check_buffer(&self.device, arguments, *offset, 12, false,
                "indirect_mesh_args", self.shader_name(), "argument buffer");
        }
        valid
    }

    pub(in crate::direct) fn track_copy_roots(&self, batch: &mut crate::copy_backing::Batch) {
        self._root_buffers.track_copy_roots(batch, self.has_root_uav(), None);
        if self.program.title_memory {
            crate::title_memory::track(batch, self.has_root_uav());
        }
    }

    pub(in crate::direct) fn visit_guest_reads(&self, mut visit: impl FnMut(Option<std::ops::Range<u64>>)) {
        self.visit_guest_read_sources(|range, _| visit(range));
    }

    pub(in crate::direct) fn visit_root_ranges(&self, visit: impl FnMut(std::ops::Range<u64>)) {
        self._root_buffers.visit_guest_ranges(visit);
    }

    pub(in crate::direct) fn mesh_descriptor_handles(&self) -> [Option<u64>; 3] {
        match &self.mesh {
            Some(mesh) => [Some(mesh.topology_handle), mesh.list.as_ref().map(|list| list.handle), mesh.record_handle()],
            None => [None; 3],
        }
    }

    /// `visit_guest_reads` plus whether the GPU reads those bytes in place
    /// from the direct title arena (true) rather than from a copy or an
    /// unknown source (false).
    pub(in crate::direct) fn visit_guest_read_sources(&self, mut visit: impl FnMut(Option<std::ops::Range<u64>>, bool)) {
        let arena = |buffer: &crate::memory::Buffer| buffer.copy_id == 0 && buffer.direct_guest.is_some();
        for (_, range, _) in &self.vertices {
            visit(Some(range.address..range.address.saturating_add(range.size)), arena(&*range.buffer));
        }
        if let Some((range, _)) = &self.index {
            visit(Some(range.address..range.address.saturating_add(range.size)), arena(&*range.buffer));
        }
        let visit_indirect = |batch: &super::super::indirect::Batch, visit: &mut dyn FnMut(Option<std::ops::Range<u64>>, bool)| {
            if let Some(addr) = batch.arguments.guest_address() {
                let start = addr.saturating_add(batch.offset);
                visit(Some(start..start.saturating_add(batch.bytes())), batch.arguments.arena_read(batch.offset, batch.bytes()));
            }
            if let Some((counter, offset)) = &batch.count
                && let Some(addr) = counter.guest_address()
            {
                let start = addr.saturating_add(*offset);
                visit(Some(start..start.saturating_add(4)), counter.arena_read(*offset, 4));
            }
        };
        if let Some(batch) = &self.indirect {
            visit_indirect(batch, &mut visit);
        }
        let visit_launch = |launch: &super::super::mesh::MeshLaunch, visit: &mut dyn FnMut(Option<std::ops::Range<u64>>, bool)| {
            match launch {
                super::super::mesh::MeshLaunch::Direct { .. } => {}
                super::super::mesh::MeshLaunch::Indirect { arguments, offset } => {
                    if let Some(addr) = arguments.guest_address() {
                        let start = addr.saturating_add(*offset);
                        visit(Some(start..start.saturating_add(12)), arguments.arena_read(*offset, 12));
                    }
                }
                super::super::mesh::MeshLaunch::Batched { batch, .. } => {
                    visit_indirect(batch, visit);
                }
            }
        };
        if let Some(mesh) = &self.mesh {
            if let Some(addr) = mesh.topology.guest_address() {
                visit(Some(addr..addr.saturating_add(mesh.topology.byte_len())), false);
            }
            if let Some(list) = &mesh.list
                && let Some(addr) = list.descriptor.guest_address()
            {
                visit(Some(addr..addr.saturating_add(list.descriptor.byte_len())), false);
            }
            if let Some(range) = mesh.record_range() {
                visit(Some(range), false);
            }
            visit_launch(&mesh.launch, &mut visit);
        }
        if let Some(replay) = &self.replay {
            visit_launch(&replay.launch, &mut visit);
        }
    }

    pub(in crate::direct) fn writable_roots_live(&self) -> bool {
        self._root_buffers.writable_roots_live()
    }

    pub(in crate::direct) fn has_root_uav(&self) -> bool {
        let recipe = &self.program.vk.recipe;
        let may_write = |stage: &Prepared| stage.buffer_effects.get().is_none_or(|effect| effect.raw);
        self._root_buffers.has_uav()
            && (may_write(&recipe.vs) || recipe.ps.as_deref().is_some_and(may_write))
    }

    pub(in crate::direct) fn effects(&self) -> super::super::core2::uses::Effects {
        let recipe = &self.program.vk.recipe;
        let stages = || std::iter::once(&*recipe.vs).chain(recipe.ps.as_deref());
        let any = |what: fn(super::super::bindless::BufferEffects) -> bool| {
            stages().any(|stage| stage.buffer_effects.get().is_none_or(|effect| what(*effect)))
        };
        super::super::core2::uses::Effects {
            buffers: any(|effect| effect.may_write()),
            images: any(|effect| effect.image),
            heap: self.program.stages.iter().any(|stage| {
                stage.push.iter().any(|word| word.root == victory_shader::native::RootType::ResourceHeap)
            }),
            raw: self.program.title_memory,
        }
    }

    /// Its roots, for `FRAME_USES`.
    pub(in crate::direct) fn visit_uses(&self, visit: impl FnMut(std::ops::Range<u64>, bool)) {
        self._root_buffers.visit_uses(self.has_root_uav(), visit);
    }

    /// Sound sync-tracking enumeration for roots and non-guest indirect/mesh inputs.
    pub(in crate::direct) fn visit_sync_uses(&self, mut visit: impl FnMut(Option<std::ops::Range<u64>>, bool)) {
        self._root_buffers.visit_sync_uses(self.effects().buffers, &mut visit);
        let check_indirect = |batch: &super::super::indirect::Batch, visit: &mut dyn FnMut(Option<std::ops::Range<u64>>, bool)| {
            if batch.arguments.guest_address().is_none() {
                visit(None, false);
            }
            if let Some((counter, _)) = &batch.count
                && counter.guest_address().is_none()
            {
                visit(None, false);
            }
        };
        if let Some(batch) = &self.indirect {
            check_indirect(batch, &mut visit);
        }
        let check_launch = |launch: &super::super::mesh::MeshLaunch, visit: &mut dyn FnMut(Option<std::ops::Range<u64>>, bool)| {
            match launch {
                super::super::mesh::MeshLaunch::Direct { .. } => {}
                super::super::mesh::MeshLaunch::Indirect { arguments, .. } => {
                    if arguments.guest_address().is_none() {
                        visit(None, false);
                    }
                }
                super::super::mesh::MeshLaunch::Batched { batch, .. } => check_indirect(batch, visit),
            }
        };
        if let Some(mesh) = &self.mesh {
            if mesh.topology.guest_address().is_none()
                || mesh.list.as_ref().is_some_and(|l| l.descriptor.guest_address().is_none())
            {
                visit(None, false);
            }
            check_launch(&mesh.launch, &mut visit);
        }
        if let Some(replay) = &self.replay {
            check_launch(&replay.launch, &mut visit);
        }
    }

    pub(in crate::direct) fn static_sync_handles(&self) -> &[u64] {
        &self.reads
    }

    #[cfg(test)]
    pub(in crate::direct) fn test_push(&self) -> &[u32] {
        &self.push
    }

    /// What it is made of but for what its descriptors name, for
    /// `CORE2_REUSE_COUNT`.
    pub(in crate::direct) fn makeup(&self) -> super::super::core2::reuse::Makeup {
        use super::super::{core2::reuse::{Makeup, Of}, mesh::MeshLaunch};
        use vk::Handle;
        let mut makeup = Makeup::default();
        makeup.add(Of::Program, Arc::as_ptr(&self.program).addr());
        match self.arguments {
            Arguments::Linear { count, instances, start, instance } => {
                makeup.add(Of::Program, (count, instances, start, instance));
            }
            Arguments::Indexed { count, instances, start, vertex, instance } => {
                makeup.add(Of::Program, (count, instances, start, vertex, instance));
            }
        }
        match self.mesh_launch() {
            Some(MeshLaunch::Direct { groups }) => makeup.add(Of::Program, groups),
            Some(MeshLaunch::Indirect { arguments, offset }) => makeup.memory(arguments, *offset),
            Some(MeshLaunch::Batched { batch, index }) => {
                batch.note(&mut makeup);
                makeup.add(Of::Geometry, index);
            }
            None => {}
        }
        if let Some(batch) = &self.indirect {
            batch.note(&mut makeup);
        }
        for target in self.targets() {
            let range = target.range;
            makeup.add(Of::State, (target.image().image.as_raw(), target.format.as_raw(), target.read_only));
            makeup.add(Of::State, (range.base_mip_level, range.base_array_layer, range.layer_count));
        }
        let (view, scissor) = (self.viewport, self.scissor);
        makeup.add(Of::State, (self.colors.len(), self.extent.width, self.extent.height, self.topology.as_raw(), self.stencil_ref));
        makeup.add(Of::State, (scissor.offset.x, scissor.offset.y, scissor.extent.width, scissor.extent.height));
        makeup.add(Of::State, [view.x, view.y, view.width, view.height, view.min_depth, view.max_depth].map(f32::to_bits));
        makeup.add(Of::State, (self.depth_bounds.map(f32::to_bits), self.blend_factor.map(f32::to_bits)));
        for (slot, range, stride) in &self.vertices {
            makeup.add(Of::Geometry, (slot, range.address, range.size, stride));
        }
        if let Some((range, kind)) = &self.index {
            makeup.add(Of::Geometry, (range.address, range.size, kind.as_raw()));
        }
        for (at, stage) in self.program.stages.iter().enumerate() {
            let push = match &self.replay {
                Some(replay) if at == 0 => replay.push(),
                _ => &self.push,
            };
            makeup.push(&stage.push, stage.base, push);
        }
        makeup.tables(&self.reads, &self.dynamic_sync);
        makeup
    }

    pub(in crate::direct) fn dynamic_sync_handles(&self) -> &Reach {
        &self.dynamic_sync
    }

    pub(in crate::direct) fn copy_write_handles(&self) -> &Reach {
        let recipe = &self.program.vk.recipe;
        let may_write = |stage: &Prepared| stage.buffer_effects.get().is_none_or(|effect| effect.may_write());
        if may_write(&recipe.vs) || recipe.ps.as_deref().is_some_and(may_write) {
            &self.copy_writes
        } else {
            &super::super::reach::NOTHING
        }
    }

    pub(in crate::direct) fn targets(&self) -> impl Iterator<Item = &Attachment> {
        self.color_targets().chain(self.depth.iter().map(|view| &***view))
    }

    pub(in crate::direct) fn color_targets(&self) -> impl Iterator<Item = &Attachment> {
        self.colors.iter().map(|view| &***view)
    }

    /// During an F8 profile capture, dump pipeline state and capture the first
    /// 16 GPU bytes of small/constant buffer bindings for key HDR writers.
    pub(in crate::direct) unsafe fn probe_hdr_writer(
        &self,
        gpu: &Arc<Gpu>,
        cmd: vk::CommandBuffer,
        views: &super::super::descriptors::Tables,
        profile: &mut super::super::checkpoints::WorldProfile,
    ) {
        let name = self.program.name.as_str();
        let interesting = name.contains("1cd9bc634417a981")
            || name.contains("d2ea1a5e87561205")
            || name.contains("dc8af7c2fbf4bfa7")
            || name.contains("42ac930cbc57650f")
            || name.contains("456f02b52910aabc");
        if !interesting {
            return;
        }
        let r = &self.program.vk.recipe;
        let fmt_blend = |b: &vk::PipelineColorBlendAttachmentState| {
            format!(
                "en={} src={:?} dst={:?} op={:?} a_src={:?} a_dst={:?} mask={:?}",
                b.blend_enable,
                b.src_color_blend_factor,
                b.dst_color_blend_factor,
                b.color_blend_op,
                b.src_alpha_blend_factor,
                b.dst_alpha_blend_factor,
                b.color_write_mask,
            )
        };
        let b0 = r.blend.first().map(fmt_blend);
        let b1 = r.blend.get(1).map(fmt_blend);
        let depth = format!(
            "test={} wr={} op={:?} db=({},{:?}) stencil={} front=({:?},cmp={:?},rm={:#x},wm={:#x}) ref={:#x}",
            r.depth.depth_test_enable,
            r.depth.depth_write_enable,
            r.depth.depth_compare_op,
            r.depth.depth_bounds_test_enable,
            self.depth_bounds,
            r.depth.stencil_test_enable,
            r.depth.front.pass_op,
            r.depth.front.compare_op,
            r.depth.front.compare_mask,
            r.depth.front.write_mask,
            self.stencil_ref,
        );
        let cols: Vec<_> = self
            .colors
            .iter()
            .map(|c| format!("{:?}({}x{})", c.format, c.extent.width, c.extent.height))
            .collect();
        let push_head: Vec<u32> = self.push.iter().take(16).copied().collect();
        let ind_desc = self.indirect.as_ref().map(|b| {
            format!("kind={:?} stride={} max={} off={:#x} has_cnt={}", b.kind, b.stride, b.max, b.offset, b.count.is_some())
        });
        profile.note_hdr_state(format!(
            "shader=[{name}] topo={:?} rect={} cull={:?} ff={:?} vp=({},{},{}x{},z={}..{}) sc=({},{},{}x{}) blend0={b0:?} blend1={b1:?} depth=[{depth}] bf={:?} colors={cols:?} dsv={:?} indirect={ind_desc:?} push={push_head:?}",
            self.topology,
            self.program.rect,
            r.raster.cull_mode,
            r.raster.front_face,
            self.viewport.x,
            self.viewport.y,
            self.viewport.width,
            self.viewport.height,
            self.viewport.min_depth,
            self.viewport.max_depth,
            self.scissor.offset.x,
            self.scissor.offset.y,
            self.scissor.extent.width,
            self.scissor.extent.height,
            self.blend_factor,
            self.depth.as_ref().map(|d| (d.format, d.extent.width, d.extent.height)),
        ));
        if let Some(batch) = &self.indirect
            && let Ok(inputs) = batch.resolve()
        {
            unsafe {
                profile.capture_buffer_words(
                    gpu,
                    cmd,
                    format!("gfx[{name}] indirect_args"),
                    batch.offset,
                    &inputs.arguments.backing,
                    inputs.arguments.offset,
                    inputs.arguments.size,
                    batch.stride,
                    false,
                    None,
                );
                if let Some(cnt) = &inputs.count {
                    profile.capture_buffer_words(
                        gpu,
                        cmd,
                        format!("gfx[{name}] indirect_count"),
                        0,
                        &cnt.backing,
                        cnt.offset,
                        cnt.size,
                        4,
                        false,
                        None,
                    );
                }
            }
        }
        let mut captured = 0usize;
        let mut img_list = Vec::new();
        for (idx, &at) in self.reads.iter().enumerate() {
            match views.shader_slot(at) {
                Some(super::super::descriptors::Slot::Buffer(buf)) if captured < 14 => {
                    if let Ok((src, off, size, stride, _fmt, writable)) = buf.record_source()
                        && size <= 65536
                    {
                        unsafe {
                            profile.capture_buffer_words(
                                gpu,
                                cmd,
                                format!("gfx[{name}] read#{idx}"),
                                at,
                                &src,
                                off,
                                size,
                                stride,
                                writable,
                                buf.guest_address(),
                            );
                        }
                        captured += 1;
                    }
                }
                Some(super::super::descriptors::Slot::Image(view)) if name.contains("1cd9bc634417a981") => {
                    if let Some(img) = view.resident_image() {
                        img_list.push(format!("#{idx}:{:?}({}x{},wr={})", img.format, img.extent.width, img.extent.height, view.writable));
                    }
                }
                _ => {}
            }
        }
        if !img_list.is_empty() {
            profile.note_hdr_state(format!("shader=[{name}] images=[{}]", img_list.join(", ")));
        }
    }

    /// One render pass for draws that share their targets: images and
    /// uploads first, then the draws.
    ///
    /// SAFETY: `cmd` is open outside a render pass.
    pub(in crate::direct) unsafe fn record_pass(
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        initialized: &mut BTreeSet<vk::Image>,
        frame: u64,
        draws: &[&NativeDraw],
        draw_indices: &[usize],
        snapshot: &mut Option<super::super::indirect::MeshSnapshot>,
        submission: super::super::indirect::Submission,
        batch_images: Option<&super::super::descriptors::BatchImages>,
        batch_shared: Option<&super::super::bindless::Shared>,
    ) -> Result<(Images, Vec<super::super::mesh::Keep>)> {
        unsafe {
            Self::record_pass_profiled(
                cmd,
                recording,
                initialized,
                frame,
                draws,
                draw_indices,
                snapshot,
                submission,
                batch_images,
                batch_shared,
                None,
            )
        }
    }

    /// SAFETY: `cmd` is open outside a render pass.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(in crate::direct) unsafe fn record_pass_profiled(
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        initialized: &mut BTreeSet<vk::Image>,
        frame: u64,
        draws: &[&NativeDraw],
        draw_indices: &[usize],
        snapshot: &mut Option<super::super::indirect::MeshSnapshot>,
        submission: super::super::indirect::Submission,
        batch_images: Option<&super::super::descriptors::BatchImages>,
        batch_shared: Option<&super::super::bindless::Shared>,
        world_profile: Option<&mut super::super::world_profile::BatchRecorder>,
    ) -> Result<(Images, Vec<super::super::mesh::Keep>)> {
        // Monomorphise the capture hooks away in the normal pass. No checks
        // in the chunk loop, resource lookups or additional GPU commands.
        let record = if crate::live::on(crate::live::Id::TinyCapture) {
            Self::record_pass_inner::<true>
        } else {
            Self::record_pass_inner::<false>
        };
        unsafe {
            record(cmd, recording, initialized, frame, draws, draw_indices, snapshot,
                submission, batch_images, batch_shared, world_profile)
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn record_pass_inner<const CAPTURE: bool>(
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        initialized: &mut BTreeSet<vk::Image>,
        frame: u64,
        draws: &[&NativeDraw],
        draw_indices: &[usize],
        snapshot: &mut Option<super::super::indirect::MeshSnapshot>,
        submission: super::super::indirect::Submission,
        batch_images: Option<&super::super::descriptors::BatchImages>,
        batch_shared: Option<&super::super::bindless::Shared>,
        mut world_profile: Option<&mut super::super::world_profile::BatchRecorder>,
    ) -> Result<(Images, Vec<super::super::mesh::Keep>)> {
        use super::super::{core2::waits, indirect::{ArgumentSource, MeshSnapshot}, mesh::MeshLaunch};
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        use crate::copy_backing::timing::{Phase as Timed, measure};
        let _timed = measure(Timed::RecordPass);
        let fast = fast_draw_record();
        let unified = crate::live::on(crate::live::Id::UnifiedPass);
        let first = draws.first().context("empty render pass")?;
        let device = &first.device;
        let d = &device.gpu.device;
        let has_indirect = draws.iter().any(|draw| draw.indirect.is_some());
        let has_replay = draws.iter().any(|draw| draw.replay.is_some());
        let has_mesh = has_replay || draws.iter().any(|draw| draw.mesh.is_some());
        // Import indirect inputs before image preparation emits commands
        // referencing transient upload buffers.
        let indirect_inputs: Vec<Option<super::super::indirect::Inputs>> = if !fast || has_indirect {
            draws
                .iter()
                .map(|draw| draw.indirect.as_ref().map(|batch| batch.resolve()).transpose())
                .collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        let (mut unified_batches, unified_draw_group) = if unified && has_mesh {
            let entries: Vec<(usize, usize, usize, u32, bool)> = draws
                .iter()
                .enumerate()
                .filter_map(|(pos, draw)| {
                    let Some(MeshLaunch::Batched { batch, index }) = draw.mesh_launch() else {
                        return None;
                    };
                    let orig = draw_indices.get(pos).copied().unwrap_or(pos);
                    Some((orig, pos, Arc::as_ptr(batch) as usize, *index, draw.replay.is_some()))
                })
                .collect();
            let (plans, per_draw) = plan_batched_mesh_groups(draws.len(), &entries);
            let mut groups = Vec::with_capacity(plans.len());
            for p in plans {
                let Some(MeshLaunch::Batched { batch, .. }) = draws[p.first_pos].mesh_launch() else {
                    unreachable!();
                };
                let (snap, inputs) = if snapshot
                    .as_ref()
                    .is_some_and(|cached| cached.continues(batch, p.min_index))
                {
                    let mut snap = snapshot.clone().unwrap();
                    snap.last_index = snap.last_index.max(Some(p.max_index));
                    (Some(snap), None)
                } else {
                    (None, Some(batch.resolve()?))
                };
                groups.push(UnifiedBatchState {
                    batch: batch.clone(),
                    max_index: p.max_index,
                    has_replay: p.has_replay,
                    first_pos: p.first_pos,
                    last_order: p.last_order,
                    inputs,
                    snapshot: snap,
                });
            }
            (groups, per_draw)
        } else {
            (Vec::new(), Vec::new())
        };
        let mesh_inputs = if unified && has_mesh {
            None
        } else {
            match first.mesh_launch() {
                Some(MeshLaunch::Batched { batch, index })
                    if !snapshot.as_ref().is_some_and(|cached| cached.continues(batch, *index)) =>
                {
                    Some(batch.resolve()?)
                }
                _ => None,
            }
        };
        let indirect_mesh_args = if !fast || has_mesh {
            super::super::mesh::own_arguments(device, draws.iter().map(|draw| draw.mesh_launch()))?
        } else {
            Vec::new()
        };
        let mut att_buf = [(vk::Image::null(), vk::ImageSubresourceRange::default()); 9];
        let mut att_len = 0usize;
        let mut att_overflow: Vec<(vk::Image, vk::ImageSubresourceRange)> = Vec::new();
        if fast && first.colors.len() + usize::from(first.depth.is_some()) <= att_buf.len() {
            for t in first.targets() {
                att_buf[att_len] = (t.image().image, t.range);
                att_len += 1;
            }
        } else {
            att_overflow = first.targets().map(|t| (t.image().image, t.range)).collect();
        }
        let attachments: &[(vk::Image, vk::ImageSubresourceRange)] = if !att_overflow.is_empty() {
            &att_overflow
        } else {
            &att_buf[..att_len]
        };
        let mut images = Images::default();
        images.world_pass = device
            .compute_compiler
            .world(&device.gpu)
            .filter(|w| !fast || w.is_accepting())
            .map(|world| Box::new(super::precompile::world::Pass::new(world, frame)));
        let mut barriers = if fast {
            PASS_SCRATCH.with(|s| {
                let mut b = std::mem::take(&mut s.borrow_mut().barriers);
                b.clear();
                b
            })
        } else {
            Vec::new()
        };
        let safe_records = super::super::bindless::safe_records_on();
        let single_draw = fast && draws.len() == 1;
        let mut pass_reads_owned: Vec<u64> = Vec::new();
        if single_draw {
            for (_, range, _) in &first.vertices {
                recording.graphics_read(range.span()?, Stage::VERTEX_ATTRIBUTE_INPUT, Access::VERTEX_ATTRIBUTE_READ);
            }
            if let Some((range, _)) = &first.index {
                recording.graphics_read(range.span()?, Stage::INDEX_INPUT, Access::INDEX_READ);
            }
        } else {
            if fast {
                PASS_SCRATCH.with(|s| {
                    let mut st = s.borrow_mut();
                    pass_reads_owned = std::mem::take(&mut st.reads);
                });
                pass_reads_owned.clear();
            }
            for draw in draws {
                pass_reads_owned.extend_from_slice(&draw.reads);
                for (_, range, _) in &draw.vertices {
                    recording.graphics_read(range.span()?, Stage::VERTEX_ATTRIBUTE_INPUT, Access::VERTEX_ATTRIBUTE_READ);
                }
                if let Some((range, _)) = &draw.index {
                    recording.graphics_read(range.span()?, Stage::INDEX_INPUT, Access::INDEX_READ);
                }
            }
            pass_reads_owned.sort_unstable();
            pass_reads_owned.dedup();
        }
        let pass_reads: &[u64] = if single_draw { &first.reads } else { &pass_reads_owned };
        let pass_dynamic: Vec<&Reach> =
            draws.iter().filter(|_| !safe_records).map(|draw| &draw.dynamic_sync).collect();
        let mut shader_stages = Stage::VERTEX_SHADER | Stage::FRAGMENT_SHADER;
        if has_replay {
            shader_stages |= Stage::COMPUTE_SHADER;
        }
        let timed_images = measure(Timed::RecordImages);
        #[cfg(test)]
        let _t_img = crate::direct::core2::record::bench_split::enter(
            crate::direct::core2::record::bench_split::Part::PassPrepImages,
        );
        let prep_res = unsafe {
            images.prepare(
                device,
                pass_reads,
                &pass_dynamic,
                frame,
                cmd,
                recording,
                initialized,
                shader_stages,
                attachments,
                &mut barriers,
                batch_images,
                batch_shared,
            )
        };
        #[cfg(test)]
        drop(_t_img);
        drop(timed_images);
        if prep_res.is_ok() && super::super::table_image_trace::desc_race_enabled() {
            let shader = draws
                .iter()
                .find(|d| super::super::table_image_trace::matches_hash(&d.program.name, "e7bdd8b081286a92"))
                .map_or(first.program.name.as_str(), |d| d.program.name.as_str());
            images.note_desc_race_use(device, shader, pass_reads, &[], batch_shared);
        }
        if fast && !single_draw {
            PASS_SCRATCH.with(|s| {
                let mut st = s.borrow_mut();
                pass_reads_owned.clear();
                st.reads = pass_reads_owned;
            });
        }
        prep_res?;
        if super::super::table_image_trace::enabled() {
            for draw in draws {
                if super::super::table_image_trace::is_consumer(&draw.program.name) {
                    let _ = images.trace_target_slots(
                        device,
                        &draw.program.name,
                        frame,
                        &draw.push,
                        &draw.reads,
                        &draw.copy_writes,
                    );
                }
            }
        }
        if crate::image::Image::define_new_targets() {
            for target in first.targets() {
                let image = target.image();
                if !image.is_in_general() && !initialized.contains(&image.image)
                    && unsafe { image.initialize_zero(cmd) }
                {
                    initialized.insert(image.image);
                    waits::note_transfer(image.image);
                }
            }
        }
        let seen = |i: &crate::image::Image| initialized.contains(&i.image) || i.is_in_general();
        let mut color_seen_arr = [false; 8];
        let color_seen_vec: Vec<bool>;
        let color_seen: &[bool] = if fast && first.colors.len() <= color_seen_arr.len() {
            for (i, c) in first.colors.iter().enumerate() {
                color_seen_arr[i] = seen(c.image());
            }
            &color_seen_arr[..first.colors.len()]
        } else {
            color_seen_vec = first.colors.iter().map(|c| seen(c.image())).collect();
            &color_seen_vec
        };
        for (c, &s) in first.colors.iter().zip(color_seen) {
            if s && !waits::target_waits(c.image().image) {
                continue;
            }
            barriers.push(c.image().barrier(
                Stage::COLOR_ATTACHMENT_OUTPUT,
                Access::COLOR_ATTACHMENT_READ | Access::COLOR_ATTACHMENT_WRITE,
                s,
            ));
        }
        let depth_seen = first.depth.as_ref().is_some_and(|v| seen(v.image()));
        if let Some(v) = &first.depth
            && (!depth_seen || waits::target_waits(v.image().image))
        {
            barriers.push(v.image().barrier(
                Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS,
                Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE,
                depth_seen,
            ));
        }
        let attachment = |view: &Attachment, load: bool| {
            vk::RenderingAttachmentInfo::default()
                .image_view(view.handle)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(if load { vk::AttachmentLoadOp::LOAD } else { vk::AttachmentLoadOp::DONT_CARE })
                .store_op(vk::AttachmentStoreOp::STORE)
        };
        let extent = first.extent;
        let layers = first.colors.iter().chain(first.depth.iter())
            .map(|view| view.range.layer_count).min().unwrap_or(1);

        let mut mesh_keeps = Vec::new();
        if !has_mesh {
            let mut gpu_indirects: Vec<Option<(vk::Buffer, u64, u32)>> = if !fast || has_indirect {
                Vec::with_capacity(draws.len())
            } else {
                Vec::new()
            };
            if !fast || has_indirect {
                // The diagnosis reads each result behind its own check.
                let together = crate::live::on(crate::live::Id::DrawChecksOnce) && !super::super::octa_diag::active();
                let mut left = draws.iter().filter(|draw| draw.indirect.is_some()).count();
                let mut first_check = true;
                for (draw, resolved) in draws.iter().zip(indirect_inputs) {
                    if let Some(batch) = &draw.indirect {
                        let inputs = resolved.expect("preflight resolved draw arguments");
                        inputs.reads(recording, true)?;
                        let mut limits = [u32::MAX, u32::MAX];
                        if let Some((range, index_type)) = &draw.index {
                            limits[0] = (range.size / if *index_type == vk::IndexType::UINT16 { 2 } else { 4 }) as u32;
                        }
                        for (slot, range, stride) in &draw.vertices {
                            if *stride == 0 {
                                continue;
                            }
                            // Binding descriptions contain the title's byte range. The largest
                            // valid element must start within it; robust buffer access handles
                            // indexed fetches and the final attribute at the edge.
                            let size = range.size.div_ceil(*stride).min(u64::from(u32::MAX)) as u32;
                            let instance = draw.program.instance_slots & (1u32 << slot) != 0;
                            if instance || draw.index.is_none() {
                                let limit = &mut limits[usize::from(instance)];
                                *limit = (*limit).min(size);
                            }
                        }
                        let (staging, offset) = unsafe { super::super::indirect_guard::record_commands(
                            device, d, cmd, batch, &inputs, limits, &draw.program.name,
                            [!together || first_check, !together || left == 1],
                        )? };
                        first_check = false;
                        left -= 1;
                        if super::super::octa_diag::match_vs(&draw.program.name).is_some() {
                            let idx_info = match &draw.index {
                                Some((r, t)) => format!("{t:?}@{}", r.size),
                                None => "none".to_owned(),
                            };
                            unsafe {
                                super::super::octa_diag::record_draw_indirect(
                                    &device.gpu,
                                    d,
                                    cmd,
                                    frame,
                                    &draw.program.name,
                                    batch,
                                    &inputs,
                                    &staging,
                                    offset,
                                    limits,
                                    idx_info,
                                    draw.vertices.len(),
                                );
                            }
                        }
                        recording.invalidate_compute_state();
                        let handle = staging.handle;
                        mesh_keeps.push(super::super::mesh::Keep::indirect(inputs, staging));
                        gpu_indirects.push(Some((handle, offset, batch.max)));
                    } else {
                        gpu_indirects.push(None);
                    }
                }
            }
            let mut colors_arr = [vk::RenderingAttachmentInfo::default(); 8];
            let colors_vec: Vec<vk::RenderingAttachmentInfo<'_>>;
            let colors_slice: &[vk::RenderingAttachmentInfo<'_>] = if fast && first.colors.len() <= colors_arr.len() {
                for (i, (c, &s)) in first.colors.iter().zip(color_seen).enumerate() {
                    colors_arr[i] = attachment(c, s);
                }
                &colors_arr[..first.colors.len()]
            } else {
                colors_vec = first.colors.iter().zip(color_seen).map(|(c, &s)| attachment(c, s)).collect();
                &colors_vec
            };
            let depth_info = first.depth.as_ref().map(|v| attachment(v, depth_seen));
            let mut info = vk::RenderingInfo::default()
                .layer_count(layers)
                .color_attachments(colors_slice)
                .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent });
            if let (Some(a), Some(v)) = (&depth_info, &first.depth) {
                info = info.depth_attachment(a);
                if v.image().aspect.contains(vk::ImageAspectFlags::STENCIL) {
                    info = info.stencil_attachment(a);
                }
            }
            unsafe {
                recording.flush_graphics_reads();
                if !barriers.is_empty() {
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
                }
                if fast {
                    barriers.clear();
                    PASS_SCRATCH.with(|s| s.borrow_mut().barriers = barriers);
                }
                let _timed_emit = measure(Timed::RecordDrawEmit);
                #[cfg(test)]
                let _t_emit = crate::direct::core2::record::bench_split::enter(
                    crate::direct::core2::record::bench_split::Part::VkEmit,
                );
                if let Some(wp) = world_profile.as_deref_mut() {
                    wp.enter_scope(d, cmd);
                }
                d.cmd_begin_rendering(cmd, &info);
                if let Some(wp) = world_profile.as_deref_mut() {
                    wp.in_scope(d, cmd, || scope_text(first, layers));
                }
                crate::buffer_views::bind(d, cmd, vk::PipelineBindPoint::GRAPHICS, first.layout, first.set);
                let mut bound = vk::Pipeline::null();
                let mut last_dyn: Option<*const NativeGraphics> = None;
                let mut cache = EmitCache::new();
                let black_on = black_diag_on();
                let mut black_prev_ps = "none";
                let mut black_prev_pipe = 0u64;
                let mut black_gbuf_tag: Option<(String, String)> = None;
                let uniform_shader = world_profile.is_none()
                    || draws.len() <= 1
                    || draws.iter().all(|dr| Arc::ptr_eq(&dr.program, &first.program));
                if uniform_shader {
                    if gpu_indirects.is_empty() {
                        for (idx, draw) in draws.iter().enumerate() {
                            if black_on {
                                if let Some(tag) = log_black_diag_draw(
                                    device, frame, draw, idx, draws.len(), 0, black_prev_ps, black_prev_pipe,
                                ) {
                                    black_gbuf_tag = Some(tag);
                                }
                                black_prev_ps = ps_key_of(&draw.program.name);
                                black_prev_pipe = draw.program.current_pipeline().map_or(0, vk::Handle::as_raw);
                            }
                            draw.emit(d, cmd, frame, &mut bound, &mut last_dyn, &mut cache, None, vk::Buffer::null(), vk::Buffer::null(), None, None, images.world_pass.as_deref_mut());
                        }
                    } else {
                        for (idx, (draw, &gpu_indirect)) in draws.iter().zip(&gpu_indirects).enumerate() {
                            if black_on {
                                if let Some(tag) = log_black_diag_draw(
                                    device, frame, draw, idx, draws.len(), 0, black_prev_ps, black_prev_pipe,
                                ) {
                                    black_gbuf_tag = Some(tag);
                                }
                                black_prev_ps = ps_key_of(&draw.program.name);
                                black_prev_pipe = draw.program.current_pipeline().map_or(0, vk::Handle::as_raw);
                            }
                            draw.emit(d, cmd, frame, &mut bound, &mut last_dyn, &mut cache, None, vk::Buffer::null(), vk::Buffer::null(), None, gpu_indirect, images.world_pass.as_deref_mut());
                        }
                    }
                    cache.close_pass(d, cmd, frame);
                    if let Some(wp) = world_profile.as_deref_mut() {
                        wp.leave_scope(d, cmd);
                    }
                    d.cmd_end_rendering(cmd);
                    if let Some(tag) = black_gbuf_tag.take() {
                        record_black_diag_gbuf(device, d, cmd, first, extent, frame, tag);
                    }
                    if let Some(wp) = world_profile.as_deref_mut() {
                        wp.describe(|| first.program.state_text());
                        wp.mark_shader(
                            d,
                            cmd,
                            super::super::world_profile::OpKind::Draw,
                            Arc::as_ptr(&first.program).addr(),
                            &first.program.name,
                            draws.len() as u32,
                        );
                    }
                } else {
                    let wp = world_profile.as_deref_mut().unwrap();
                    let mut run_start = 0usize;
                    while run_start < draws.len() {
                        let prog = &draws[run_start].program;
                        let mut run_end = run_start + 1;
                        while run_end < draws.len() && Arc::ptr_eq(&draws[run_end].program, prog) {
                            run_end += 1;
                        }
                        if gpu_indirects.is_empty() {
                            for (off, draw) in draws[run_start..run_end].iter().enumerate() {
                                if black_on {
                                    if let Some(tag) = log_black_diag_draw(
                                        device, frame, draw, run_start + off, draws.len(), 0, black_prev_ps, black_prev_pipe,
                                    ) {
                                        black_gbuf_tag = Some(tag);
                                    }
                                    black_prev_ps = ps_key_of(&draw.program.name);
                                    black_prev_pipe = draw.program.current_pipeline().map_or(0, vk::Handle::as_raw);
                                }
                                draw.emit(d, cmd, frame, &mut bound, &mut last_dyn, &mut cache, None, vk::Buffer::null(), vk::Buffer::null(), None, None, images.world_pass.as_deref_mut());
                            }
                        } else {
                            for (off, (draw, &gpu_indirect)) in draws[run_start..run_end].iter().zip(&gpu_indirects[run_start..run_end]).enumerate() {
                                if black_on {
                                    if let Some(tag) = log_black_diag_draw(
                                        device, frame, draw, run_start + off, draws.len(), 0, black_prev_ps, black_prev_pipe,
                                    ) {
                                        black_gbuf_tag = Some(tag);
                                    }
                                    black_prev_ps = ps_key_of(&draw.program.name);
                                    black_prev_pipe = draw.program.current_pipeline().map_or(0, vk::Handle::as_raw);
                                }
                                draw.emit(d, cmd, frame, &mut bound, &mut last_dyn, &mut cache, None, vk::Buffer::null(), vk::Buffer::null(), None, gpu_indirect, images.world_pass.as_deref_mut());
                            }
                        }
                        if run_end < draws.len() {
                            wp.describe(|| prog.state_text());
                            wp.mark_shader(
                                d,
                                cmd,
                                super::super::world_profile::OpKind::Draw,
                                Arc::as_ptr(prog).addr(),
                                &prog.name,
                                (run_end - run_start) as u32,
                            );
                        } else {
                            cache.close_pass(d, cmd, frame);
                            wp.leave_scope(d, cmd);
                            d.cmd_end_rendering(cmd);
                            if let Some(tag) = black_gbuf_tag.take() {
                                record_black_diag_gbuf(device, d, cmd, first, extent, frame, tag);
                            }
                            wp.describe(|| prog.state_text());
                            wp.mark_shader(
                                d,
                                cmd,
                                super::super::world_profile::OpKind::Draw,
                                Arc::as_ptr(prog).addr(),
                                &prog.name,
                                (run_end - run_start) as u32,
                            );
                        }
                        run_start = run_end;
                    }
                }
            }
        } else {
            recording.invalidate_compute_state();
            let mut gpu_indirects: Vec<Option<(vk::Buffer, u64, u32)>> = Vec::new();
            let mut staged = vec![None; draws.len()];
            let mut batched_origins: Vec<Option<(ArgumentSource, super::super::indirect::Submission)>> =
                vec![None; draws.len()];
            if unified {
                let uncached_batches = unified_batches.iter().filter(|g| g.inputs.is_some()).count();
                let non_mesh_indirects = if has_indirect {
                    draws.iter().filter(|draw| draw.indirect.is_some()).count()
                } else {
                    0
                };
                let total_cmd_guards = uncached_batches + non_mesh_indirects;
                let together = !super::super::octa_diag::active();
                let mut guard_done = 0usize;
                for g in &mut unified_batches {
                    let Some(inputs) = g.inputs.take() else { continue };
                    let fences = [
                        !together || guard_done == 0,
                        !together || guard_done + 1 == total_cmd_guards,
                    ];
                    guard_done += 1;
                    let shader_name = &draws[g.first_pos].program.name;
                    inputs.reads(recording, true)?;
                    let staged_pair = unsafe {
                        super::super::indirect_guard::record_commands(
                            device,
                            d,
                            cmd,
                            &g.batch,
                            &inputs,
                            [if g.has_replay { super::super::mesh::replay::MAX_INDIRECT_GROUPS } else { 0 }, 0],
                            shader_name,
                            fences,
                        )?
                    };
                    unsafe {
                        super::super::indirect_guard::trace_staged_args(
                            device,
                            d,
                            cmd,
                            shader_name.trim_start_matches("vs="),
                            &staged_pair,
                            g.batch.max,
                            frame,
                        );
                    }
                    let source = ArgumentSource::new(
                        &inputs.arguments.backing,
                        inputs.arguments.offset,
                        g.batch.arguments.guest_address().map(|base| base + g.batch.offset),
                    );
                    mesh_keeps.push(super::super::mesh::Keep::indirect(inputs, staged_pair.0.clone()));
                    g.snapshot = Some(MeshSnapshot {
                        batch: g.batch.clone(),
                        staged: staged_pair,
                        source,
                        submission,
                        last_index: Some(g.max_index),
                    });
                }
                if has_indirect {
                    gpu_indirects.reserve(draws.len());
                    for (draw, resolved) in draws.iter().zip(indirect_inputs) {
                        if let Some(batch) = &draw.indirect {
                            let inputs = resolved.expect("preflight resolved draw arguments");
                            inputs.reads(recording, true)?;
                            let mut limits = [u32::MAX, u32::MAX];
                            if let Some((range, index_type)) = &draw.index {
                                limits[0] = (range.size
                                    / if *index_type == vk::IndexType::UINT16 { 2 } else { 4 })
                                    as u32;
                            }
                            for (slot, range, stride) in &draw.vertices {
                                if *stride == 0 {
                                    continue;
                                }
                                let size = range.size.div_ceil(*stride).min(u64::from(u32::MAX)) as u32;
                                let instance = draw.program.instance_slots & (1u32 << slot) != 0;
                                if instance || draw.index.is_none() {
                                    let limit = &mut limits[usize::from(instance)];
                                    *limit = (*limit).min(size);
                                }
                            }
                            let fences = [
                                !together || guard_done == 0,
                                !together || guard_done + 1 == total_cmd_guards,
                            ];
                            guard_done += 1;
                            let (staging, offset) = unsafe {
                                super::super::indirect_guard::record_commands(
                                    device,
                                    d,
                                    cmd,
                                    batch,
                                    &inputs,
                                    limits,
                                    &draw.program.name,
                                    fences,
                                )?
                            };
                            if super::super::octa_diag::match_vs(&draw.program.name).is_some() {
                                let idx_info = match &draw.index {
                                    Some((r, t)) => format!("{t:?}@{}", r.size),
                                    None => "none".to_owned(),
                                };
                                unsafe {
                                    super::super::octa_diag::record_draw_indirect(
                                        &device.gpu,
                                        d,
                                        cmd,
                                        frame,
                                        &draw.program.name,
                                        batch,
                                        &inputs,
                                        &staging,
                                        offset,
                                        limits,
                                        idx_info,
                                        draw.vertices.len(),
                                    );
                                }
                            }
                            recording.invalidate_compute_state();
                            let handle = staging.handle;
                            mesh_keeps.push(super::super::mesh::Keep::indirect(inputs, staging));
                            gpu_indirects.push(Some((handle, offset, batch.max)));
                        } else {
                            gpu_indirects.push(None);
                        }
                    }
                }
                staged = indirect_mesh_args;
                for (idx, group_entry) in unified_draw_group.iter().enumerate() {
                    if let Some(&(gid, batch_index)) = group_entry.as_ref() {
                        let snap = unified_batches[gid]
                            .snapshot
                            .as_ref()
                            .expect("unified mesh argument snapshot");
                        let offset = snap.staged.1
                            + u64::from(batch_index)
                                * u64::from(super::super::indirect_guard::COMMAND_STRIDE);
                        staged[idx] = Some((snap.staged.0.clone(), offset));
                        if draws[idx].replay.is_some() {
                            batched_origins[idx] = Some((
                                snap.source.at(u64::from(snap.batch.stride) * u64::from(batch_index)),
                                snap.submission,
                            ));
                        }
                    }
                }
                *snapshot = unified_batches
                    .iter()
                    .max_by_key(|g| g.last_order)
                    .and_then(|g| g.snapshot.clone());
            } else if let Some(MeshLaunch::Batched { batch, .. }) = first.mesh_launch() {
                if let Some(inputs) = mesh_inputs {
                    inputs.reads(recording, true)?;
                    let staged = unsafe {
                        super::super::indirect_guard::record_commands(device, d, cmd, batch, &inputs,
                            [if has_replay { super::super::mesh::replay::MAX_INDIRECT_GROUPS } else { 0 }, 0], &first.program.name, [true; 2])?
                    };
                    unsafe {
                        super::super::indirect_guard::trace_staged_args(device, d, cmd,
                            first.program.name.trim_start_matches("vs="), &staged, batch.max, frame);
                    }
                    let source = ArgumentSource::new(&inputs.arguments.backing, inputs.arguments.offset,
                        batch.arguments.guest_address().map(|base| base + batch.offset));
                    mesh_keeps.push(super::super::mesh::Keep::indirect(inputs, staged.0.clone()));
                    *snapshot = Some(MeshSnapshot {
                        batch: batch.clone(), staged, source, submission, last_index: None,
                    });
                }
                let cached = snapshot.as_mut().expect("mesh argument snapshot");
                let (buffer, base) = &cached.staged;
                for (idx, (draw, args)) in draws.iter().zip(&mut staged).enumerate() {
                    let Some(MeshLaunch::Batched { index, .. }) = draw.mesh_launch() else {
                        bail!("mesh batch shares a render pass with unrelated work");
                    };
                    let offset = base + u64::from(*index) * u64::from(super::super::indirect_guard::COMMAND_STRIDE);
                    *args = Some((buffer.clone(), offset));
                    cached.last_index = cached.last_index.max(Some(*index));
                    if draw.replay.is_some() {
                        batched_origins[idx] = Some((
                            cached.source.at(u64::from(cached.batch.stride) * u64::from(*index)),
                            cached.submission,
                        ));
                    }
                }
            } else {
                *snapshot = None;
                staged = indirect_mesh_args;
            }
            let mesh_refs: Vec<Option<(&super::super::mesh::MeshDraw, &str)>> = draws
                .iter()
                .map(|draw| draw.mesh.as_ref().map(|m| (m, draw.program.name.as_str())))
                .collect();
            let timed_mesh = measure(Timed::RecordMesh);
            #[cfg(test)]
            let _t_mesh_prep = crate::direct::core2::record::bench_split::enter(
                crate::direct::core2::record::bench_split::Part::PassMeshPrep,
            );
            let mut prep = super::super::mesh::prepare_pass(
                device, &mesh_refs, &mut staged, frame, &mut recording.copies, draw_indices,
            )?;
            #[cfg(test)]
            drop(_t_mesh_prep);
            let scratch_handle = prep.scratch.handle;
            let gather = crate::live::on(crate::live::Id::ReplayBatch);
            let mut replay_items = Vec::with_capacity(draws.len());
            for (idx, draw) in draws.iter().enumerate() {
                recording.copies.set_command(draw_indices.get(idx).copied());
                let item = draw.replay.as_ref().map(|r| {
                    let pipeline = draw.program.compute_mesh_pipeline()?;
                    r.prepare(&device.gpu, pipeline, &draw.program.name, staged[idx].as_ref(), &mut recording.copies)
                }).transpose()?;
                replay_items.push(item.map(|mut job| {
                    job.batched_origin = batched_origins[idx];
                    if gather {
                        job.gather();
                    }
                    job
                }));
            }
            let capacity = super::super::mesh::SCRATCH_BYTES;
            let replay_scratch = if has_replay {
                let max_draws = replay_items.iter().flatten().map(|m| m.draws_bytes).max().unwrap_or(0);
                let max_pool = replay_items.iter().flatten().map(|m| m.pool_bytes).max().unwrap_or(0);
                let need = (max_draws + max_pool + (2 << 20)).max(super::super::mesh::replay::REPLAY_SCRATCH_BYTES);
                Some(super::super::mesh::replay::prepare_pass(device, need)?)
            } else {
                None
            };
            drop(timed_mesh);
            // The scratch ranges of draws in one rendering span must be disjoint.
            let replay_indirect_limit = if gather {
                super::super::mesh::replay::MAX_INDIRECT_SNAPSHOT_SLOTS
            } else {
                super::super::mesh::replay::indirect_batch_limit()
            };
            let chunk_inputs: Vec<(u64, Option<(u64, u64, bool, bool)>)> = prep
                .items
                .iter()
                .zip(&replay_items)
                .map(|(cached, replay)| {
                    (
                        cached.as_ref().map_or(0, |m| m.scratch_bytes()),
                        replay.as_ref().map(|m| {
                            (m.draws_bytes, m.pool_bytes, m.indirect(), m.is_single_window())
                        }),
                    )
                })
                .collect();
            let planned_chunks = plan_mesh_chunks(
                &chunk_inputs,
                capacity,
                replay_indirect_limit,
                gather,
                unified,
            );
            let mut planned_chunks = planned_chunks;
            let mut tiny = if CAPTURE {
                tiny_capture::select(frame, draws, &prep, &mut planned_chunks)
            } else { None };
            let mut chunks = Vec::with_capacity(planned_chunks.len());
            let mut reads = Vec::with_capacity(planned_chunks.len());
            for (range, cached_used, offsets) in planned_chunks {
                for (local, &off) in offsets.iter().enumerate() {
                    if let Some(m) = prep.items[range.start + local].as_mut() {
                        m.scratch_offset = off;
                    }
                }
                reads.push(waits::mesh_commands(cached_used, capacity));
                chunks.push(range);
            }
            for (range, &(base, _)) in chunks.iter().zip(&reads) {
                for item in prep.items[range.clone()].iter_mut().flatten() {
                    item.scratch_offset += base;
                }
            }

            if !barriers.is_empty() {
                unsafe {
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
                }
            }
            if fast {
                barriers.clear();
                PASS_SCRATCH.with(|s| s.borrow_mut().barriers = barriers);
            }

            let mut continued = false;
            let black_on = black_diag_on();
            let tree_on = tree_diag_on();
            let mut black_prev_ps = "none";
            let mut black_prev_pipe = 0u64;
            for (chunk_idx, (range, (_, scratch_read))) in chunks.into_iter().zip(reads).enumerate() {
                prep.scratch_read = scratch_read;
                let has_indirect_replay = replay_items[range.clone()]
                    .iter()
                    .flatten()
                    .any(|job| job.indirect());
                let windows = if has_indirect_replay {
                    let pass = replay_scratch.as_ref().expect("replay scratch");
                    unsafe {
                        super::super::mesh::replay::Prepared::snapshot_chunk_args(
                            d, cmd, recording, pass, &replay_items[range.clone()],
                        )?;
                    }
                    if range.len() == 1 {
                        replay_items[range.start].as_ref().unwrap().group_bases()
                    } else {
                        (0..1).step_by(1)
                    }
                } else {
                    (0..1).step_by(1)
                };
                for group_base in windows {
                    let mut chunk_stats = unsafe {
                        super::super::mesh::stats::ChunkRecorder::begin(
                            &device.gpu,
                            d,
                            cmd,
                            has_replay,
                        )
                    };
                    unsafe {
                        super::super::mesh::record_chunk_prep(
                            device,
                            d,
                            cmd,
                            recording,
                            &mut prep,
                            range.clone(),
                        )?;
                        if group_base == 0 && super::super::octa_diag::active() {
                            for idx in range.clone() {
                                if super::super::octa_diag::match_vs(&draws[idx].program.name).is_some() {
                                    super::super::octa_diag::record_mesh_indirect(
                                        &device.gpu,
                                        d,
                                        cmd,
                                        frame,
                                        &draws[idx].program.name,
                                        draws[idx].mesh_launch(),
                                        prep.items[idx].as_ref(),
                                        prep.guard_staging.as_ref(),
                                    );
                                }
                            }
                        }
                        if let Some(pass) = &replay_scratch {
                            super::super::mesh::replay::record(
                                device,
                                d,
                                cmd,
                                recording,
                                pass,
                                &mut replay_items[range.clone()],
                                &mut prep.keeps,
                                snapshot.as_ref(),
                                submission,
                                group_base,
                                chunk_stats.as_mut(),
                            )?;
                            if group_base == 0 && super::super::mesh::harness::capture_armed() {
                                for idx in range.clone() {
                                    let Some(job) = replay_items[idx].as_ref() else {
                                        continue;
                                    };
                                    let Some((hash, out_path)) =
                                        super::super::mesh::harness::claim_live_capture(job.label())
                                    else {
                                        continue;
                                    };
                                    let mut sources = Vec::new();
                                    {
                                        let views = device
                                            .views
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner());
                                        for &handle in &draws[idx].reads {
                                            if let Some(super::super::descriptors::Slot::Buffer(
                                                bdesc,
                                            )) = views.inspect_slot(handle)
                                                && let Ok((buf, off, sz, stride, _, _)) =
                                                    bdesc.record_source()
                                            {
                                                let gslot = views.global(handle).unwrap_or(0);
                                                sources.push((
                                                    super::super::mesh::harness::CapturedBufferKind::BindlessSlot,
                                                    gslot,
                                                    buf,
                                                    off,
                                                    sz,
                                                    stride,
                                                ));
                                            }
                                        }
                                    }
                                    let indirect_hdr = job
                                        .indirect()
                                        .then_some((pass.buffer.handle, job.header_offset));
                                    match super::super::mesh::harness::PendingInputCapture::record(
                                        &device.gpu,
                                        d,
                                        cmd,
                                        out_path,
                                        hash,
                                        job.replay_shape(),
                                        job.max_groups,
                                        indirect_hdr,
                                        job.push_words(),
                                        &sources,
                                    ) {
                                        Ok(pending) => prep
                                            .keeps
                                            .push(super::super::mesh::Keep::input_capture(pending)),
                                        Err(error) => eprintln!(
                                            "oldwolf mesh input capture failed | {error:#}"
                                        ),
                                    }
                                }
                            }
                        } else if let Some(cs) = chunk_stats.as_mut() {
                            for idx in range.clone() {
                                if let Some(item) = prep.items[idx].as_ref() {
                                    cs.note_cached_draw(
                                        &draws[idx].program.name,
                                        item.is_indirect(),
                                        u64::from(item.max_groups.max(1)),
                                    );
                                }
                            }
                        }
                    }
                    let pending = if CAPTURE && tiny.as_ref().is_some_and(|t| t.index == range.start) {
                        tiny.take().unwrap().record(
                            draws[range.start], &prep, cmd, frame,
                            continued || (depth_seen && color_seen.iter().all(|seen| *seen)),
                        )
                    } else { None };
                    if continued && !waits::title_only() {
                        let mut cont_barriers = Vec::with_capacity(first.colors.len() + 1);
                        for c in &first.colors {
                            cont_barriers.push(c.image().barrier(
                                Stage::COLOR_ATTACHMENT_OUTPUT,
                                Access::COLOR_ATTACHMENT_READ | Access::COLOR_ATTACHMENT_WRITE,
                                true,
                            ));
                        }
                        if let Some(v) = &first.depth {
                            cont_barriers.push(v.image().barrier(
                                Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS,
                                Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE,
                                true,
                            ));
                        }
                        unsafe {
                            d.cmd_pipeline_barrier2(
                                cmd,
                                &vk::DependencyInfo::default().image_memory_barriers(&cont_barriers),
                            );
                        }
                    }
                    let colors: Vec<_> = first
                        .colors
                        .iter()
                        .zip(color_seen)
                        .map(|(c, &s)| attachment(c, continued || s))
                        .collect();
                    let depth_info = first.depth.as_ref().map(|v| attachment(v, continued || depth_seen));
                    let mut info = vk::RenderingInfo::default()
                        .layer_count(layers)
                        .color_attachments(&colors)
                        .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent });
                    if let (Some(a), Some(v)) = (&depth_info, &first.depth) {
                        info = info.depth_attachment(a);
                        if v.image().aspect.contains(vk::ImageAspectFlags::STENCIL) {
                            info = info.stencil_attachment(a);
                        }
                    }
                    unsafe {
                        let _timed_emit = measure(Timed::RecordDrawEmit);
                #[cfg(test)]
                let _t_emit = crate::direct::core2::record::bench_split::enter(
                    crate::direct::core2::record::bench_split::Part::VkEmit,
                );
                        let chunk_uniform_shader = world_profile.is_none()
                            || range.len() <= 1
                            || draws[range.clone()]
                                .iter()
                                .all(|dr| Arc::ptr_eq(&dr.program, &draws[range.start].program));
                        if !chunk_uniform_shader
                            && let Some(wp) = world_profile.as_deref_mut()
                        {
                            let first_mesh = &draws[range.start].program;
                            wp.mark_shader(
                                d,
                                cmd,
                                super::super::world_profile::OpKind::Mesh,
                                Arc::as_ptr(first_mesh).addr(),
                                &first_mesh.name,
                                range.len() as u32,
                            );
                        }
                        if let Some(cs) = chunk_stats.as_mut() {
                            cs.begin_raster(d, cmd);
                        }
                        let mut probe = if world_profile.is_none() && !CAPTURE && first.colors.len() == 6 {
                            town_probe::Probe::begin(&device.gpu, cmd, frame, submission.batch, &draws[range.clone()])
                        } else {
                            None
                        };
                        if let Some(wp) = world_profile.as_deref_mut() {
                            wp.enter_scope(d, cmd);
                        }
                        d.cmd_begin_rendering(cmd, &info);
                        if let Some(wp) = world_profile.as_deref_mut() {
                            wp.in_scope(d, cmd, || scope_text(first, layers));
                        }
                        crate::buffer_views::bind(d, cmd, vk::PipelineBindPoint::GRAPHICS, first.layout, first.set);
                        let mut bound = vk::Pipeline::null();
                        let mut last_dyn: Option<*const NativeGraphics> = None;
                        let mut cache = EmitCache::new();
                        let guard_staging_handle = prep
                            .guard_staging
                            .as_ref()
                            .map_or(vk::Buffer::null(), |b| b.handle);
                        let mut black_gbuf_tag: Option<(String, String)> = None;
                        if chunk_uniform_shader && probe.is_none() {
                            for idx in range.clone() {
                                if prep.skipped[idx] {
                                    crate::status::skip(&crate::status::SKIPPED_MESH, "mesh_preparation");
                                    continue;
                                }
                                if black_on && group_base == 0 {
                                    if let Some(tag) = log_black_diag_draw(
                                        device, frame, &draws[idx], idx, draws.len(), chunk_idx, black_prev_ps, black_prev_pipe,
                                    ) {
                                        black_gbuf_tag = Some(tag);
                                    }
                                    black_prev_ps = ps_key_of(&draws[idx].program.name);
                                    black_prev_pipe = draws[idx].program.current_pipeline().map_or(0, vk::Handle::as_raw);
                                }
                                if tree_on && group_base == 0 {
                                    log_tree_diag_draw(
                                        device, frame, &draws[idx], idx, draws.len(), prep.items[idx].as_ref(),
                                    );
                                }
                                let replay = replay_items[idx].as_ref().zip(replay_scratch.as_ref())
                                    .map(|(item, pass)| (item, &*pass.buffer));
                                let gpu_ind = gpu_indirects.get(idx).copied().flatten();
                                draws[idx].emit(
                                    d,
                                    cmd,
                                    frame,
                                    &mut bound,
                                    &mut last_dyn,
                                    &mut cache,
                                    prep.items[idx].as_ref(),
                                    scratch_handle,
                                    guard_staging_handle,
                                    replay,
                                    gpu_ind,
                                    if group_base == 0 { images.world_pass.as_deref_mut() } else { None },
                                );
                            }
                            cache.close_pass(d, cmd, frame);
                            if let Some(wp) = world_profile.as_deref_mut() {
                                wp.leave_scope(d, cmd);
                            }
                            d.cmd_end_rendering(cmd);
                            if let Some(tag) = black_gbuf_tag.take() {
                                record_black_diag_gbuf(device, d, cmd, first, extent, frame, tag);
                            }
                            if let Some(wp) = world_profile.as_deref_mut() {
                                let prog = &draws[range.start].program;
                                let kind = if prog.mesh.is_some() || prog.mesh_replay.is_some() {
                                    super::super::world_profile::OpKind::Mesh
                                } else {
                                    super::super::world_profile::OpKind::Draw
                                };
                                wp.describe(|| prog.state_text());
                                wp.mark_shader(
                                    d,
                                    cmd,
                                    kind,
                                    Arc::as_ptr(prog).addr(),
                                    &prog.name,
                                    range.len() as u32,
                                );
                            }
                        } else {
                            let mut run_start = range.start;
                            while run_start < range.end {
                                let prog = &draws[run_start].program;
                                let mut run_end = run_start + 1;
                                while run_end < range.end && Arc::ptr_eq(&draws[run_end].program, prog) {
                                    run_end += 1;
                                }
                                let previous_pipeline = bound;
                                if let Some(p) = &probe {
                                    p.start_run(cmd);
                                }
                                for idx in run_start..run_end {
                                    if prep.skipped[idx] {
                                        crate::status::skip(&crate::status::SKIPPED_MESH, "mesh_preparation");
                                        continue;
                                    }
                                    if black_on && group_base == 0 {
                                        if let Some(tag) = log_black_diag_draw(
                                            device, frame, &draws[idx], idx, draws.len(), chunk_idx, black_prev_ps, black_prev_pipe,
                                        ) {
                                            black_gbuf_tag = Some(tag);
                                        }
                                        black_prev_ps = ps_key_of(&draws[idx].program.name);
                                        black_prev_pipe = draws[idx].program.current_pipeline().map_or(0, vk::Handle::as_raw);
                                    }
                                    if tree_on && group_base == 0 {
                                        log_tree_diag_draw(
                                            device, frame, &draws[idx], idx, draws.len(), prep.items[idx].as_ref(),
                                        );
                                    }
                                    let replay = replay_items[idx].as_ref().zip(replay_scratch.as_ref())
                                        .map(|(item, pass)| (item, &*pass.buffer));
                                    let gpu_ind = gpu_indirects.get(idx).copied().flatten();
                                    draws[idx].emit(
                                        d,
                                        cmd,
                                        frame,
                                        &mut bound,
                                        &mut last_dyn,
                                        &mut cache,
                                        prep.items[idx].as_ref(),
                                        scratch_handle,
                                        guard_staging_handle,
                                        replay,
                                        gpu_ind,
                                        if group_base == 0 { images.world_pass.as_deref_mut() } else { None },
                                    );
                                }
                                let kind = if prog.mesh.is_some() || prog.mesh_replay.is_some() {
                                    super::super::world_profile::OpKind::Mesh
                                } else {
                                    super::super::world_profile::OpKind::Draw
                                };
                                if let Some(p) = &mut probe {
                                    p.end_run(cmd, &draws[run_start..run_end], previous_pipeline, bound);
                                }
                                if run_end == range.end {
                                    cache.close_pass(d, cmd, frame);
                                    if let Some(wp) = world_profile.as_deref_mut() {
                                        wp.leave_scope(d, cmd);
                                    }
                                    d.cmd_end_rendering(cmd);
                                    if let Some(tag) = black_gbuf_tag.take() {
                                        record_black_diag_gbuf(device, d, cmd, first, extent, frame, tag);
                                    }
                                }
                                if let Some(wp) = world_profile.as_deref_mut() {
                                    wp.describe(|| prog.state_text());
                                    wp.mark_shader(
                                        d,
                                        cmd,
                                        kind,
                                        Arc::as_ptr(prog).addr(),
                                        &prog.name,
                                        (run_end - run_start) as u32,
                                    );
                                }
                                run_start = run_end;
                            }
                        }
                        if let Some(mut p) = probe {
                            p.finish(cmd);
                            prep.keeps.push(super::super::mesh::Keep::town(p));
                        }
                        if let Some(cs) = chunk_stats.as_mut() {
                            cs.end_raster(d, cmd);
                        }
                        if CAPTURE && let Some(pending) = pending {
                            pending.after(d, cmd, bound);
                            prep.keeps.push(super::super::mesh::Keep::tiny(pending));
                        }
                    }
                    if let Some(cs) = chunk_stats {
                        prep.keeps.push(super::super::mesh::Keep::stats(cs.finish()));
                    }
                    continued = true;
                }
            }
            mesh_keeps.extend(prep.into_keeps());
        }
        for t in first.targets() {
            initialized.insert(t.image().image);
        }
        unsafe { images.finish_depth_writes(cmd, recording, initialized)? };
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            let (u, w, r) = images.counts();
            println!(
                "oldwolf native pass | n={n} draws={} targets={} {}x{} uploads={u} written={w} read={r} first={}",
                draws.len(),
                first.colors.len(),
                extent.width,
                extent.height,
                first.program.name
            );
        }
        Ok((images, mesh_keeps))
    }

    #[inline]
    fn select_draw_pipeline(&self, pipeline: vk::Pipeline) -> vk::Pipeline {
        let p = &self.program;
        let pipeline = match &p.vk.variants {
            Some(variants) => {
                let flags = variants.active();
                match variants.slot(flags) {
                    Some(slot) => slot.select(pipeline, || {
                        self.device.compute_compiler.queue_uniform(p.word_count(), CompileTarget::VariantGraphics(Arc::clone(p), flags));
                    }),
                    None => pipeline,
                }
            }
            None => pipeline,
        };
        let pipeline = match &p.vk.short {
            Some((drawn_while, slot)) if crate::live::on(crate::live::Id::ShortPixelPrograms) == *drawn_while => slot.select(pipeline, || {
                self.device.compute_compiler.queue_uniform(p.word_count(), CompileTarget::ShortGraphics(Arc::clone(p)));
            }),
            _ => pipeline,
        };
        pipeline
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn emit(
        &self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        frame: u64,
        bound: &mut vk::Pipeline,
        last_dyn: &mut Option<*const NativeGraphics>,
        cache: &mut EmitCache,
        mesh: Option<&super::super::mesh::PreparedMesh<'_>>,
        scratch: vk::Buffer,
        guard_staging: vk::Buffer,
        replay: Option<(&super::super::mesh::replay::Prepared, &crate::memory::Buffer)>,
        indirect: Option<(vk::Buffer, u64, u32)>,
        world: Option<&mut super::precompile::world::Pass>,
    ) {
        let p = &self.program;
        let Some(pipeline) = p.current_pipeline() else {
            static PENDING_DROPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = PENDING_DROPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                eprintln!("oldwolf native draw skipped pending pipeline | n={n} shader={}", p.name);
            }
            return;
        };
        let pipeline = self.select_draw_pipeline(pipeline);
        if let Some(pass) = world && !indirect.is_some_and(|(_, _, max)| max == 0) {
            pass.emitted(p.vk.recipe.world_key, self.is_mesh_draw());
        }
        static TRACE_UI_BLEND: OnceLock<bool> = OnceLock::new();
        if *TRACE_UI_BLEND.get_or_init(|| std::env::var_os("OLDWOLF_TRACE_UI_BLEND").is_some_and(|v| v == "1"))
            && p.vk.recipe.colors.len() == 1
            && matches!(
                p.vk.recipe.colors[0],
                vk::Format::R8G8B8A8_UNORM
                    | vk::Format::R8G8B8A8_SRGB
                    | vk::Format::B8G8R8A8_UNORM
                    | vk::Format::B8G8R8A8_SRGB
                    | vk::Format::R8_UNORM
                    | vk::Format::A2B10G10R10_UNORM_PACK32
            )
        {
            static SEEN: OnceLock<Mutex<std::collections::HashSet<usize>>> = OnceLock::new();
            let seen = SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
            let key = Arc::as_ptr(p) as usize;
            let mut guard = seen.lock().unwrap();
            if guard.len() < 96 && guard.insert(key) {
                let r = &p.vk.recipe;
                if let Some(ds) = &p.dyn_state {
                    eprintln!(
                        "oldwolf ui blend trace | {} fmt={:?} dsv={:?} eds={} dual={} a2c={} mask={:#x} en={:?} eq={:?} wm={:?} stencil={} depth={} vp={}x{} bf={:?}",
                        p.name,
                        r.colors[0],
                        r.depth_format,
                        r.eds,
                        r.dual_src,
                        ds.alpha_to_coverage,
                        ds.sample_mask,
                        ds.color_blend_enables,
                        ds.color_blend_equations,
                        ds.color_write_masks,
                        ds.stencil_test_enable,
                        ds.depth_test_enable,
                        self.viewport.width as u32,
                        self.viewport.height as u32,
                        self.blend_factor,
                    );
                } else {
                    eprintln!(
                        "oldwolf ui blend trace | {} fmt={:?} dsv={:?} eds={} dual={} a2c={} mask={:#x} static_blend={:?} vp={}x{} bf={:?}",
                        p.name,
                        r.colors[0],
                        r.depth_format,
                        r.eds,
                        r.dual_src,
                        r.alpha_to_coverage,
                        r.sample_mask,
                        r.blend,
                        self.viewport.width as u32,
                        self.viewport.height as u32,
                        self.blend_factor,
                    );
                }
            }
        }
        let fast_draw = fast_draw_record();
        // The neutral pipeline is bound and draws nothing once the state of
        // this draw is set; it keeps all of it, so nothing is sent twice.
        let mut poke = false;
        unsafe {
            if *bound != pipeline {
                let break_mode = crate::live::int(crate::live::Id::PipeBreak);
                let r = &p.vk.recipe;
                // Not at the first draw of a pass: with that (4, gone), the card hung
                // twice in core2-49 and 50. Mode 5 breaks at the end of the pass before.
                let first = *bound == vk::Pipeline::null();
                // Nor for built-in state: the neutral pipeline draws with live state, and none is set.
                let live = p.dyn_state.is_some();
                let fits = break_mode != 0 && live && !r.colors.is_empty();
                cache.close_with = if fits && break_mode == 5 {
                    *p.vk.pipe_break[0].get_or_init(|| {
                        self.device.pipe_break.get(&p.gpu, self.layout, &r.colors, r.depth_format, r.stencil_format, false)
                    })
                } else {
                    None
                };
                let neutral = if fits && !first {
                    // Without dynamic state of its own, or with a second color
                    // source, a pipeline shares too little with the neutral one.
                    let keep = break_mode == 3 && !r.dual_src;
                    p.vk.pipe_break[usize::from(keep)]
                        .get_or_init(|| {
                            self.device.pipe_break.get(&p.gpu, self.layout, &r.colors, r.depth_format, r.stencil_format, keep)
                        })
                        .map(|neutral| (neutral, keep))
                } else {
                    None
                };
                let broke = neutral.is_some_and(|(_, keep)| !keep);
                if let Some((neutral, keep)) = neutral {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, neutral);
                    super::pipe_break::note(frame, break_mode, false);
                    if keep {
                        poke = true;
                    } else {
                        d.cmd_draw(cmd, if break_mode == 2 { 0 } else { 3 }, 1, 0, 0);
                    }
                }
                if !poke {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                }
                *bound = pipeline;
                if broke {
                    *last_dyn = None;
                    cache.after_pipe_break();
                } else if !fast_draw {
                    *last_dyn = None;
                } else if p.dyn_state.is_none() {
                    *last_dyn = None;
                    cache.invalidate_dyn_state();
                }
                cache.pipeline_changed();
            }
            if let Some(dyn_s) = &p.dyn_state {
                let p_ptr = Arc::as_ptr(p);
                if *last_dyn != Some(p_ptr) {
                    *last_dyn = Some(p_ptr);
                    if fast_draw {
                        cache.emit_dyn_state(d, cmd, dyn_s, &p.gpu, p.vk.recipe.dual_src);
                    } else {
                        d.cmd_set_cull_mode(cmd, dyn_s.cull_mode);
                        d.cmd_set_front_face(cmd, dyn_s.front_face);
                        d.cmd_set_depth_bias_enable(cmd, dyn_s.depth_bias_enable);
                        d.cmd_set_depth_bias(
                            cmd,
                            dyn_s.depth_bias_constant,
                            dyn_s.depth_bias_clamp,
                            dyn_s.depth_bias_slope,
                        );
                        d.cmd_set_depth_test_enable(cmd, dyn_s.depth_test_enable);
                        d.cmd_set_depth_write_enable(cmd, dyn_s.depth_write_enable);
                        d.cmd_set_depth_compare_op(cmd, dyn_s.depth_compare_op);
                        if p.gpu.depth_bounds {
                            d.cmd_set_depth_bounds_test_enable(cmd, dyn_s.depth_bounds_test_enable);
                        }
                        d.cmd_set_stencil_test_enable(cmd, dyn_s.stencil_test_enable);
                        d.cmd_set_stencil_op(
                            cmd,
                            vk::StencilFaceFlags::FRONT,
                            dyn_s.stencil_front.fail_op,
                            dyn_s.stencil_front.pass_op,
                            dyn_s.stencil_front.depth_fail_op,
                            dyn_s.stencil_front.compare_op,
                        );
                        d.cmd_set_stencil_op(
                            cmd,
                            vk::StencilFaceFlags::BACK,
                            dyn_s.stencil_back.fail_op,
                            dyn_s.stencil_back.pass_op,
                            dyn_s.stencil_back.depth_fail_op,
                            dyn_s.stencil_back.compare_op,
                        );
                        d.cmd_set_stencil_compare_mask(
                            cmd,
                            vk::StencilFaceFlags::FRONT_AND_BACK,
                            dyn_s.stencil_front.compare_mask,
                        );
                        d.cmd_set_stencil_write_mask(
                            cmd,
                            vk::StencilFaceFlags::FRONT_AND_BACK,
                            dyn_s.stencil_front.write_mask,
                        );
                        if let Some(eds3) = &p.gpu.eds3 {
                            let caps = p.gpu.eds3_caps;
                            if caps.polygon_mode {
                                eds3.cmd_set_polygon_mode(cmd, dyn_s.polygon_mode);
                            }
                            if caps.sample_mask {
                                eds3.cmd_set_sample_mask(
                                    cmd,
                                    vk::SampleCountFlags::TYPE_1,
                                    &[dyn_s.sample_mask],
                                );
                            }
                            if caps.alpha_to_coverage {
                                eds3.cmd_set_alpha_to_coverage_enable(cmd, dyn_s.alpha_to_coverage);
                            }
                            if !dyn_s.color_blend_enables.is_empty() && caps.blend_full() && !p.vk.recipe.dual_src {
                                eds3.cmd_set_color_blend_enable(cmd, 0, &dyn_s.color_blend_enables);
                                eds3.cmd_set_color_blend_equation(cmd, 0, &dyn_s.color_blend_equations);
                                eds3.cmd_set_color_write_mask(cmd, 0, &dyn_s.color_write_masks);
                            }
                        }
                    }
                }
            }
            if !self.push.is_empty() && cache.push(self.layout, &self.push) {
                let bytes = std::slice::from_raw_parts(self.push.as_ptr().cast::<u8>(), self.push.len() * 4);
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL, 0, bytes);
            }
            if cache.viewport(&self.viewport) {
                d.cmd_set_viewport(cmd, 0, &[self.viewport]);
            }
            if cache.scissor(self.scissor) {
                d.cmd_set_scissor(cmd, 0, &[self.scissor]);
            }
            if cache.topology(self.topology) {
                d.cmd_set_primitive_topology(cmd, self.topology);
            }
            if p.dyn_state.is_some() {
                if p.gpu.depth_bounds {
                    let [min, max] = if p.depth_bounds { self.depth_bounds } else { [0.0, 1.0] };
                    if cache.depth_bounds([min, max]) {
                        d.cmd_set_depth_bounds(cmd, min, max);
                    }
                }
            } else if p.depth_bounds {
                let [min, max] = self.depth_bounds;
                if cache.depth_bounds([min, max]) {
                    d.cmd_set_depth_bounds(cmd, min, max);
                }
            }
            if cache.blend(self.blend_factor) {
                d.cmd_set_blend_constants(cmd, &self.blend_factor);
            }
            // Vulkan wants the dynamic value whether or not the pipeline
            // tests stencil; it stays set until another value is recorded.
            let _ = p.stencil;
            if cache.stencil_ref(self.stencil_ref) {
                d.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, self.stencil_ref);
            }
            for (slot, range, stride) in &self.vertices {
                if cache.vertex(*slot, range.buffer.handle, range.offset, range.size, *stride) {
                    d.cmd_bind_vertex_buffers2(cmd, *slot, &[range.buffer.handle], &[range.offset], Some(&[range.size]), Some(&[*stride]));
                }
            }
            if poke {
                d.cmd_draw(cmd, 0, 1, 0, 0);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            }
            let _marker = if super::super::draw_markers::fast_draw_markers() && mesh.is_none() {
                let ez_code = p.vk.cached_early_z_code();
                let (zt, zw, zop) = match &p.dyn_state {
                    Some(s) => (
                        u8::from(s.depth_test_enable),
                        u8::from(s.depth_write_enable),
                        s.depth_compare_op.as_raw(),
                    ),
                    None => {
                        let z = &p.vk.recipe.depth;
                        (
                            z.depth_test_enable as u8,
                            z.depth_write_enable as u8,
                            z.depth_compare_op.as_raw(),
                        )
                    }
                };
                let entry = match (replay, indirect, self.arguments) {
                    (Some(_), _, _) => super::super::draw_markers::FastEntry::DrawReplay { ez_code, zt, zw, zop },
                    (None, Some((_, _, max)), _) => {
                        super::super::draw_markers::FastEntry::DrawIndirect { max, ez_code, zt, zw, zop }
                    }
                    (None, None, Arguments::Linear { count, instances, start, instance }) => {
                        super::super::draw_markers::FastEntry::DrawLinear {
                            count, instances, start, instance, ez_code, zt, zw, zop,
                        }
                    }
                    (None, None, Arguments::Indexed { count, instances, start, vertex, instance }) => {
                        super::super::draw_markers::FastEntry::DrawIndexed {
                            count, instances, start, vertex, instance, ez_code, zt, zw, zop,
                        }
                    }
                };
                super::super::draw_markers::begin_fast(&p.gpu, cmd, &p.name, entry)
            } else {
                super::super::draw_markers::begin(&p.gpu, cmd, || {
                    let kind = match (mesh, replay, indirect) {
                        (Some(m), _, _) => format!("mesh {}", m.describe()),
                        (None, Some(_), _) => "replay".to_owned(),
                        (None, None, Some((_, _, max))) => format!("indirect max={max}"),
                        (None, None, None) => format!("{:?}", self.arguments),
                    };
                    // Early-Z state of the pipeline + this draw's depth test.
                    let ez = if super::super::draw_markers::fast_draw_markers() {
                        super::super::early_z::Verdict::name_from_code(p.vk.cached_early_z_code())
                    } else {
                        super::super::early_z::describe(&p.vk.recipe.vk_key)
                    };
                    let zt = match &p.dyn_state {
                        Some(s) => format!("zt={} zw={} zop={}", u8::from(s.depth_test_enable), u8::from(s.depth_write_enable), s.depth_compare_op.as_raw()),
                        None => {
                            let z = &p.vk.recipe.depth;
                            format!("zt={} zw={} zop={}", z.depth_test_enable, z.depth_write_enable, z.depth_compare_op.as_raw())
                        }
                    };
                    format!("{} {kind} ez={ez} {zt}", p.name)
                })
            };
            if let Some(m) = mesh {
                m.emit(d, cmd, scratch, guard_staging);
                cache.foreign_binds();
                return;
            }
            if let Some((job, buffer)) = replay {
                job.emit(d, cmd, buffer);
                cache.foreign_binds();
                return;
            }
            if let Some((buffer, offset, max)) = indirect {
                let stride = super::super::indirect_guard::COMMAND_STRIDE;
                let limit = if p.gpu.indexed_indirect_count {
                    p.gpu.properties.limits.max_draw_indirect_count.max(1)
                } else {
                    1
                };
                if let Some((range, kind)) = &self.index
                    && cache.index(range.buffer.handle, range.offset, *kind)
                {
                    d.cmd_bind_index_buffer(cmd, range.buffer.handle, range.offset, *kind);
                }
                let mut first = 0;
                while first < max {
                    let count = (max - first).min(limit);
                    let offset = offset + u64::from(first) * u64::from(stride);
                    if self.index.is_some() {
                        d.cmd_draw_indexed_indirect(cmd, buffer, offset, count, stride);
                    } else {
                        d.cmd_draw_indirect(cmd, buffer, offset, count, stride);
                    }
                    first += count;
                }
                return;
            }
            match self.arguments {
                Arguments::Linear { count, instances, start, instance } => d.cmd_draw(cmd, count, instances, start, instance),
                Arguments::Indexed { count, instances, start, vertex, instance } => {
                    let (range, kind) = self.index.as_ref().expect("indexed draw has its index buffer");
                    if cache.index(range.buffer.handle, range.offset, *kind) {
                        d.cmd_bind_index_buffer(cmd, range.buffer.handle, range.offset, *kind);
                    }
                    d.cmd_draw_indexed(cmd, count, instances, start, vertex, instance);
                }
            }
        }
    }
}

#[derive(Default)]
struct PassScratch {
    barriers: Vec<vk::ImageMemoryBarrier2<'static>>,
    reads: Vec<u64>,
}

thread_local! {
    static PASS_SCRATCH: std::cell::RefCell<PassScratch> = std::cell::RefCell::new(PassScratch::default());
}

/// `OLDWOLF_FAST_DRAW_RECORD=1` (default OFF): zero-alloc render pass scratch
/// & stack attachment arrays, single-draw pass fast path, inline `EmitCache`
/// push/vertex storage, cross-pipeline `DynamicState` differential emission,
/// and lock-free steady-state `world::Pass` filtering.
pub(in crate::direct) fn fast_draw_record() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if let Some(v) = TEST_FAST_DRAW_RECORD.with(std::cell::Cell::get) {
        return v;
    }
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_FAST_DRAW_RECORD").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static TEST_FAST_DRAW_RECORD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(in crate::direct) fn set_test_fast_draw_record(val: Option<bool>) {
    TEST_FAST_DRAW_RECORD.with(|c| c.set(val));
}

#[derive(Clone, Copy)]
struct CachedDynState {
    cull_mode: vk::CullModeFlags,
    front_face: vk::FrontFace,
    depth_bias_enable: bool,
    depth_bias: [u32; 3],
    depth_test_enable: bool,
    depth_write_enable: bool,
    depth_compare_op: vk::CompareOp,
    depth_bounds_test_enable: bool,
    stencil_test_enable: bool,
    stencil_front: vk::StencilOpState,
    stencil_back: vk::StencilOpState,
    polygon_mode: vk::PolygonMode,
    sample_mask: u32,
    alpha_to_coverage: bool,
    blend_valid: bool,
    blend_count: u8,
    blend_enables: [vk::Bool32; 8],
    blend_equations: [vk::ColorBlendEquationEXT; 8],
    write_masks: [vk::ColorComponentFlags; 8],
}

/// The per-draw dynamic values last recorded in one rendering scope, so a
/// draw records only the values that differ from the draw before it.
/// Every native pipeline declares viewport, scissor, topology, blend
/// constants and stencil reference dynamic (`create` above), so those
/// survive a pipeline bind. Depth bounds and vertex strides are dynamic only
/// in some pipelines: a bind forgets them. Mesh and replay draws record
/// their own push constants and index buffer: those are forgotten after them.
/// `OLDWOLF_DRAW_STATE_CACHE=0` records every value for every draw (old path).
pub(in crate::direct) struct EmitCache {
    on: bool,
    push_layout: vk::PipelineLayout,
    push_len: u8,
    push_inline: [u32; 32],
    push_overflow: Vec<u32>,
    viewport: Option<[u32; 6]>,
    scissor: Option<vk::Rect2D>,
    topology: Option<vk::PrimitiveTopology>,
    depth_bounds: Option<[u32; 2]>,
    blend: Option<[u32; 4]>,
    stencil_ref: Option<u32>,
    vertices_mask: u16,
    vertices_inline: [(vk::Buffer, u64, u64, u64); 16],
    vertices_overflow: Vec<(u32, vk::Buffer, u64, u64, u64)>,
    index: Option<(vk::Buffer, u64, vk::IndexType)>,
    dyn_cache: Option<CachedDynState>,
    /// `PIPE_BREAK=5`: the neutral pipeline that ends the pass after the
    /// pipeline that is bound now.
    close_with: Option<vk::Pipeline>,
}

fn changed<T: PartialEq>(on: bool, slot: &mut Option<T>, value: T) -> bool {
    if on && slot.as_ref() == Some(&value) {
        return false;
    }
    *slot = Some(value);
    true
}

impl EmitCache {
    pub(in crate::direct) fn new() -> Self {
        static ON: OnceLock<bool> = OnceLock::new();
        Self::with(*ON.get_or_init(|| std::env::var_os("OLDWOLF_DRAW_STATE_CACHE").is_none_or(|v| v != "0")))
    }

    fn with(on: bool) -> Self {
        Self {
            on,
            push_layout: vk::PipelineLayout::null(),
            push_len: 0,
            push_inline: [0; 32],
            push_overflow: Vec::new(),
            viewport: None,
            scissor: None,
            topology: None,
            depth_bounds: None,
            blend: None,
            stencil_ref: None,
            vertices_mask: 0,
            vertices_inline: [(vk::Buffer::null(), 0, 0, 0); 16],
            vertices_overflow: Vec::new(),
            index: None,
            dyn_cache: None,
            close_with: None,
        }
    }

    /// The first draw of a pass gets no break before it, so the pass before it
    /// ends with one. Only as the last thing inside a pass: its state is gone.
    unsafe fn close_pass(&mut self, d: &ash::Device, cmd: vk::CommandBuffer, frame: u64) {
        if let Some(neutral) = self.close_with.take() {
            super::pipe_break::note(frame, 5, true);
            // SAFETY: the pass of the last bound pipeline is still open, and the
            // neutral pipeline was made for its attachments.
            unsafe {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, neutral);
                d.cmd_draw(cmd, 3, 1, 0, 0);
            }
        }
    }

    fn pipeline_changed(&mut self) {
        self.depth_bounds = None;
        self.vertices_mask = 0;
        self.vertices_overflow.clear();
    }

    fn invalidate_dyn_state(&mut self) {
        self.dyn_cache = None;
    }

    fn after_pipe_break(&mut self) {
        self.push_layout = vk::PipelineLayout::null();
        self.push_len = 0;
        self.push_overflow.clear();
        self.viewport = None;
        self.scissor = None;
        self.topology = None;
        self.depth_bounds = None;
        self.blend = None;
        self.stencil_ref = None;
        self.vertices_mask = 0;
        self.vertices_overflow.clear();
        self.index = None;
        self.dyn_cache = None;
    }

    unsafe fn emit_dyn_state(
        &mut self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        dyn_s: &DynamicState,
        gpu: &Gpu,
        dual_src: bool,
    ) {
        let bias = [
            dyn_s.depth_bias_constant.to_bits(),
            dyn_s.depth_bias_clamp.to_bits(),
            dyn_s.depth_bias_slope.to_bits(),
        ];
        let want_blend = !dyn_s.color_blend_enables.is_empty()
            && gpu.eds3.is_some()
            && gpu.eds3_caps.blend_full()
            && !dual_src;
        let n = dyn_s.color_blend_enables.len();
        if let Some(prev) = &mut self.dyn_cache {
            unsafe {
                if prev.cull_mode != dyn_s.cull_mode {
                    d.cmd_set_cull_mode(cmd, dyn_s.cull_mode);
                    prev.cull_mode = dyn_s.cull_mode;
                }
                if prev.front_face != dyn_s.front_face {
                    d.cmd_set_front_face(cmd, dyn_s.front_face);
                    prev.front_face = dyn_s.front_face;
                }
                if prev.depth_bias_enable != dyn_s.depth_bias_enable {
                    d.cmd_set_depth_bias_enable(cmd, dyn_s.depth_bias_enable);
                    prev.depth_bias_enable = dyn_s.depth_bias_enable;
                }
                if prev.depth_bias != bias {
                    d.cmd_set_depth_bias(
                        cmd,
                        dyn_s.depth_bias_constant,
                        dyn_s.depth_bias_clamp,
                        dyn_s.depth_bias_slope,
                    );
                    prev.depth_bias = bias;
                }
                if prev.depth_test_enable != dyn_s.depth_test_enable {
                    d.cmd_set_depth_test_enable(cmd, dyn_s.depth_test_enable);
                    prev.depth_test_enable = dyn_s.depth_test_enable;
                }
                if prev.depth_write_enable != dyn_s.depth_write_enable {
                    d.cmd_set_depth_write_enable(cmd, dyn_s.depth_write_enable);
                    prev.depth_write_enable = dyn_s.depth_write_enable;
                }
                if prev.depth_compare_op != dyn_s.depth_compare_op {
                    d.cmd_set_depth_compare_op(cmd, dyn_s.depth_compare_op);
                    prev.depth_compare_op = dyn_s.depth_compare_op;
                }
                if gpu.depth_bounds && prev.depth_bounds_test_enable != dyn_s.depth_bounds_test_enable {
                    d.cmd_set_depth_bounds_test_enable(cmd, dyn_s.depth_bounds_test_enable);
                    prev.depth_bounds_test_enable = dyn_s.depth_bounds_test_enable;
                }
                if prev.stencil_test_enable != dyn_s.stencil_test_enable {
                    d.cmd_set_stencil_test_enable(cmd, dyn_s.stencil_test_enable);
                    prev.stencil_test_enable = dyn_s.stencil_test_enable;
                }
                if prev.stencil_front.fail_op != dyn_s.stencil_front.fail_op
                    || prev.stencil_front.pass_op != dyn_s.stencil_front.pass_op
                    || prev.stencil_front.depth_fail_op != dyn_s.stencil_front.depth_fail_op
                    || prev.stencil_front.compare_op != dyn_s.stencil_front.compare_op
                {
                    d.cmd_set_stencil_op(
                        cmd,
                        vk::StencilFaceFlags::FRONT,
                        dyn_s.stencil_front.fail_op,
                        dyn_s.stencil_front.pass_op,
                        dyn_s.stencil_front.depth_fail_op,
                        dyn_s.stencil_front.compare_op,
                    );
                    prev.stencil_front.fail_op = dyn_s.stencil_front.fail_op;
                    prev.stencil_front.pass_op = dyn_s.stencil_front.pass_op;
                    prev.stencil_front.depth_fail_op = dyn_s.stencil_front.depth_fail_op;
                    prev.stencil_front.compare_op = dyn_s.stencil_front.compare_op;
                }
                if prev.stencil_back.fail_op != dyn_s.stencil_back.fail_op
                    || prev.stencil_back.pass_op != dyn_s.stencil_back.pass_op
                    || prev.stencil_back.depth_fail_op != dyn_s.stencil_back.depth_fail_op
                    || prev.stencil_back.compare_op != dyn_s.stencil_back.compare_op
                {
                    d.cmd_set_stencil_op(
                        cmd,
                        vk::StencilFaceFlags::BACK,
                        dyn_s.stencil_back.fail_op,
                        dyn_s.stencil_back.pass_op,
                        dyn_s.stencil_back.depth_fail_op,
                        dyn_s.stencil_back.compare_op,
                    );
                    prev.stencil_back = dyn_s.stencil_back;
                }
                if prev.stencil_front.compare_mask != dyn_s.stencil_front.compare_mask {
                    d.cmd_set_stencil_compare_mask(
                        cmd,
                        vk::StencilFaceFlags::FRONT_AND_BACK,
                        dyn_s.stencil_front.compare_mask,
                    );
                    prev.stencil_front.compare_mask = dyn_s.stencil_front.compare_mask;
                }
                if prev.stencil_front.write_mask != dyn_s.stencil_front.write_mask {
                    d.cmd_set_stencil_write_mask(
                        cmd,
                        vk::StencilFaceFlags::FRONT_AND_BACK,
                        dyn_s.stencil_front.write_mask,
                    );
                    prev.stencil_front.write_mask = dyn_s.stencil_front.write_mask;
                }
                if let Some(eds3) = &gpu.eds3 {
                    let caps = gpu.eds3_caps;
                    if caps.polygon_mode && prev.polygon_mode != dyn_s.polygon_mode {
                        eds3.cmd_set_polygon_mode(cmd, dyn_s.polygon_mode);
                        prev.polygon_mode = dyn_s.polygon_mode;
                    }
                    if caps.sample_mask && prev.sample_mask != dyn_s.sample_mask {
                        eds3.cmd_set_sample_mask(cmd, vk::SampleCountFlags::TYPE_1, &[dyn_s.sample_mask]);
                        prev.sample_mask = dyn_s.sample_mask;
                    }
                    if caps.alpha_to_coverage && prev.alpha_to_coverage != dyn_s.alpha_to_coverage {
                        eds3.cmd_set_alpha_to_coverage_enable(cmd, dyn_s.alpha_to_coverage);
                        prev.alpha_to_coverage = dyn_s.alpha_to_coverage;
                    }
                    if want_blend {
                        let eq_same = |a: &vk::ColorBlendEquationEXT, b: &vk::ColorBlendEquationEXT| {
                            a.src_color_blend_factor == b.src_color_blend_factor
                                && a.dst_color_blend_factor == b.dst_color_blend_factor
                                && a.color_blend_op == b.color_blend_op
                                && a.src_alpha_blend_factor == b.src_alpha_blend_factor
                                && a.dst_alpha_blend_factor == b.dst_alpha_blend_factor
                                && a.alpha_blend_op == b.alpha_blend_op
                        };
                        let same_blend = prev.blend_valid
                            && usize::from(prev.blend_count) == n
                            && n <= 8
                            && prev.blend_enables[..n] == dyn_s.color_blend_enables[..]
                            && prev.write_masks[..n] == dyn_s.color_write_masks[..]
                            && prev.blend_equations[..n]
                                .iter()
                                .zip(&dyn_s.color_blend_equations)
                                .all(|(a, b)| eq_same(a, b));
                        if !same_blend {
                            eds3.cmd_set_color_blend_enable(cmd, 0, &dyn_s.color_blend_enables);
                            eds3.cmd_set_color_blend_equation(cmd, 0, &dyn_s.color_blend_equations);
                            eds3.cmd_set_color_write_mask(cmd, 0, &dyn_s.color_write_masks);
                            if n <= 8 {
                                prev.blend_valid = true;
                                prev.blend_count = n as u8;
                                prev.blend_enables[..n].copy_from_slice(&dyn_s.color_blend_enables);
                                prev.blend_equations[..n].copy_from_slice(&dyn_s.color_blend_equations);
                                prev.write_masks[..n].copy_from_slice(&dyn_s.color_write_masks);
                            } else {
                                prev.blend_valid = false;
                            }
                        }
                    } else if dual_src {
                        prev.blend_valid = false;
                    }
                }
            }
            return;
        }
        unsafe {
            d.cmd_set_cull_mode(cmd, dyn_s.cull_mode);
            d.cmd_set_front_face(cmd, dyn_s.front_face);
            d.cmd_set_depth_bias_enable(cmd, dyn_s.depth_bias_enable);
            d.cmd_set_depth_bias(
                cmd,
                dyn_s.depth_bias_constant,
                dyn_s.depth_bias_clamp,
                dyn_s.depth_bias_slope,
            );
            d.cmd_set_depth_test_enable(cmd, dyn_s.depth_test_enable);
            d.cmd_set_depth_write_enable(cmd, dyn_s.depth_write_enable);
            d.cmd_set_depth_compare_op(cmd, dyn_s.depth_compare_op);
            if gpu.depth_bounds {
                d.cmd_set_depth_bounds_test_enable(cmd, dyn_s.depth_bounds_test_enable);
            }
            d.cmd_set_stencil_test_enable(cmd, dyn_s.stencil_test_enable);
            d.cmd_set_stencil_op(
                cmd,
                vk::StencilFaceFlags::FRONT,
                dyn_s.stencil_front.fail_op,
                dyn_s.stencil_front.pass_op,
                dyn_s.stencil_front.depth_fail_op,
                dyn_s.stencil_front.compare_op,
            );
            d.cmd_set_stencil_op(
                cmd,
                vk::StencilFaceFlags::BACK,
                dyn_s.stencil_back.fail_op,
                dyn_s.stencil_back.pass_op,
                dyn_s.stencil_back.depth_fail_op,
                dyn_s.stencil_back.compare_op,
            );
            d.cmd_set_stencil_compare_mask(
                cmd,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                dyn_s.stencil_front.compare_mask,
            );
            d.cmd_set_stencil_write_mask(
                cmd,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                dyn_s.stencil_front.write_mask,
            );
            let mut blend_enables = [0; 8];
            let mut blend_equations = [vk::ColorBlendEquationEXT::default(); 8];
            let mut write_masks = [vk::ColorComponentFlags::empty(); 8];
            let mut blend_valid = false;
            if let Some(eds3) = &gpu.eds3 {
                let caps = gpu.eds3_caps;
                if caps.polygon_mode {
                    eds3.cmd_set_polygon_mode(cmd, dyn_s.polygon_mode);
                }
                if caps.sample_mask {
                    eds3.cmd_set_sample_mask(cmd, vk::SampleCountFlags::TYPE_1, &[dyn_s.sample_mask]);
                }
                if caps.alpha_to_coverage {
                    eds3.cmd_set_alpha_to_coverage_enable(cmd, dyn_s.alpha_to_coverage);
                }
                if want_blend {
                    eds3.cmd_set_color_blend_enable(cmd, 0, &dyn_s.color_blend_enables);
                    eds3.cmd_set_color_blend_equation(cmd, 0, &dyn_s.color_blend_equations);
                    eds3.cmd_set_color_write_mask(cmd, 0, &dyn_s.color_write_masks);
                    if n <= 8 {
                        blend_valid = true;
                        blend_enables[..n].copy_from_slice(&dyn_s.color_blend_enables);
                        blend_equations[..n].copy_from_slice(&dyn_s.color_blend_equations);
                        write_masks[..n].copy_from_slice(&dyn_s.color_write_masks);
                    }
                }
            }
            self.dyn_cache = Some(CachedDynState {
                cull_mode: dyn_s.cull_mode,
                front_face: dyn_s.front_face,
                depth_bias_enable: dyn_s.depth_bias_enable,
                depth_bias: bias,
                depth_test_enable: dyn_s.depth_test_enable,
                depth_write_enable: dyn_s.depth_write_enable,
                depth_compare_op: dyn_s.depth_compare_op,
                depth_bounds_test_enable: dyn_s.depth_bounds_test_enable,
                stencil_test_enable: dyn_s.stencil_test_enable,
                stencil_front: dyn_s.stencil_front,
                stencil_back: dyn_s.stencil_back,
                polygon_mode: dyn_s.polygon_mode,
                sample_mask: dyn_s.sample_mask,
                alpha_to_coverage: dyn_s.alpha_to_coverage,
                blend_valid,
                blend_count: n.min(8) as u8,
                blend_enables,
                blend_equations,
                write_masks,
            });
        }
    }

    fn foreign_binds(&mut self) {
        self.push_layout = vk::PipelineLayout::null();
        self.push_len = 0;
        self.push_overflow.clear();
        self.index = None;
    }

    fn push(&mut self, layout: vk::PipelineLayout, words: &[u32]) -> bool {
        let len = words.len();
        if len <= self.push_inline.len() {
            if self.on
                && self.push_layout == layout
                && usize::from(self.push_len) == len
                && &self.push_inline[..len] == words
            {
                return false;
            }
            self.push_layout = layout;
            self.push_len = len as u8;
            self.push_inline[..len].copy_from_slice(words);
            self.push_overflow.clear();
            return true;
        }
        if self.on
            && self.push_layout == layout
            && self.push_len == u8::MAX
            && self.push_overflow.as_slice() == words
        {
            return false;
        }
        self.push_layout = layout;
        self.push_len = u8::MAX;
        self.push_overflow.clear();
        self.push_overflow.extend_from_slice(words);
        true
    }

    fn viewport(&mut self, v: &vk::Viewport) -> bool {
        let bits = [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits);
        changed(self.on, &mut self.viewport, bits)
    }

    fn scissor(&mut self, s: vk::Rect2D) -> bool {
        changed(self.on, &mut self.scissor, s)
    }

    fn topology(&mut self, t: vk::PrimitiveTopology) -> bool {
        changed(self.on, &mut self.topology, t)
    }

    fn depth_bounds(&mut self, b: [f32; 2]) -> bool {
        changed(self.on, &mut self.depth_bounds, b.map(f32::to_bits))
    }

    fn blend(&mut self, b: [f32; 4]) -> bool {
        changed(self.on, &mut self.blend, b.map(f32::to_bits))
    }

    fn stencil_ref(&mut self, r: u32) -> bool {
        changed(self.on, &mut self.stencil_ref, r)
    }

    fn vertex(&mut self, slot: u32, buffer: vk::Buffer, offset: u64, size: u64, stride: u64) -> bool {
        if let Some(cell) = self.vertices_inline.get_mut(slot as usize) {
            let bit = 1u16 << slot;
            let entry = (buffer, offset, size, stride);
            if self.on && (self.vertices_mask & bit) != 0 && *cell == entry {
                return false;
            }
            self.vertices_mask |= bit;
            *cell = entry;
            return true;
        }
        let entry = (slot, buffer, offset, size, stride);
        match self.vertices_overflow.iter_mut().find(|e| e.0 == slot) {
            Some(e) if self.on && *e == entry => false,
            Some(e) => {
                *e = entry;
                true
            }
            None => {
                self.vertices_overflow.push(entry);
                true
            }
        }
    }

    fn index(&mut self, buffer: vk::Buffer, offset: u64, kind: vk::IndexType) -> bool {
        changed(self.on, &mut self.index, (buffer, offset, kind))
    }
}

/// Maximum `indirect_guard` ring staging bytes accumulated by one render pass
/// before starting a new pass. Kept to half of `indirect_guard::STAGING_BYTES`.
pub(in crate::direct) fn max_pass_staging() -> u64 {
    if crate::live::on(crate::live::Id::UnifiedPass) {
        2 << 20
    } else {
        256 << 10
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UnifiedBatchPlan {
    min_index: u32,
    max_index: u32,
    has_replay: bool,
    first_pos: usize,
    last_order: usize,
}

struct UnifiedBatchState {
    batch: Arc<super::super::indirect::Batch>,
    max_index: u32,
    has_replay: bool,
    first_pos: usize,
    last_order: usize,
    inputs: Option<super::super::indirect::Inputs>,
    snapshot: Option<super::super::indirect::MeshSnapshot>,
}

/// Group `MeshLaunch::Batched` draws into distinct `ExecuteIndirect` invocations
/// using their pre-`GROUP_DRAWS` command order (`orig_order`).
/// Each entry is `(orig_order, draw_pos, batch_ptr, batch_index, is_replay)`.
fn plan_batched_mesh_groups(
    draw_count: usize,
    entries: &[(usize, usize, usize, u32, bool)],
) -> (Vec<UnifiedBatchPlan>, Vec<Option<(usize, u32)>>) {
    let mut per_draw = vec![None; draw_count];
    if entries.is_empty() {
        return (Vec::new(), per_draw);
    }
    let mut sorted = entries.to_vec();
    sorted.sort_by_key(|&(orig, pos, _, _, _)| (orig, pos));
    let mut plans: Vec<UnifiedBatchPlan> = Vec::new();
    let mut open_by_ptr: Vec<(usize, usize)> = Vec::new();
    for (orig, pos, ptr, index, is_replay) in sorted {
        let existing = open_by_ptr
            .iter()
            .find(|&&(p, _)| p == ptr)
            .map(|&(_, pid)| pid)
            .filter(|&pid| plans[pid].max_index < index);
        if let Some(pid) = existing {
            let p = &mut plans[pid];
            p.max_index = index;
            p.has_replay |= is_replay;
            p.last_order = orig;
            per_draw[pos] = Some((pid, index));
        } else {
            let pid = plans.len();
            plans.push(UnifiedBatchPlan {
                min_index: index,
                max_index: index,
                has_replay: is_replay,
                first_pos: pos,
                last_order: orig,
            });
            if let Some(slot) = open_by_ptr.iter_mut().find(|(p, _)| *p == ptr) {
                slot.1 = pid;
            } else {
                open_by_ptr.push((ptr, pid));
            }
            per_draw[pos] = Some((pid, index));
        }
    }
    (plans, per_draw)
}

/// Partition draws of one pass into rendering chunks whose mesh and replay
/// scratch allocations fit disjointly.
/// Each item is `(cached_bytes, Option<(draws_bytes, pool_bytes, is_indirect, is_single_window)>)`.
fn plan_mesh_chunks(
    items: &[(u64, Option<(u64, u64, bool, bool)>)],
    capacity: u64,
    replay_indirect_limit: usize,
    gather: bool,
    unified: bool,
) -> Vec<(std::ops::Range<usize>, u64, Vec<u64>)> {
    let mut chunks = Vec::new();
    let mut offsets = Vec::new();
    let mut start = 0usize;
    let mut previous_indirect = false;
    let mut previous_multi_window = false;
    let (mut cached_used, mut replay_draws_used, mut replay_pool_used, mut replay_count) =
        (0u64, 0u64, 0u64, 0usize);
    if !unified {
        for (idx, &(cached_bytes, replay)) in items.iter().enumerate() {
            let (r_draws, r_pool, r_inc) =
                replay.map_or((0, 0, 0), |(d, p, _, _)| (d, p, 1));
            let indirect = match replay {
                None if gather => previous_indirect,
                job => job.is_some_and(|(_, _, ind, _)| ind),
            };
            let multi_window = replay.is_some_and(|(_, _, ind, sw)| ind && !sw);
            let max_chunk_draws = if indirect {
                replay_indirect_limit
            } else {
                super::super::mesh::replay::REPLAY_MAX_CHUNK_DRAWS
            };
            if idx > start
                && (indirect != previous_indirect && !(gather && replay_count == 0)
                    || multi_window
                    || previous_multi_window
                    || cached_used + cached_bytes > capacity
                    || replay_draws_used + r_draws > super::super::mesh::replay::REPLAY_DRAWS_BUDGET
                    || (!indirect && replay_pool_used + r_pool > super::super::mesh::replay::REPLAY_POOL_BUDGET)
                    || replay_count + r_inc > max_chunk_draws)
            {
                chunks.push((start..idx, cached_used, std::mem::take(&mut offsets)));
                start = idx;
                cached_used = 0;
                replay_draws_used = 0;
                replay_pool_used = 0;
                replay_count = 0;
            }
            offsets.push(cached_used);
            cached_used += cached_bytes;
            replay_draws_used += r_draws;
            replay_pool_used += r_pool;
            replay_count += r_inc;
            previous_indirect = indirect;
            previous_multi_window = multi_window;
        }
    } else {
        for (idx, &(cached_bytes, replay)) in items.iter().enumerate() {
            let has_job = replay.is_some();
            let (r_draws, r_pool, r_inc, job_indirect, single_window) =
                replay.map_or((0, 0, 0, false, true), |(d, p, ind, sw)| (d, p, 1, ind, sw));
            let eff_indirect = if has_job { job_indirect } else { previous_indirect };
            let multi_window = has_job && job_indirect && !single_window;
            let max_chunk_draws = if eff_indirect {
                replay_indirect_limit
            } else {
                super::super::mesh::replay::REPLAY_MAX_CHUNK_DRAWS
            };
            let mode_change = has_job && replay_count > 0 && job_indirect != previous_indirect;
            if idx > start
                && (mode_change
                    || multi_window
                    || previous_multi_window
                    || cached_used + cached_bytes > capacity
                    || (has_job
                        && (replay_draws_used + r_draws > super::super::mesh::replay::REPLAY_DRAWS_BUDGET
                            // Gathered jobs count their groups on the card, and one
                            // that did not fit goes alone from then on.
                            || (!(eff_indirect && gather)
                                && replay_pool_used + r_pool
                                    > super::super::mesh::replay::REPLAY_POOL_BUDGET)
                            || replay_count + r_inc > max_chunk_draws)))
            {
                chunks.push((start..idx, cached_used, std::mem::take(&mut offsets)));
                start = idx;
                cached_used = 0;
                replay_draws_used = 0;
                replay_pool_used = 0;
                replay_count = 0;
            }
            offsets.push(cached_used);
            cached_used += cached_bytes;
            replay_draws_used += r_draws;
            replay_pool_used += r_pool;
            replay_count += r_inc;
            if has_job {
                previous_indirect = job_indirect;
            }
            previous_multi_window = multi_window;
        }
    }
    if start < items.len() {
        chunks.push((start..items.len(), cached_used, offsets));
    }
    chunks
}

/// Two attachment objects name the same render target when they cover the
/// same image, subresource range, format, extent, read-only mask and guest
/// resource. Each CreateRTV/CreateDSV makes its own view object, so the title
/// re-creating a descriptor for the same target must not split the pass.
pub(in crate::direct) fn same_target(
    a: &super::super::descriptors::Attachment,
    b: &super::super::descriptors::Attachment,
) -> bool {
    TargetKey::of(a) == TargetKey::of(b)
}

/// Everything the rendering scope, its layout transitions and the guest write
/// tracking read from an attachment, except the view handle itself.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct TargetKey {
    image: usize,
    resource: usize,
    format: vk::Format,
    width: u32,
    height: u32,
    read_only: u32,
    aspect: vk::ImageAspectFlags,
    mips: (u32, u32),
    layers: (u32, u32),
}

impl TargetKey {
    fn of(a: &super::super::descriptors::Attachment) -> Self {
        let r = a.range;
        Self {
            image: Arc::as_ptr(a.image_arc()) as usize,
            resource: std::ptr::from_ref(&*a.resource) as usize,
            format: a.format,
            width: a.extent.width,
            height: a.extent.height,
            read_only: a.read_only,
            aspect: r.aspect_mask,
            mips: (r.base_mip_level, r.level_count),
            layers: (r.base_array_layer, r.layer_count),
        }
    }
}

#[cfg(test)]
mod pass_merge_tests {
    use super::*;

    fn key(image: usize, mip: u32) -> TargetKey {
        TargetKey {
            image, resource: image + 1000, format: vk::Format::R16G16B16A16_SFLOAT,
            width: 1280 >> mip, height: 720 >> mip, read_only: 0,
            aspect: vk::ImageAspectFlags::COLOR, mips: (mip, 1), layers: (0, 1),
        }
    }

    // Same grouping rule as the NativeDraw arm: a draw joins the open pass
    // only when its target matches the pass's first draw and no other
    // command (None) stands between them.
    fn group(stream: &[Option<(usize, TargetKey)>], merge: bool) -> Vec<Vec<usize>> {
        let mut passes: Vec<Vec<usize>> = Vec::new();
        let mut open: Option<(usize, TargetKey)> = None;
        for (i, item) in stream.iter().enumerate() {
            match item {
                None => open = None,
                Some((view, k)) => {
                    let joins = open.is_some_and(|(v, ok)| v == *view || (merge && ok == *k));
                    if joins {
                        passes.last_mut().unwrap().push(i);
                    } else {
                        passes.push(vec![i]);
                        open = Some((*view, *k));
                    }
                }
            }
        }
        passes
    }

    #[test]
    fn merged_passes_keep_order_targets_and_barrier_points() {
        let a = key(1, 0);
        let b = key(2, 0);
        let a_mip = key(1, 1);
        // views 10/11 are two descriptors of target a, 12 is a different
        // image, 13 is a smaller mip of a; None is a sync/copy/write command.
        let stream = [
            Some((10, a)), Some((11, a)), Some((10, a)), Some((12, b)), Some((13, a_mip)),
            Some((11, a)), None, Some((11, a)), Some((10, a)), Some((12, b)), Some((12, b)),
        ];
        let old = group(&stream, false);
        let new = group(&stream, true);
        let flat = |p: &Vec<Vec<usize>>| p.iter().flatten().copied().collect::<Vec<_>>();
        // same draws, same order
        assert_eq!(flat(&old), flat(&new));
        // every draw renders into the same target as before
        let target = |i: usize| stream[i].unwrap().1;
        for pass in &new {
            assert!(pass.iter().all(|&i| target(i) == target(pass[0])));
        }
        // every barrier point (non-draw command) still ends a pass
        let starts = |p: &Vec<Vec<usize>>| p.iter().map(|x| x[0]).collect::<Vec<_>>();
        assert!(starts(&new).contains(&7));
        // and a pass never spans a non-draw command
        for pass in &new {
            assert!(pass.windows(2).all(|w| w[1] == w[0] + 1));
        }
        // new passes are unions of old passes, never splits of them
        for p in &old {
            assert!(new.iter().any(|n| p.iter().all(|i| n.contains(i))));
        }
        assert_eq!(old.len(), 9);
        assert_eq!(new.len(), 6);
    }

    #[test]
    fn any_target_field_difference_keeps_passes_apart() {
        let base = key(1, 0);
        let mut variants = vec![key(2, 0), key(1, 1)];
        let mut v = base; v.resource += 1; variants.push(v);
        let mut v = base; v.format = vk::Format::R8G8B8A8_UNORM; variants.push(v);
        let mut v = base; v.read_only = 1; variants.push(v);
        let mut v = base; v.layers = (1, 1); variants.push(v);
        let mut v = base; v.aspect = vk::ImageAspectFlags::DEPTH; variants.push(v);
        for k in variants {
            assert_ne!(base, k);
            assert_eq!(group(&[Some((10, base)), Some((11, k))], true).len(), 2);
        }
        assert_eq!(group(&[Some((10, base)), Some((11, base))], true).len(), 1);
    }
}

/// Counts why consecutive native draws start a new rendering scope.
/// OLDWOLF_PASS_STATS=1 prints one line per 4096 passes.
pub(in crate::direct) mod pass_stats {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::OnceLock;

    const REASONS: [&str; 17] = [
        "storage_first", "sync", "write", "wait", "dispatch", "clear", "copy", "other",
        "storage", "staging", "mesh_indirect", "mesh_kind", "extent", "batch", "indirect_mesh",
        "target_alias", "target",
    ];
    static COUNTS: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];
    static PASSES: AtomicU64 = AtomicU64::new(0);
    static DRAWS: AtomicU64 = AtomicU64::new(0);
    static SINGLE: AtomicU64 = AtomicU64::new(0);

    pub(in crate::direct) fn merge_on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("OLDWOLF_PASS_MERGE").is_none_or(|v| v != "0"))
    }

    fn stats_on() -> bool {
        crate::live::on(crate::live::Id::PassStats)
    }

    pub(in crate::direct) fn split(reason: &'static str) {
        if !stats_on() && !crate::direct::core2::recording() {
            return;
        }
        if let Some(i) = REASONS.iter().position(|r| *r == reason) {
            COUNTS[i].fetch_add(1, Relaxed);
        }
    }

    /// Passes, draws, passes of one draw, then the reasons.
    pub(in crate::direct) fn counts() -> Vec<u64> {
        [&PASSES, &DRAWS, &SINGLE].into_iter().chain(&COUNTS).map(|c| c.load(Relaxed)).collect()
    }

    pub(in crate::direct) const NAMES: [&str; 17] = REASONS;

    pub(in crate::direct) fn pass(draws: usize) {
        let logged = stats_on();
        if !logged && !crate::direct::core2::recording() {
            return;
        }
        DRAWS.fetch_add(draws as u64, Relaxed);
        if draws == 1 {
            SINGLE.fetch_add(1, Relaxed);
        }
        let n = PASSES.fetch_add(1, Relaxed) + 1;
        if logged && n % 4096 == 0 {
            let mut line = format!(
                "oldwolf pass split | passes={n} draws={} single={} merge={}",
                DRAWS.load(Relaxed), SINGLE.load(Relaxed), merge_on() as u8
            );
            for (r, c) in REASONS.iter().zip(&COUNTS) {
                line.push_str(&format!(" {r}={}", c.load(Relaxed)));
            }
            eprintln!("{line}");
        }
    }
}

#[cfg(test)]
mod clean_key_tests {
    use super::*;

    /// `KEY_CLEAN`: leftovers of the title make no other key, what is drawn
    /// with does.
    #[test]
    fn leftovers_make_no_other_key() {
        let code = [7u8; 16];
        let state = |junk: u32, change: &dyn Fn(&mut [u32; 82], &mut [u32; 13])| {
            // Two targets, blending of its own for each: the other six are junk.
            let mut blend = [junk; 82];
            blend[..2].copy_from_slice(&[0, 1]);
            blend[2..12].copy_from_slice(&[1, 0, 5, 6, 1, 2, 1, 1, 4, 7 | junk << 8]);
            blend[12..22].copy_from_slice(&[0, 0, junk, junk, junk, junk, junk, junk, junk, 15 | junk << 8]);
            let mut depth = [1, 1, 7, 1, 0x4fff | junk << 16, 1, 1, 3, 8, 1, 1, 3, 8];
            change(&mut blend, &mut depth);
            let mut stream = Vec::new();
            let mut part = |tag: u32, words: &[u32], size: usize| {
                let from = stream.len();
                stream.extend(tag.to_le_bytes());
                stream.extend(words.iter().flat_map(|w| w.to_le_bytes()));
                stream.resize(from + size, 0u8);
            };
            let at = code.as_ptr().expose_provenance() as u64;
            part(1, &[0, at as u32, (at >> 32) as u32, code.len() as u32], 24);
            part(8, &blend, 336);
            part(11, &depth, 56);
            part(15, &[28, 28, 0, 0, 0, 0, 0, 0, 2], 40);
            let mut desc = parse(&stream).unwrap().unwrap();
            let raw = key(&desc);
            clean(&mut desc);
            (raw, key(&desc))
        };
        let same = |_: &mut [u32; 82], _: &mut [u32; 13]| {};
        let (a, b) = (state(0x1234_5678, &same), state(0x9abc_def1, &same));
        assert_ne!(a.0, b.0);
        assert_eq!(a.1, b.1);
        let other: [&dyn Fn(&mut [u32; 82], &mut [u32; 13]); 5] = [
            &|blend, _| blend[2 + 2] = 2,
            &|blend, _| blend[2 + 9] = 3,
            &|blend, _| blend[12 + 9] = 1,
            &|blend, _| blend[12] = 1,
            &|_, depth| depth[4] = 0x7f80,
        ];
        for (at, change) in other.into_iter().enumerate() {
            assert_ne!(state(1, change).1, a.1, "change {at}");
        }
    }

    /// `GROUP_DRAWS=3`: the grass of the title tests bit 7 and writes the others.
    #[test]
    fn a_stencil_test_of_other_bits_has_no_order() {
        let face = |read, write| {
            vk::StencilOpState::default()
                .fail_op(vk::StencilOp::KEEP)
                .pass_op(vk::StencilOp::REPLACE)
                .compare_op(vk::CompareOp::NOT_EQUAL)
                .compare_mask(read)
                .write_mask(write)
        };
        assert!(tests_what_stays(&face(0x80, 0x7f)));
        assert!(!tests_what_stays(&face(0x80, 0xff)));
        assert!(!tests_what_stays(&face(0x80, 0x7f).fail_op(vk::StencilOp::ZERO)));
    }
}

#[cfg(test)]
mod emit_cache_tests {
    use super::*;
    use ash::vk::Handle;

    /// One draw's per-draw values, as `NativeDraw::emit` records them.
    #[derive(Clone)]
    struct Draw {
        pipeline: u64,
        dyn_bounds: bool,
        foreign: bool,
        push: Vec<u32>,
        viewport: vk::Viewport,
        scissor: vk::Rect2D,
        topology: vk::PrimitiveTopology,
        bounds: [f32; 2],
        blend: [f32; 4],
        stencil: u32,
        vertices: Vec<(u32, u64, u64)>,
        index: Option<(u64, u64)>,
    }

    /// What the GPU sees bound when a draw runs: the values last recorded,
    /// minus those a pipeline bind or a mesh draw makes undefined.
    #[derive(Clone, Debug, PartialEq, Default)]
    struct Seen {
        push: Option<Vec<u32>>,
        viewport: Option<[u32; 6]>,
        scissor: Option<(i32, i32, u32, u32)>,
        topology: Option<i32>,
        bounds: Option<[u32; 2]>,
        blend: Option<[u32; 4]>,
        stencil: Option<u32>,
        vertices: Vec<(u32, u64, u64)>,
        index: Option<(u64, u64)>,
    }

    /// Replays `draws` as the emit code does and returns the state at each
    /// draw plus the number of state commands recorded.
    fn run(draws: &[Draw], on: bool) -> (Vec<Seen>, usize) {
        let mut cache = EmitCache::with(on);
        let mut gpu = Seen::default();
        let mut bound = 0;
        let mut commands = 0;
        let mut out = Vec::new();
        for draw in draws {
            if bound != draw.pipeline {
                bound = draw.pipeline;
                cache.pipeline_changed();
                gpu.bounds = None;
                gpu.vertices.clear();
            }
            let layout = vk::PipelineLayout::from_raw(7);
            if cache.push(layout, &draw.push) { gpu.push = Some(draw.push.clone()); commands += 1; }
            if cache.viewport(&draw.viewport) {
                let v = draw.viewport;
                gpu.viewport = Some([v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits));
                commands += 1;
            }
            if cache.scissor(draw.scissor) {
                let s = draw.scissor;
                gpu.scissor = Some((s.offset.x, s.offset.y, s.extent.width, s.extent.height));
                commands += 1;
            }
            if cache.topology(draw.topology) { gpu.topology = Some(draw.topology.as_raw()); commands += 1; }
            if draw.dyn_bounds && cache.depth_bounds(draw.bounds) { gpu.bounds = Some(draw.bounds.map(f32::to_bits)); commands += 1; }
            if cache.blend(draw.blend) { gpu.blend = Some(draw.blend.map(f32::to_bits)); commands += 1; }
            if cache.stencil_ref(draw.stencil) { gpu.stencil = Some(draw.stencil); commands += 1; }
            for &(slot, buffer, offset) in &draw.vertices {
                if cache.vertex(slot, vk::Buffer::from_raw(buffer), offset, 64, 16) {
                    gpu.vertices.retain(|e| e.0 != slot);
                    gpu.vertices.push((slot, buffer, offset));
                    gpu.vertices.sort_unstable();
                    commands += 1;
                }
            }
            if let Some((buffer, offset)) = draw.index
                && cache.index(vk::Buffer::from_raw(buffer), offset, vk::IndexType::UINT32)
            {
                gpu.index = Some((buffer, offset));
                commands += 1;
            }
            out.push(gpu.clone());
            if draw.foreign {
                cache.foreign_binds();
                gpu.push = Some(vec![0xdead]);
                gpu.index = Some((0xbeef, 0));
            }
        }
        (out, commands)
    }

    #[test]
    fn cached_emit_leaves_every_draw_with_the_same_state() {
        let base = Draw {
            pipeline: 1,
            dyn_bounds: true,
            foreign: false,
            push: vec![1, 2, 3],
            viewport: vk::Viewport { x: 0.0, y: 720.0, width: 1280.0, height: -720.0, min_depth: 0.0, max_depth: 1.0 },
            scissor: vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 1280, height: 720 } },
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            bounds: [0.0, 1.0],
            blend: [1.0; 4],
            stencil: 0,
            vertices: vec![(0, 10, 0), (1, 11, 64)],
            index: Some((20, 0)),
        };
        let mut draws = vec![base.clone(), base.clone()];
        let mut d = base.clone();
        d.pipeline = 2;
        d.dyn_bounds = false;
        draws.push(d.clone());
        d.pipeline = 1;
        d.dyn_bounds = true;
        draws.push(d.clone());
        d.foreign = true;
        draws.push(d.clone());
        d.foreign = false;
        draws.push(d.clone());
        d.push = vec![1, 2, 4];
        d.viewport.max_depth = -0.0;
        d.stencil = 3;
        d.vertices[1].2 = 128;
        d.index = Some((20, 4));
        draws.push(d.clone());
        d.blend = [f32::NAN; 4];
        draws.push(d.clone());
        draws.push(d.clone());
        let (old, old_commands) = run(&draws, false);
        let (new, new_commands) = run(&draws, true);
        assert_eq!(old, new);
        assert!(new_commands < old_commands, "{new_commands} vs {old_commands}");
        // The second draw of an unchanged run records nothing.
        let (_, one) = run(&draws[..1], true);
        let (_, two) = run(&draws[..2], true);
        assert_eq!(one, two);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct::bindless::{self, Prepared};
    use crate::direct::graphics::precompile::RecordedGraphicsPso;

    #[test]
    fn eds3_deduplicates_state_variants_and_compiles_on_gpu() {
        let gpu = Gpu::open().expect("open RX 580");
        assert!(eds_enabled(&gpu), "RX 580 should support EDS 1/2/3");
        let (set_layout, layout, _, _, _) =
            bindless::create_layout(&gpu, bindless::CANONICAL_VIEWS).expect("layout");
        // Use the built-in mesh probe VS/PS SPIR-V (entry points renamed to "main" or compiled via present_probe).
        let spv_words = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let rename_entry = |words: &mut Vec<u32>| {
            let mut at = 5;
            while at < words.len() {
                let (n, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
                if n == 0 {
                    break;
                }
                if op == 15 && n >= 4 {
                    // Replace entry name string with "main\0" (2 words -> 1 word if padded)
                    let mut out = Vec::with_capacity(words.len());
                    out.extend_from_slice(&words[..at]);
                    let interface_start = {
                        let mut k = at + 3;
                        while k < at + n {
                            let w = words[k];
                            k += 1;
                            if (w & 0xff) == 0 || (w & 0xff00) == 0 || (w & 0xff0000) == 0 || (w & 0xff000000) == 0 {
                                break;
                            }
                        }
                        k
                    };
                    let iface = &words[interface_start..at + n];
                    let new_len = 3 + 2 + iface.len();
                    out.push(((new_len as u32) << 16) | 15);
                    out.push(words[at + 1]);
                    out.push(words[at + 2]);
                    out.push(u32::from_le_bytes(*b"main"));
                    out.push(0);
                    out.extend_from_slice(iface);
                    out.extend_from_slice(&words[at + n..]);
                    *words = out;
                    return;
                }
                at += n;
            }
        };
        let mut vs_words = spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_present_probe.vs.spv")));
        let mut ps_words = spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_present_probe.ps.spv")));
        rename_entry(&mut vs_words);
        rename_entry(&mut ps_words);
        let mk_prep = |words: Vec<u32>, stage: u32| -> Arc<Prepared> {
            let word_count = words.len();
            Arc::new(Prepared {
                buffer_effects: std::sync::OnceLock::new(),
                words,
                word_count,
                threads: [1, 1, 1],
                cache_path: None,
                push: Vec::new(),
                push_dwords: 0,
                table_uses: Vec::new(),
                dynamic_tables: false,
                stage,
                push_base: 0,
                io_vars: Vec::new(),
                attributes: Vec::new(),
                colors: 1,
                writes_depth: false,
                samplers: Vec::new(),
                mesh: None,
                mesh_replay: None,
            })
        };
        let vs_hash = [0x11u8; 32];
        let ps_hash = [0x22u8; 32];
        let vs = mk_prep(vs_words, 0);
        let ps = mk_prep(ps_words, 1);

        let mut blend_off = [0u32; 82];
        for rt in 0..8 {
            let at = 2 + rt * 10;
            blend_off[at + 2..at + 8].copy_from_slice(&[2, 1, 1, 2, 1, 1]);
            blend_off[at + 8] = 4;
            blend_off[at + 9] = 15;
        }
        let mut blend_on = blend_off;
        blend_on[2] = 1; // blend enable
        blend_on[4] = 5; // SRC_ALPHA
        blend_on[5] = 6; // INV_SRC_ALPHA

        let rec_a = RecordedGraphicsPso {
            full_key: [1u8; 32],
            mesh: false,
            rect: false,
            samples: 1,
            vs_hash,
            ps_hash: Some(ps_hash),
            colors: vec![28],
            dsv: 19,
            inputs: Vec::new(),
            vs_in_sig: Vec::new(),
            vs_out_sig: Vec::new(),
            ps_in_sig: Vec::new(),
            blend: blend_off,
            sample_mask: u32::MAX,
            raster: [3, 3, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            depth: [1, 1, 2, 0, 0xffff, 1, 1, 1, 8, 1, 1, 1, 8],
            depth_bounds: false,
        };
        let mut rec_b = rec_a.clone();
        rec_b.full_key = [2u8; 32];
        rec_b.blend = blend_on;
        rec_b.raster = [2, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0]; // wireframe, cull none, ccw, bias
        rec_b.depth = [1, 0, 4, 1, 0xffff, 1, 1, 1, 8, 1, 1, 1, 8]; // depth write off, stencil on
        rec_b.sample_mask = 0x1;

        let (k_a_static, _) =
            build_recipe_from_recorded(&gpu, layout, &rec_a, vs.clone(), Some(ps.clone()), false)
                .expect("static a");
        let (k_b_static, _) =
            build_recipe_from_recorded(&gpu, layout, &rec_b, vs.clone(), Some(ps.clone()), false)
                .expect("static b");
        assert_ne!(k_a_static, k_b_static, "without EDS keys must differ");

        let (k_a_eds, recipe_a) =
            build_recipe_from_recorded(&gpu, layout, &rec_a, vs.clone(), Some(ps.clone()), true)
                .expect("eds a");
        let (k_b_eds, _) =
            build_recipe_from_recorded(&gpu, layout, &rec_b, vs, Some(ps), true).expect("eds b");
        assert_eq!(k_a_eds, k_b_eds, "with EDS 1/2/3 state variants must share one Vulkan pipeline");

        // Compile real EDS 1/2/3 pipeline on RX 580 and verify cache hit.
        let tmp = tempfile::tempdir().unwrap();
        let cache_path = tmp.path().join("eds3-test.vkpso");
        let cache = crate::pipeline_cache::SharedPipelineCache::open(gpu.clone(), cache_path.clone())
            .expect("cache");
        let (pipe_fast, _) = create_vk_graphics_pipeline(
            &gpu,
            &recipe_a,
            cache.handle(),
            vk::PipelineCreateFlags::DISABLE_OPTIMIZATION,
        )
        .expect("compile EDS3 fast graphics pipeline");
        unsafe { gpu.device.destroy_pipeline(pipe_fast, None) };
        let (pipe_opt, _) = create_vk_graphics_pipeline(
            &gpu,
            &recipe_a,
            cache.handle(),
            vk::PipelineCreateFlags::empty(),
        )
        .expect("compile EDS3 opt graphics pipeline");
        unsafe { gpu.device.destroy_pipeline(pipe_opt, None) };
        cache.save().expect("save");
        drop(cache);

        let cache2 =
            crate::pipeline_cache::SharedPipelineCache::open(gpu.clone(), cache_path).expect("reopen");
        let (pipe_warm, hit) = create_vk_graphics_pipeline(
            &gpu,
            &recipe_a,
            cache2.handle(),
            vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
        )
        .expect("EDS3 warm cache hit");
        assert!(hit, "expected application pipeline cache hit");
        unsafe {
            gpu.device.destroy_pipeline(pipe_warm, None);
            gpu.buffer_views.forget(&gpu.device, layout);
            gpu.device.destroy_pipeline_layout(layout, None);
            gpu.device.destroy_descriptor_set_layout(set_layout, None);
        }
        drop(cache2);
    }

    #[test]
    fn skip_pipeline_parser_and_matcher() {
        let rules = parse_skip_pipeline_rules(
            "a6a6702e5c2a8ba9,43fc2af1f70920f1; vs=df4b2c77,ps=*; *,823fea58; b7a81f5b,none",
        );
        assert!(match_skip_pipeline(
            &rules,
            "vs=a6a6702e5c2a8ba9 ps=43fc2af1f70920f1",
            true,
            false
        ));
        assert!(!match_skip_pipeline(
            &rules,
            "vs=a6a6702e5c2a8ba9 ps=0000000000000000",
            true,
            false
        ));
        assert!(match_skip_pipeline(
            &rules,
            "vs=df4b2c7798c14c90 ps=d9fcb8a4425fc59b",
            true,
            false
        ));
        assert!(match_skip_pipeline(
            &rules,
            "vs=090efc0cef5eb988 ps=823fea5847ec6d4d",
            true,
            false
        ));
        assert!(match_skip_pipeline(
            &rules,
            "vs=b7a81f5b96f4ca93 ps=none",
            false,
            true
        ));
        let replay_only = parse_skip_pipeline_rules("replay");
        assert!(match_skip_pipeline(
            &replay_only,
            "vs=1111111111111111 ps=2222222222222222",
            true,
            false
        ));
        assert!(!match_skip_pipeline(
            &replay_only,
            "vs=1111111111111111 ps=2222222222222222",
            false,
            true
        ));
        let mesh_only = parse_skip_pipeline_rules("mesh");
        assert!(match_skip_pipeline(
            &mesh_only,
            "vs=05393503e72397a3 ps=none",
            false,
            true
        ));
        assert!(!match_skip_pipeline(
            &mesh_only,
            "vs=05393503e72397a3 ps=none",
            true,
            false
        ));
        let both = parse_skip_pipeline_rules("mesh;replay");
        assert!(match_skip_pipeline(&both, "vs=1111 ps=2222", false, true));
        assert!(match_skip_pipeline(&both, "vs=1111 ps=2222", true, false));
        assert!(!match_skip_pipeline(&both, "vs=1111 ps=2222", false, false));
    }

    #[test]
    fn dual_src_blend_and_integer_rt_validation() {
        use super::super::precompile::RecordedGraphicsPso;
        let gpu = Gpu::open().expect("open RX 580");
        assert!(gpu.dual_src_blend, "RX 580 must enable dualSrcBlend");
        assert!(gpu.independent_blend, "RX 580 must enable independentBlend");
        assert!(!gpu.format_supports_blend(vk::Format::R8_UINT));
        assert!(gpu.format_supports_blend(vk::Format::R8G8B8A8_UNORM));

        // Minimal valid fragment SPIR-V with Output Location 0, Output Location 1,
        // and Input Location 1 (which must stay Location 1).
        let mut ps_words = vec![
            0x0723_0203, 0x0001_0300, 0, 20, 0,
            (2 << 16) | 17, 1, // OpCapability Shader
            (3 << 16) | 14, 0, 1, // OpMemoryModel Logical GLSL450
            (8 << 16) | 15, 4, 4, u32::from_le_bytes(*b"main"), 0, 10, 11, 12, // OpEntryPoint Fragment %4 "main" %10 %11 %12
            (3 << 16) | 16, 4, 7, // OpExecutionMode %4 OriginUpperLeft
            (4 << 16) | 71, 10, 30, 0, // OpDecorate %10 Location 0 (Output)
            (4 << 16) | 71, 11, 30, 1, // OpDecorate %11 Location 1 (Output -> Location 0, Index 1)
            (4 << 16) | 71, 12, 30, 1, // OpDecorate %12 Location 1 (Input -> unchanged)
            (2 << 16) | 19, 1, // %1 = OpTypeVoid
            (3 << 16) | 33, 2, 1, // %2 = OpTypeFunction %1
            (3 << 16) | 22, 5, 32, // %5 = OpTypeFloat 32
            (4 << 16) | 23, 6, 5, 4, // %6 = OpTypeVector %5 4
            (4 << 16) | 32, 7, 3, 6, // %7 = OpTypePointer Output %6
            (4 << 16) | 32, 8, 1, 6, // %8 = OpTypePointer Input %6
            (4 << 16) | 59, 7, 10, 3, // %10 = OpVariable %7 Output
            (4 << 16) | 59, 7, 11, 3, // %11 = OpVariable %7 Output
            (4 << 16) | 59, 8, 12, 1, // %12 = OpVariable %8 Input
            (5 << 16) | 54, 1, 4, 0, 2, // %4 = OpFunction %1 None %2
            (2 << 16) | 248, 13, // %13 = OpLabel
            (4 << 16) | 61, 6, 14, 12, // %14 = OpLoad %6 %12
            (3 << 16) | 62, 10, 14, // OpStore %10 %14
            (3 << 16) | 62, 11, 14, // OpStore %11 %14
            (1 << 16) | 253, // OpReturn
            (1 << 16) | 56, // OpFunctionEnd
        ];
        let mut patched = ps_words.clone();
        dual_src_output(&mut patched).expect("patch dual_src_output");
        // Verify %10 got Location 0 + Index 0, %11 got Location 0 + Index 1, %12 stayed Location 1.
        let mut decs = Vec::new();
        let mut at = 5;
        while at < patched.len() {
            let (n, op) = ((patched[at] >> 16) as usize, patched[at] & 0xffff);
            if op == 71 {
                decs.push((patched[at + 1], patched[at + 2], patched[at + 3]));
            }
            at += n;
        }
        assert!(decs.contains(&(10, 30, 0)) && decs.contains(&(10, 32, 0)));
        assert!(decs.contains(&(11, 30, 0)) && decs.contains(&(11, 32, 1)));
        assert!(decs.contains(&(12, 30, 1)) && !decs.contains(&(12, 32, 1)));
        // Idempotent on second call.
        let again = patched.clone();
        dual_src_output(&mut patched).expect("idempotent");
        assert_eq!(patched, again);

        // Compile a real dual-source graphics pipeline on RX 580 and verify integer RT blend disable.
        let set_layout = unsafe {
            gpu.device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default(), None)
                .unwrap()
        };
        let layout = unsafe {
            gpu.device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]),
                    None,
                )
                .unwrap()
        };
        let spv_words = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let mut vs_words = spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_present_probe.vs.spv")));
        // Rename VS entry point to "main" and drop %12 input requirement by using minimal VS/PS.
        let mut at = 5;
        while at < vs_words.len() {
            let (n, op) = ((vs_words[at] >> 16) as usize, vs_words[at] & 0xffff);
            if op == 15 {
                let mut name_end = at + 3;
                while name_end < at + n && vs_words[name_end].to_le_bytes().contains(&0) == false {
                    name_end += 1;
                }
                let iface = &vs_words[name_end + 1..at + n];
                let mut out = Vec::with_capacity(vs_words.len());
                out.extend_from_slice(&vs_words[..at]);
                out.push((((5 + iface.len()) as u32) << 16) | 15);
                out.push(vs_words[at + 1]);
                out.push(vs_words[at + 2]);
                out.push(u32::from_le_bytes(*b"main"));
                out.push(0);
                out.extend_from_slice(iface);
                out.extend_from_slice(&vs_words[at + n..]);
                vs_words = out;
                break;
            }
            at += n;
        }
        // Minimal dual-src PS without Input %12 so VS/PS interfaces match cleanly.
        ps_words = vec![
            0x0723_0203, 0x0001_0300, 0, 20, 0,
            (2 << 16) | 17, 1,
            (3 << 16) | 14, 0, 1,
            (7 << 16) | 15, 4, 4, u32::from_le_bytes(*b"main"), 0, 10, 11,
            (3 << 16) | 16, 4, 7,
            (4 << 16) | 71, 10, 30, 0,
            (4 << 16) | 71, 11, 30, 1,
            (2 << 16) | 19, 1,
            (3 << 16) | 33, 2, 1,
            (3 << 16) | 22, 5, 32,
            (4 << 16) | 23, 6, 5, 4,
            (4 << 16) | 32, 7, 3, 6,
            (4 << 16) | 43, 5, 15, 0x3f80_0000, // 1.0f
            (7 << 16) | 44, 6, 16, 15, 15, 15, 15, // vec4(1.0)
            (4 << 16) | 59, 7, 10, 3,
            (4 << 16) | 59, 7, 11, 3,
            (5 << 16) | 54, 1, 4, 0, 2,
            (2 << 16) | 248, 13,
            (3 << 16) | 62, 10, 16,
            (3 << 16) | 62, 11, 16,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ];
        let mk_prep = |words: Vec<u32>, stage: u32| -> Arc<Prepared> {
            let word_count = words.len();
            Arc::new(Prepared {
                buffer_effects: std::sync::OnceLock::new(),
                words,
                word_count,
                threads: [1, 1, 1],
                cache_path: None,
                push: Vec::new(),
                push_dwords: 0,
                table_uses: Vec::new(),
                dynamic_tables: false,
                stage,
                push_base: 0,
                io_vars: Vec::new(),
                attributes: Vec::new(),
                colors: 3,
                writes_depth: false,
                samplers: Vec::new(),
                mesh: None,
                mesh_replay: None,
            })
        };
        let vs = mk_prep(vs_words, 0);
        let ps = mk_prep(ps_words, 1);

        let mut blend_dual = [0u32; 82];
        for rt in 0..8 {
            let at = 2 + rt * 10;
            blend_dual[at + 2..at + 8].copy_from_slice(&[2, 1, 1, 2, 1, 1]);
            blend_dual[at + 8] = 4;
            blend_dual[at + 9] = 15;
        }
        blend_dual[2] = 1; // BlendEnable
        blend_dual[4] = 2; // ONE
        blend_dual[5] = 16; // SRC1_COLOR
        blend_dual[7] = 2; // ONE
        blend_dual[8] = 18; // SRC1_ALPHA

        let mut rec_dual = RecordedGraphicsPso {
            full_key: [7u8; 32],
            mesh: false,
            rect: false,
            samples: 1,
            vs_hash: [0x33u8; 32],
            ps_hash: Some([0x44u8; 32]),
            colors: vec![28], // DXGI_FORMAT_R8G8B8A8_UNORM
            dsv: 0,
            inputs: Vec::new(),
            vs_in_sig: Vec::new(),
            vs_out_sig: Vec::new(),
            ps_in_sig: Vec::new(),
            blend: blend_dual,
            sample_mask: u32::MAX,
            raster: [3, 3, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            depth: [0, 0, 2, 0, 0xffff, 1, 1, 1, 8, 1, 1, 1, 8],
            depth_bounds: false,
        };
        let mut rec_normal = rec_dual.clone();
        rec_normal.full_key = [8u8; 32];
        rec_normal.blend[2] = 0;

        let (k_dual, recipe_dual) =
            build_recipe_from_recorded(&gpu, layout, &rec_dual, vs.clone(), Some(ps.clone()), true)
                .expect("dual-src recipe");
        let (k_norm, recipe_norm) =
            build_recipe_from_recorded(&gpu, layout, &rec_normal, vs.clone(), Some(ps.clone()), true)
                .expect("normal recipe");
        assert!(recipe_dual.dual_src);
        assert!(!recipe_norm.dual_src);
        assert_ne!(k_dual, k_norm, "dual-src PSO must not collide with EDS3 non-dual-src PSO");

        let (pipe_dual, _) = create_vk_graphics_pipeline(
            &gpu,
            &recipe_dual,
            vk::PipelineCache::null(),
            vk::PipelineCreateFlags::empty(),
        )
        .expect("compile dual-src Vulkan graphics pipeline on RX 580");
        unsafe { gpu.device.destroy_pipeline(pipe_dual, None) };

        // Integer RT (DXGI_FORMAT_R8_UINT = 62) with BlendEnable=1 (via non-independent RT0)
        // must force blend_enable=false on the integer attachment.
        let mut blend_int = blend_dual;
        blend_int[1] = 0; // IndependentBlendEnable = FALSE
        blend_int[2] = 1; // BlendEnable = TRUE
        blend_int[4] = 5; // SRC_ALPHA
        blend_int[5] = 6; // INV_SRC_ALPHA
        blend_int[7] = 2; // ONE
        blend_int[8] = 1; // ZERO
        rec_dual.colors = vec![28, 28, 62]; // R8G8B8A8_UNORM, R8G8B8A8_UNORM, R8_UINT
        rec_dual.blend = blend_int;
        let built_int = build_recipe_core(&gpu, layout, &rec_dual, vs, Some(ps), true)
            .expect("integer RT recipe");
        assert_eq!(built_int.recipe.blend[0].blend_enable, vk::TRUE);
        assert_eq!(built_int.recipe.blend[1].blend_enable, vk::TRUE);
        assert_eq!(built_int.recipe.blend[2].blend_enable, vk::FALSE);
        let ds = built_int.dyn_state.expect("eds dyn_state");
        assert_eq!(ds.color_blend_enables, vec![vk::TRUE, vk::TRUE, vk::FALSE]);

        unsafe {
            gpu.buffer_views.forget(&gpu.device, layout);
            gpu.device.destroy_pipeline_layout(layout, None);
            gpu.device.destroy_descriptor_set_layout(set_layout, None);
        }
    }

    #[test]
    fn polaris_eds3_alpha_blend_produces_smooth_target() {
        let gpu = Gpu::open().expect("RX 580 Vulkan device");
        let d = &gpu.device;
        let set_layout = unsafe {
            d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default(), None)
        }
        .expect("empty set layout");
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]),
                None,
            )
        }
        .expect("empty pipeline layout");

        // Fullscreen triangle VS (from present_draw_vs) renamed to "main".
        let mut vs_words = ash::util::read_spv(&mut std::io::Cursor::new(include_bytes!(
            concat!(env!("OUT_DIR"), "/oldwolf_present_draw.vs.spv")
        )))
        .expect("read present_draw vs spv");
        let mut at = 5;
        while at < vs_words.len() {
            let n = (vs_words[at] >> 16) as usize;
            if vs_words[at] & 0xffff == 15 {
                let mut name_end = at + 3;
                while name_end < at + n && vs_words[name_end].to_le_bytes().contains(&0) == false {
                    name_end += 1;
                }
                let iface = &vs_words[name_end + 1..at + n];
                let mut out = Vec::with_capacity(vs_words.len());
                out.extend_from_slice(&vs_words[..at]);
                out.push((((5 + iface.len()) as u32) << 16) | 15);
                out.push(vs_words[at + 1]);
                out.push(vs_words[at + 2]);
                out.push(u32::from_le_bytes(*b"main"));
                out.push(0);
                out.extend_from_slice(iface);
                out.extend_from_slice(&vs_words[at + n..]);
                vs_words = out;
                break;
            }
            at += n;
        }
        // Minimal PS outputting vec4(1.0, 0.0, 0.0, 0.5) to Location 0.
        let ps_words = vec![
            0x0723_0203, 0x0001_0300, 0, 20, 0,
            (2 << 16) | 17, 1,
            (3 << 16) | 14, 0, 1,
            (6 << 16) | 15, 4, 4, u32::from_le_bytes(*b"main"), 0, 10,
            (3 << 16) | 16, 4, 7,
            (4 << 16) | 71, 10, 30, 0,
            (2 << 16) | 19, 1,
            (3 << 16) | 33, 2, 1,
            (3 << 16) | 22, 5, 32,
            (4 << 16) | 23, 6, 5, 4,
            (4 << 16) | 32, 7, 3, 6,
            (4 << 16) | 43, 5, 14, 0x0000_0000, // 0.0f
            (4 << 16) | 43, 5, 15, 0x3f80_0000, // 1.0f
            (4 << 16) | 43, 5, 16, 0x3f00_0000, // 0.5f
            (7 << 16) | 44, 6, 17, 15, 14, 14, 16, // vec4(1.0, 0.0, 0.0, 0.5)
            (4 << 16) | 59, 7, 10, 3,
            (5 << 16) | 54, 1, 4, 0, 2,
            (2 << 16) | 248, 13,
            (3 << 16) | 62, 10, 17,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ];
        let mk_prep = |words: Vec<u32>, stage: u32| -> Arc<Prepared> {
            let word_count = words.len();
            Arc::new(Prepared {
                buffer_effects: std::sync::OnceLock::new(),
                words,
                word_count,
                threads: [1, 1, 1],
                cache_path: None,
                push: Vec::new(),
                push_dwords: 0,
                table_uses: Vec::new(),
                dynamic_tables: false,
                stage,
                push_base: 0,
                io_vars: Vec::new(),
                attributes: Vec::new(),
                colors: 1,
                writes_depth: false,
                samplers: Vec::new(),
                mesh: None,
                mesh_replay: None,
            })
        };
        let vs = mk_prep(vs_words, 0);
        let ps = mk_prep(ps_words, 1);

        let mut blend_alpha = [0u32; 82];
        for rt in 0..8 {
            let at = 2 + rt * 10;
            blend_alpha[at + 2..at + 8].copy_from_slice(&[2, 1, 1, 2, 1, 1]);
            blend_alpha[at + 8] = 4;
            blend_alpha[at + 9] = 15;
        }
        blend_alpha[0] = 0; // AlphaToCoverageEnable = FALSE
        blend_alpha[1] = 0; // IndependentBlendEnable = FALSE
        blend_alpha[2] = 1; // BlendEnable = TRUE
        blend_alpha[4] = 5; // SRC_ALPHA
        blend_alpha[5] = 6; // INV_SRC_ALPHA
        blend_alpha[6] = 1; // ADD
        blend_alpha[7] = 2; // ONE
        blend_alpha[8] = 6; // INV_SRC_ALPHA
        blend_alpha[9] = 1; // ADD
        blend_alpha[11] = 15; // RGBA

        let rec = RecordedGraphicsPso {
            full_key: [9u8; 32],
            mesh: false,
            rect: false,
            samples: 1,
            vs_hash: [0x55u8; 32],
            ps_hash: Some([0x66u8; 32]),
            colors: vec![87], // DXGI_FORMAT_B8G8R8A8_UNORM
            dsv: 0,
            inputs: Vec::new(),
            vs_in_sig: Vec::new(),
            vs_out_sig: Vec::new(),
            ps_in_sig: Vec::new(),
            blend: blend_alpha,
            sample_mask: u32::MAX,
            raster: [3, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0], // FILL, CULL_NONE
            depth: [0, 0, 2, 0, 0xffff, 1, 1, 1, 8, 1, 1, 1, 8],
            depth_bounds: false,
        };

        let img = crate::image::Image::new(
            &gpu,
            87,
            vk::ImageType::TYPE_2D,
            vk::Extent3D { width: 16, height: 16, depth: 1 },
            1,
            1,
            1, // ALLOW_RENDER_TARGET
        )
        .expect("create 16x16 BGRA8 target");
        let view = unsafe {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(img.format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .expect("create view");
        let readback = crate::memory::Buffer::new(&gpu, 16 * 16 * 4, crate::memory::Placement::Mapped)
            .expect("readback buffer");
        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                None,
            )
        }
        .expect("cmd pool");
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .expect("cmd")[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("fence");

        for &(eds, a2c) in &[(false, false), (true, false)] {
            let mut rec_case = rec.clone();
            rec_case.blend[0] = u32::from(a2c);
            let built = build_recipe_core(&gpu, layout, &rec_case, vs.clone(), Some(ps.clone()), eds)
                .expect("build recipe");
            let (pipe, _) = create_vk_graphics_pipeline(
                &gpu,
                &built.recipe,
                vk::PipelineCache::null(),
                vk::PipelineCreateFlags::empty(),
            )
            .expect("create pipeline");
            unsafe {
                d.reset_fences(&[fence]).unwrap();
                d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty()).unwrap();
                d.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
                let to_rt = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_READ)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(img.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_rt));
                let att = [vk::RenderingAttachmentInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue { float32: [0.0, 0.0, 1.0, 1.0] },
                    })];
                d.cmd_begin_rendering(
                    cmd,
                    &vk::RenderingInfo::default()
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D::default(),
                            extent: vk::Extent2D { width: 16, height: 16 },
                        })
                        .layer_count(1)
                        .color_attachments(&att),
                );
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                if let Some(dyn_s) = &built.dyn_state {
                    d.cmd_set_cull_mode(cmd, dyn_s.cull_mode);
                    d.cmd_set_front_face(cmd, dyn_s.front_face);
                    d.cmd_set_depth_bias_enable(cmd, dyn_s.depth_bias_enable);
                    d.cmd_set_depth_bias(cmd, dyn_s.depth_bias_constant, dyn_s.depth_bias_clamp, dyn_s.depth_bias_slope);
                    d.cmd_set_depth_test_enable(cmd, dyn_s.depth_test_enable);
                    d.cmd_set_depth_write_enable(cmd, dyn_s.depth_write_enable);
                    d.cmd_set_depth_compare_op(cmd, dyn_s.depth_compare_op);
                    if gpu.depth_bounds {
                        d.cmd_set_depth_bounds_test_enable(cmd, dyn_s.depth_bounds_test_enable);
                        d.cmd_set_depth_bounds(cmd, 0.0, 1.0);
                    }
                    d.cmd_set_stencil_test_enable(cmd, dyn_s.stencil_test_enable);
                    d.cmd_set_stencil_op(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::CompareOp::ALWAYS);
                    d.cmd_set_stencil_compare_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0xff);
                    d.cmd_set_stencil_write_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0xff);
                    if let Some(eds3) = &gpu.eds3 {
                        let caps = gpu.eds3_caps;
                        if caps.polygon_mode {
                            eds3.cmd_set_polygon_mode(cmd, dyn_s.polygon_mode);
                        }
                        if caps.sample_mask {
                            eds3.cmd_set_sample_mask(cmd, vk::SampleCountFlags::TYPE_1, &[dyn_s.sample_mask]);
                        }
                        if caps.alpha_to_coverage {
                            eds3.cmd_set_alpha_to_coverage_enable(cmd, dyn_s.alpha_to_coverage);
                        }
                        if caps.blend_full() {
                            eds3.cmd_set_color_blend_enable(cmd, 0, &dyn_s.color_blend_enables);
                            eds3.cmd_set_color_blend_equation(cmd, 0, &dyn_s.color_blend_equations);
                            eds3.cmd_set_color_write_mask(cmd, 0, &dyn_s.color_write_masks);
                        }
                    }
                }
                d.cmd_set_viewport(cmd, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 }]);
                d.cmd_set_scissor(cmd, 0, &[vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 16, height: 16 } }]);
                d.cmd_set_primitive_topology(cmd, vk::PrimitiveTopology::TRIANGLE_LIST);
                d.cmd_set_blend_constants(cmd, &[1.0; 4]);
                d.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
                d.cmd_draw(cmd, 3, 1, 0, 0);
                d.cmd_end_rendering(cmd);
                let to_copy = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(img.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_copy));
                d.cmd_copy_image_to_buffer(
                    cmd,
                    img.image,
                    vk::ImageLayout::GENERAL,
                    readback.handle,
                    &[vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D { width: 16, height: 16, depth: 1 })],
                );
                let to_host = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_host));
                d.end_command_buffer(cmd).unwrap();
                let cinfo = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cinfo)], fence).unwrap();
                d.wait_for_fences(&[fence], true, u64::MAX).unwrap();
                let pixels = std::slice::from_raw_parts(readback.mapping().unwrap().as_ptr().cast::<[u8; 4]>(), 256);
                let unique = pixels.iter().collect::<std::collections::HashSet<_>>().len();
                assert_eq!(unique, 1, "eds={eds} a2c={a2c} must blend smoothly without 2x2 pattern");
                assert_eq!(pixels[0], [128, 0, 128, 255], "eds={eds} a2c={a2c} BGRA blend mismatch");
                d.destroy_pipeline(pipe, None);
            }
        }
        unsafe {
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            d.destroy_image_view(view, None);
            gpu.buffer_views.forget(d, layout);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_descriptor_set_layout(set_layout, None);
        }
        // Test multi-draw state transitions on the same EDS3 pipeline (mask=0/blend=0 -> blend=1,
        // and a2c=true -> a2c=false) on R8G8B8A8_UNORM.
        let img28 = crate::image::Image::new(
            &gpu,
            28,
            vk::ImageType::TYPE_2D,
            vk::Extent3D { width: 64, height: 64, depth: 1 },
            1,
            1,
            1,
        )
        .expect("64x64 RGBA8");
        let view28 = unsafe {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img28.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(img28.format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .unwrap();
        let rb28 = crate::memory::Buffer::new(&gpu, 64 * 64 * 4, crate::memory::Placement::Mapped).unwrap();
        let mut rec28 = rec.clone();
        rec28.colors = vec![28];
        let built28 = build_recipe_core(&gpu, layout, &rec28, vs.clone(), Some(ps.clone()), true).unwrap();
        let (pipe28, _) = create_vk_graphics_pipeline(
            &gpu,
            &built28.recipe,
            vk::PipelineCache::null(),
            vk::PipelineCreateFlags::empty(),
        )
        .unwrap();
        let pool2 = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                None,
            )
        }
        .unwrap();
        let cmd2 = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool2)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];
        let fence2 = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        for &(label, first_a2c, first_blend, first_mask) in &[
            ("mask0_then_blend", false, false, vk::ColorComponentFlags::empty()),
            ("opaque_then_blend", false, false, vk::ColorComponentFlags::RGBA),
            ("a2c_true_then_false", true, true, vk::ColorComponentFlags::RGBA),
        ] {
            unsafe {
                d.reset_fences(&[fence2]).unwrap();
                d.reset_command_pool(pool2, vk::CommandPoolResetFlags::empty()).unwrap();
                d.begin_command_buffer(cmd2, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
                let to_rt = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_READ)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(img28.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })];
                d.cmd_pipeline_barrier2(cmd2, &vk::DependencyInfo::default().image_memory_barriers(&to_rt));
                let att = [vk::RenderingAttachmentInfo::default()
                    .image_view(view28)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 1.0, 1.0] } })];
                d.cmd_begin_rendering(cmd2, &vk::RenderingInfo::default().layer_count(1).color_attachments(&att).render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 64, height: 64 } }));
                d.cmd_bind_pipeline(cmd2, vk::PipelineBindPoint::GRAPHICS, pipe28);
                let dyn_s = built28.dyn_state.as_ref().unwrap();
                let set_common = || {
                    d.cmd_set_cull_mode(cmd2, vk::CullModeFlags::NONE);
                    d.cmd_set_front_face(cmd2, vk::FrontFace::CLOCKWISE);
                    d.cmd_set_depth_bias_enable(cmd2, false);
                    d.cmd_set_depth_bias(cmd2, 0.0, 0.0, 0.0);
                    d.cmd_set_depth_test_enable(cmd2, false);
                    d.cmd_set_depth_write_enable(cmd2, false);
                    d.cmd_set_depth_compare_op(cmd2, vk::CompareOp::ALWAYS);
                    if gpu.depth_bounds { d.cmd_set_depth_bounds_test_enable(cmd2, false); d.cmd_set_depth_bounds(cmd2, 0.0, 1.0); }
                    d.cmd_set_stencil_test_enable(cmd2, false);
                    d.cmd_set_stencil_op(cmd2, vk::StencilFaceFlags::FRONT_AND_BACK, vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::CompareOp::ALWAYS);
                    d.cmd_set_stencil_compare_mask(cmd2, vk::StencilFaceFlags::FRONT_AND_BACK, 0xff);
                    d.cmd_set_stencil_write_mask(cmd2, vk::StencilFaceFlags::FRONT_AND_BACK, 0xff);
                    d.cmd_set_viewport(cmd2, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 }]);
                    d.cmd_set_scissor(cmd2, 0, &[vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 64, height: 64 } }]);
                    d.cmd_set_primitive_topology(cmd2, vk::PrimitiveTopology::TRIANGLE_LIST);
                    d.cmd_set_blend_constants(cmd2, &[1.0; 4]);
                    d.cmd_set_stencil_reference(cmd2, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
                };
                set_common();
                let eds3 = gpu.eds3.as_ref().unwrap();
                eds3.cmd_set_polygon_mode(cmd2, vk::PolygonMode::FILL);
                eds3.cmd_set_sample_mask(cmd2, vk::SampleCountFlags::TYPE_1, &[u32::MAX]);
                eds3.cmd_set_alpha_to_coverage_enable(cmd2, first_a2c);
                eds3.cmd_set_color_blend_enable(cmd2, 0, &[vk::Bool32::from(first_blend)]);
                eds3.cmd_set_color_blend_equation(cmd2, 0, &dyn_s.color_blend_equations);
                eds3.cmd_set_color_write_mask(cmd2, 0, &[first_mask]);
                // Draw 1 on top half only (scissor y=0..32)
                d.cmd_set_scissor(cmd2, 0, &[vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 64, height: 32 } }]);
                d.cmd_draw(cmd2, 3, 1, 0, 0);
                // Draw 2 on bottom half (scissor y=32..64) with normal alpha blend & a2c=false
                eds3.cmd_set_alpha_to_coverage_enable(cmd2, false);
                eds3.cmd_set_color_blend_enable(cmd2, 0, &[vk::TRUE]);
                eds3.cmd_set_color_blend_equation(cmd2, 0, &dyn_s.color_blend_equations);
                eds3.cmd_set_color_write_mask(cmd2, 0, &[vk::ColorComponentFlags::RGBA]);
                d.cmd_set_scissor(cmd2, 0, &[vk::Rect2D { offset: vk::Offset2D { x: 0, y: 32 }, extent: vk::Extent2D { width: 64, height: 32 } }]);
                d.cmd_draw(cmd2, 3, 1, 0, 0);
                d.cmd_end_rendering(cmd2);
                let to_copy = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(img28.image)
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 })];
                d.cmd_pipeline_barrier2(cmd2, &vk::DependencyInfo::default().image_memory_barriers(&to_copy));
                d.cmd_copy_image_to_buffer(cmd2, img28.image, vk::ImageLayout::GENERAL, rb28.handle, &[vk::BufferImageCopy::default().image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 }).image_extent(vk::Extent3D { width: 64, height: 64, depth: 1 })]);
                let to_host = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::COPY).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE).dst_stage_mask(vk::PipelineStageFlags2::HOST).dst_access_mask(vk::AccessFlags2::HOST_READ)];
                d.cmd_pipeline_barrier2(cmd2, &vk::DependencyInfo::default().memory_barriers(&to_host));
                d.end_command_buffer(cmd2).unwrap();
                let cinfo = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd2)];
                d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cinfo)], fence2).unwrap();
                d.wait_for_fences(&[fence2], true, u64::MAX).unwrap();
                let pixels = std::slice::from_raw_parts(rb28.mapping().unwrap().as_ptr().cast::<[u8; 4]>(), 64 * 64);
                let bottom = &pixels[32 * 64..];
                let unique = bottom.iter().collect::<std::collections::HashSet<_>>().len();
                assert_eq!(unique, 1, "multi {label} must blend smoothly without 2x2 pattern");
                assert_eq!(bottom[0], [128, 0, 128, 255], "multi {label} RGBA blend mismatch");
            }
        }
        unsafe {
            d.destroy_pipeline(pipe28, None);
            d.destroy_fence(fence2, None);
            d.destroy_command_pool(pool2, None);
            d.destroy_image_view(view28, None);
        }
    }
}

/// OLDWOLF_RECORD_LOG_KEYS=<file>: one 16-hex ps key per line (more hex or
/// words after it are ignored). The first draw of each listed ps logs every
/// table record it reads (stage, table, entry, root slot, handle words and
/// what they name: CBV address and size, buffer, image, null or none).
fn record_log_key(name: &str) -> Option<String> {
    static KEYS: OnceLock<Vec<String>> = OnceLock::new();
    let keys = KEYS.get_or_init(|| {
        let Some(path) = std::env::var_os("OLDWOLF_RECORD_LOG_KEYS") else {
            return Vec::new();
        };
        let keys = parse_record_log_keys(&std::fs::read_to_string(&path).unwrap_or_default());
        eprintln!("oldwolf record log keys | file={} keys={}", std::path::Path::new(&path).display(), keys.len());
        keys
    });
    if keys.is_empty() {
        return None;
    }
    let ps = name.split("ps=").nth(1)?.get(..16)?;
    keys.iter().find(|k| k.as_str() == ps).cloned()
}

fn parse_record_log_keys(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| line.split_whitespace().next())
        .filter(|k| k.len() >= 16 && k.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(|k| k[..16].to_ascii_lowercase())
        .collect()
}

fn record_log_first(key: &str) -> bool {
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.iter().any(|k| k == key) {
        return false;
    }
    seen.push(key.to_owned());
    true
}

#[cfg(test)]
mod record_log_tests {
    #[test]
    fn record_log_keys_parse() {
        let keys = super::parse_record_log_keys("# lighting\n1cd9bc634417a9817089a0f0f76fae91\n629743CA412296D4 256\nshort\n");
        assert_eq!(keys, ["1cd9bc634417a981", "629743ca412296d4"]);
    }

    #[test]
    fn black_diag_parses_keys_and_matches_shader_name() {
        assert!(super::parse_black_diag_keys("").is_empty());
        assert!(super::parse_black_diag_keys("0").is_empty());
        let keys = super::parse_black_diag_keys(
            "d4f7cbbbf181e452, ps=939CFEB940AB3530 ; short",
        );
        assert_eq!(keys, ["d4f7cbbbf181e452", "939cfeb940ab3530"]);
        assert_eq!(
            super::ps_key_of("vs=da22b2adfd4f76d3 ps=d4f7cbbbf181e452"),
            "d4f7cbbbf181e452"
        );
        assert_eq!(super::ps_key_of("vs=da22b2adfd4f76d3"), "none");
        let pts = super::black_diag_sample_points(ash::vk::Extent2D { width: 1280, height: 720 });
        assert_eq!(pts, [(640, 540), (960, 360), (640, 360), (320, 540)]);
    }

    #[test]
    fn tree_diag_parses_keys_and_unpacks_position() {
        assert!(super::parse_tree_diag_keys("").is_empty());
        assert!(super::parse_tree_diag_keys("0").is_empty());
        let keys = super::parse_tree_diag_keys(
            "fe660f2d6d57de76, vs=89A622617919C92A ; bad",
        );
        assert_eq!(keys, ["fe660f2d6d57de76", "89a622617919c92a"]);
        assert_eq!(
            super::vs_key_of("vs=fe660f2d6d57de76 ps=b0e293b1b8fa5a77"),
            "fe660f2d6d57de76"
        );
        // Packed vertex: x = 2 (v5>>8), y = 3 (v5[7:0] | v6[15:0]<<8), z = 4 (v6>>16)
        let v5 = (2u32 << 8) | 3u32;
        let v6 = 4u32 << 16;
        let pos = super::unpack_tree_pos(v5, v6, [10.0, 20.0, 30.0], [0.5, 0.25, 0.125], 0);
        assert_eq!(pos, [11.0, 20.75, 30.5]);
        let swz1 = super::unpack_tree_pos(v5, v6, [10.0, 20.0, 30.0], [0.5, 0.25, 0.125], 1);
        assert_eq!(swz1, [20.75, 30.5, 11.0]);
    }
}

/// `OLDWOLF_BLACK_DIAG=<ps1[,ps2,...]>` (default OFF): logs per-draw CBV `0x1b0`
/// data (at draw-record and segment-record time), GPU descriptor record words,
/// pipeline/dynamic state, and post-pass G-buffer pixel samples for named pixel
/// shaders, keyed by the preceding pipeline in the pass.
struct BlackDiag {
    ps_key: String,
    root_tables: [Option<u64>; 3],
    root_const: [Option<u32>; 2],
    cbv1_at: Option<u64>,
    cbv1_desc: String,
    cbv1_va: u64,
    cbv1_size: u32,
    rec_000: Option<[u32; 4]>,
    rec_1b0: Option<[u32; 4]>,
}

struct BlackDiagGate {
    /// The value of `BLACK_DIAG` that the counts are of.
    asked: i64,
    seen_pairs: std::collections::HashMap<(String, String), (u64, u32)>,
    total_draw_logs: u32,
    total_gbuf_samples: u32,
}

struct PendingBlackSample {
    frame: u64,
    ps: String,
    prev: String,
    extent: vk::Extent2D,
    points: [(u32, u32); 4],
    c0_fmt: vk::Format,
    c0_bpp: usize,
    c1_fmt: Option<vk::Format>,
    c1_bpp: usize,
    buffer: crate::memory::Buffer,
}

const BLACK_DIAG_SENTINEL_OFFSET: usize = 128;
const BLACK_DIAG_SENTINEL_DONE: u32 = 0x5A5A_5A5A;

static BLACK_DIAG_SAMPLES: OnceLock<Mutex<Vec<PendingBlackSample>>> = OnceLock::new();

fn parse_black_diag_keys(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "0" {
        return Vec::new();
    }
    trimmed
        .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .filter_map(|tok| {
            let s = tok.trim();
            let s = s.strip_prefix("ps=").or_else(|| s.strip_prefix("PS=")).unwrap_or(s);
            if s.len() >= 16 && s.as_bytes()[..16].iter().all(u8::is_ascii_hexdigit) {
                Some(s[..16].to_ascii_lowercase())
            } else {
                None
            }
        })
        .collect()
}

fn black_diag_keys() -> &'static [String] {
    static KEYS: OnceLock<Vec<String>> = OnceLock::new();
    KEYS.get_or_init(|| {
        let Some(raw) = std::env::var_os("OLDWOLF_BLACK_DIAG") else {
            return Vec::new();
        };
        let keys = parse_black_diag_keys(&raw.to_string_lossy());
        if !keys.is_empty() {
            eprintln!("oldwolf black diag | enabled ps={keys:?}");
        }
        keys
    })
}

fn black_diag_on() -> bool {
    !black_diag_keys().is_empty() && crate::live::int(crate::live::Id::BlackDiag) != 0
}

fn ps_key_of(name: &str) -> &str {
    name.split("ps=")
        .nth(1)
        .and_then(|s| s.get(..16))
        .unwrap_or("none")
}

fn black_diag_match(name: &str) -> Option<String> {
    if !black_diag_on() {
        return None;
    }
    let keys = black_diag_keys();
    let ps = ps_key_of(name);
    keys.iter().find(|k| k.as_str() == ps).cloned()
}

#[cfg(windows)]
fn read_guest_u32x4(va: u64) -> Option<[u32; 4]> {
    if va == 0 {
        return None;
    }
    crate::guest::core_memory::hot::own::settle(va, 16);
    let mut out = [0u32; 4];
    let mut got = 0usize;
    let ok = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            va as *const std::ffi::c_void,
            out.as_mut_ptr().cast::<std::ffi::c_void>(),
            std::mem::size_of::<[u32; 4]>(),
            &mut got,
        )
    };
    (ok != 0 && got == std::mem::size_of::<[u32; 4]>()).then_some(out)
}

#[cfg(not(windows))]
fn read_guest_u32x4(_va: u64) -> Option<[u32; 4]> {
    None
}

fn capture_black_diag(
    ps_key: &str,
    root: &super::super::root::Bound,
    views: &super::super::descriptors::Look<'_>,
) -> BlackDiag {
    let root_tables = [root.table_at(0), root.table_at(1), root.table_at(2)];
    let root_const = [root.word_at(4, 0), root.word_at(4, 1)];
    let cbv1_at = root_tables[2].map(|base| base.wrapping_add(32));
    let mut cbv1_desc = String::from("unbound");
    let mut cbv1_va = 0u64;
    let mut cbv1_size = 0u32;
    let mut rec_000 = None;
    let mut rec_1b0 = None;
    if let Some(at) = cbv1_at {
        cbv1_desc = views.describe(at);
        if let Some(super::super::descriptors::Slot::Constant { address, size }) = views.slot(at) {
            cbv1_va = address;
            cbv1_size = size;
            if size >= 0x10 {
                rec_000 = read_guest_u32x4(address);
            }
            if size >= 0x1c0 {
                rec_1b0 = read_guest_u32x4(address.wrapping_add(0x1b0));
            }
        }
    }
    BlackDiag {
        ps_key: ps_key.to_owned(),
        root_tables,
        root_const,
        cbv1_at,
        cbv1_desc,
        cbv1_va,
        cbv1_size,
        rec_000,
        rec_1b0,
    }
}

fn black_diag_sample_points(extent: vk::Extent2D) -> [(u32, u32); 4] {
    let w = extent.width.max(1);
    let h = extent.height.max(1);
    let cx = |num: u32, den: u32| (w * num / den).min(w - 1);
    let cy = |num: u32, den: u32| (h * num / den).min(h - 1);
    [
        (cx(1, 2), cy(3, 4)),
        (cx(3, 4), cy(1, 2)),
        (cx(1, 2), cy(1, 2)),
        (cx(1, 4), cy(3, 4)),
    ]
}

pub(in crate::direct) fn color_format_bpp(fmt: vk::Format) -> Option<usize> {
    use vk::Format as F;
    match fmt {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT => Some(1),
        F::R8G8_UNORM | F::R8G8_SNORM | F::R8G8_UINT | F::R8G8_SINT
        | F::R16_SFLOAT | F::R16_UNORM | F::R16_SNORM | F::R16_UINT | F::R16_SINT => Some(2),
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::R8G8B8A8_SNORM | F::R8G8B8A8_UINT | F::R8G8B8A8_SINT
        | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB
        | F::A2B10G10R10_UNORM_PACK32 | F::A2B10G10R10_UINT_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::R16G16_SFLOAT | F::R16G16_UNORM | F::R16G16_SNORM | F::R16G16_UINT | F::R16G16_SINT
        | F::R32_SFLOAT | F::R32_UINT | F::R32_SINT => Some(4),
        F::R16G16B16A16_SFLOAT | F::R16G16B16A16_UNORM | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_UINT | F::R16G16B16A16_SINT
        | F::R32G32_SFLOAT | F::R32G32_UINT | F::R32G32_SINT => Some(8),
        F::R32G32B32A32_SFLOAT | F::R32G32B32A32_UINT | F::R32G32B32A32_SINT => Some(16),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn log_black_diag_draw(
    device: &Device,
    frame: u64,
    draw: &NativeDraw,
    idx: usize,
    total: usize,
    chunk_idx: usize,
    prev_ps: &str,
    prev_pipe: u64,
) -> Option<(String, String)> {
    let info = draw.black_diag.as_deref()?;
    static GATE: OnceLock<Mutex<BlackDiagGate>> = OnceLock::new();
    let gate = GATE.get_or_init(|| {
        Mutex::new(BlackDiagGate {
            asked: 0,
            seen_pairs: std::collections::HashMap::new(),
            total_draw_logs: 0,
            total_gbuf_samples: 0,
        })
    });
    let (should_log, want_gbuf) = {
        let mut g = gate.lock().unwrap_or_else(|e| e.into_inner());
        let asked = crate::live::int(crate::live::Id::BlackDiag);
        if g.asked != asked {
            *g = BlackDiagGate { asked, seen_pairs: Default::default(), total_draw_logs: 0, total_gbuf_samples: 0 };
        }
        if g.total_draw_logs >= 64 {
            return None;
        }
        let key = (info.ps_key.clone(), prev_ps.to_owned());
        let entry = g.seen_pairs.entry(key).or_insert((u64::MAX, 0));
        let emit = entry.1 == 0 || (entry.1 < 4 && frame >= entry.0.saturating_add(30));
        if !emit {
            return None;
        }
        entry.0 = frame;
        entry.1 += 1;
        g.total_draw_logs += 1;
        let gbuf = if g.total_gbuf_samples < 32 {
            g.total_gbuf_samples += 1;
            true
        } else {
            false
        };
        (true, gbuf)
    };
    if !should_log {
        return None;
    }
    let sub_1b0 = (info.cbv1_size >= 0x1c0)
        .then(|| read_guest_u32x4(info.cbv1_va.wrapping_add(0x1b0)))
        .flatten();
    let rec_g = draw.push.get(19).copied().and_then(|base| base.checked_add(1));
    let rec_words = rec_g.and_then(|g| {
        let views = device.views.lock().unwrap_or_else(|e| e.into_inner());
        views.bindless.as_ref().and_then(|b| b.read_record_words(g))
    });
    let r = &draw.program.vk.recipe;
    let pipe = draw.program.current_pipeline().map_or(0, vk::Handle::as_raw);
    let (wm, be, db) = if let Some(ds) = &draw.program.dyn_state {
        (
            ds.color_write_masks.iter().map(|m| m.as_raw()).collect::<Vec<_>>(),
            ds.color_blend_enables.clone(),
            (ds.depth_bias_enable, ds.depth_bias_constant, ds.depth_bias_slope),
        )
    } else {
        (
            r.blend.iter().map(|b| b.color_write_mask.as_raw()).collect::<Vec<_>>(),
            r.blend.iter().map(|b| b.blend_enable).collect::<Vec<_>>(),
            (
                r.raster.depth_bias_enable != 0,
                r.raster.depth_bias_constant_factor,
                r.raster.depth_bias_slope_factor,
            ),
        )
    };
    eprintln!(
        "oldwolf black diag draw | frame={frame} ps={} prev={prev_ps} idx={idx}/{total} chunk={chunk_idx} pipe={pipe:#x} prev_pipe={prev_pipe:#x} eds={} ez={} wm={wm:?} be={be:?} db={db:?} push={:x?} rt={:x?} rc4={:x?} cbv1_at={:x?} cbv1_va={:#x} sz={:#x} rec_g={rec_g:?} rec={rec_words:x?} rec0={:x?} rec1b0={:x?} sub1b0={sub_1b0:x?} desc={}",
        info.ps_key,
        r.eds as u8,
        r.early_z as u8,
        &draw.push[..draw.push.len().min(24)],
        info.root_tables,
        info.root_const,
        info.cbv1_at,
        info.cbv1_va,
        info.cbv1_size,
        info.rec_000,
        info.rec_1b0,
        info.cbv1_desc,
    );
    want_gbuf.then(|| (info.ps_key.clone(), prev_ps.to_owned()))
}

unsafe fn record_black_diag_gbuf(
    device: &Device,
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    first: &NativeDraw,
    extent: vk::Extent2D,
    frame: u64,
    tag: (String, String),
) {
    let Some(c0) = first.colors.first() else {
        return;
    };
    if extent.width < 4 || extent.height < 4 {
        return;
    }
    let c0_fmt = c0.image().format;
    let Some(c0_bpp) = color_format_bpp(c0_fmt) else {
        return;
    };
    let c1 = first
        .colors
        .get(1)
        .and_then(|c| color_format_bpp(c.image().format).map(|bpp| (c, c.image().format, bpp)));
    let Ok(buffer) = crate::memory::Buffer::new(&device.gpu, 144, crate::memory::Placement::Mapped)
    else {
        return;
    };
    let Some(mapped) = buffer.mapping() else {
        return;
    };
    unsafe {
        std::ptr::write_bytes(mapped.as_ptr().cast::<u8>(), 0xEE, 144);
    }
    let points = black_diag_sample_points(extent);
    let mk_barrier = |att: &Attachment,
                      src_s: vk::PipelineStageFlags2,
                      src_a: vk::AccessFlags2,
                      dst_s: vk::PipelineStageFlags2,
                      dst_a: vk::AccessFlags2| {
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_s)
            .src_access_mask(src_a)
            .dst_stage_mask(dst_s)
            .dst_access_mask(dst_a)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(att.image().image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: att.range.base_mip_level,
                level_count: 1,
                base_array_layer: att.range.base_array_layer,
                layer_count: 1,
            })
    };
    let mut pre = Vec::with_capacity(2);
    pre.push(mk_barrier(
        c0,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_READ,
    ));
    if let Some((att1, _, _)) = c1 {
        pre.push(mk_barrier(
            att1,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        ));
    }
    unsafe {
        d.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&pre),
        );
    }
    let mk_regions = |att: &Attachment, base_off: u64| -> [vk::BufferImageCopy; 4] {
        std::array::from_fn(|i| {
            vk::BufferImageCopy::default()
                .buffer_offset(base_off + (i as u64) * 16)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: att.range.base_mip_level,
                    base_array_layer: att.range.base_array_layer,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D {
                    x: points[i].0 as i32,
                    y: points[i].1 as i32,
                    z: 0,
                })
                .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 })
        })
    };
    let r0 = mk_regions(c0, 0);
    unsafe {
        d.cmd_copy_image_to_buffer(
            cmd,
            c0.image().image,
            vk::ImageLayout::GENERAL,
            buffer.handle,
            &r0,
        );
    }
    if let Some((att1, _, _)) = c1 {
        let r1 = mk_regions(att1, 64);
        unsafe {
            d.cmd_copy_image_to_buffer(
                cmd,
                att1.image().image,
                vk::ImageLayout::GENERAL,
                buffer.handle,
                &r1,
            );
        }
    }
    unsafe {
        d.cmd_fill_buffer(
            cmd,
            buffer.handle,
            BLACK_DIAG_SENTINEL_OFFSET as u64,
            4,
            BLACK_DIAG_SENTINEL_DONE,
        );
    }
    let mut post_img = Vec::with_capacity(2);
    post_img.push(mk_barrier(
        c0,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_READ,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
            | vk::PipelineStageFlags2::FRAGMENT_SHADER
            | vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::COLOR_ATTACHMENT_READ
            | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
            | vk::AccessFlags2::SHADER_READ,
    ));
    if let Some((att1, _, _)) = c1 {
        post_img.push(mk_barrier(
            att1,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::COLOR_ATTACHMENT_READ
                | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags2::SHADER_READ,
        ));
    }
    let post_mem = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::CLEAR)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
        .dst_access_mask(vk::AccessFlags2::HOST_READ)];
    unsafe {
        d.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default()
                .image_memory_barriers(&post_img)
                .memory_barriers(&post_mem),
        );
    }
    let list = BLACK_DIAG_SAMPLES.get_or_init(|| Mutex::new(Vec::new()));
    list.lock().unwrap_or_else(|e| e.into_inner()).push(PendingBlackSample {
        frame,
        ps: tag.0,
        prev: tag.1,
        extent,
        points,
        c0_fmt,
        c0_bpp,
        c1_fmt: c1.map(|(_, f, _)| f),
        c1_bpp: c1.map_or(0, |(_, _, b)| b),
        buffer,
    });
}

fn fmt_sample_bytes(base: *const u8, bpp: usize) -> String {
    let mut out = String::with_capacity(bpp * 2);
    for i in 0..bpp.min(16) {
        let b = unsafe { base.add(i).read_volatile() };
        use std::fmt::Write;
        let _ = write!(out, "{b:02x}");
    }
    out
}

pub(in crate::direct) fn flush_black_diag_logs() {
    let Some(list) = BLACK_DIAG_SAMPLES.get() else {
        return;
    };
    let mut guard = list.lock().unwrap_or_else(|e| e.into_inner());
    let mut keep = Vec::new();
    for sample in guard.drain(..) {
        let Some(mapped) = sample.buffer.mapping() else {
            continue;
        };
        let ptr = mapped.as_ptr().cast::<u8>();
        let sentinel = unsafe {
            ptr.add(BLACK_DIAG_SENTINEL_OFFSET)
                .cast::<u32>()
                .read_volatile()
        };
        if sentinel != BLACK_DIAG_SENTINEL_DONE {
            keep.push(sample);
            continue;
        }
        let mut c0_s = String::new();
        for (i, (x, y)) in sample.points.iter().enumerate() {
            if i > 0 {
                c0_s.push(' ');
            }
            use std::fmt::Write;
            let _ = write!(
                c0_s,
                "({x},{y})={}",
                fmt_sample_bytes(unsafe { ptr.add(i * 16) }, sample.c0_bpp)
            );
        }
        let c1_part = if let Some(c1_fmt) = sample.c1_fmt {
            let mut c1_s = String::new();
            for (i, (x, y)) in sample.points.iter().enumerate() {
                if i > 0 {
                    c1_s.push(' ');
                }
                use std::fmt::Write;
                let _ = write!(
                    c1_s,
                    "({x},{y})={}",
                    fmt_sample_bytes(unsafe { ptr.add(64 + i * 16) }, sample.c1_bpp)
                );
            }
            format!(" c1_fmt={c1_fmt:?} c1=[{c1_s}]")
        } else {
            String::new()
        };
        eprintln!(
            "oldwolf black diag gbuf | frame={} ps={} prev={} size={}x{} c0_fmt={:?} c0=[{c0_s}]{c1_part}",
            sample.frame,
            sample.ps,
            sample.prev,
            sample.extent.width,
            sample.extent.height,
            sample.c0_fmt,
        );
    }
    *guard = keep;
}

/// `OLDWOLF_TREE_DIAG=<vs1[,vs2,...]>` + live switch `TREE_DIAG` (default OFF):
/// for named skinned mesh vertex shaders, logs per-draw Copies bits (`push[0]`),
/// Root0+0xac0 copy count, instance ID + Root1+0x140 visibility mask bit (at
/// draw-record and segment-record time) and address, Root1+0x040 world matrix
/// row, Root1+0x100 bone base + Root0+0x0a0 first bone matrix row, Root3 mesh
/// VA + first 3 unpacked positions, and group count (64 lines per new number).
struct TreeDiag {
    vs_key: String,
    push0: Option<u32>,
    ac0_va: u64,
    ac0_raw: Option<u32>,
    topo_va: u64,
    topo_meshlets: Option<u32>,
    topo_m0_vt: Option<(u32, u32)>,
    inst_va: u64,
    inst0: Option<u32>,
    mask_va: u64,
    mask_sz: u64,
    mask_stride: u32,
    mask_word_rec: Option<u32>,
    wmat_va: u64,
    wmat_row0: Option<[f32; 4]>,
    bone_base: Option<u32>,
    bone0_idx: Option<u32>,
    bone_mat_va: u64,
    bone_row0: Option<[f32; 4]>,
    mesh_va: u64,
    pos_swz: Option<u32>,
    pos_verts: [Option<[f32; 3]>; 3],
    launch_desc: String,
    args_va: Option<u64>,
    args_rec: Option<[u32; 3]>,
}

struct TreeDiagGate {
    asked: i64,
    total_logs: u32,
}

fn parse_tree_diag_keys(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "0" {
        return Vec::new();
    }
    trimmed
        .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .filter_map(|tok| {
            let s = tok.trim();
            let s = s.strip_prefix("vs=").or_else(|| s.strip_prefix("VS=")).unwrap_or(s);
            if s.len() >= 16 && s.as_bytes()[..16].iter().all(u8::is_ascii_hexdigit) {
                Some(s[..16].to_ascii_lowercase())
            } else {
                None
            }
        })
        .collect()
}

fn tree_diag_keys() -> &'static [String] {
    static KEYS: OnceLock<Vec<String>> = OnceLock::new();
    KEYS.get_or_init(|| {
        let Some(raw) = std::env::var_os("OLDWOLF_TREE_DIAG") else {
            return Vec::new();
        };
        let keys = parse_tree_diag_keys(&raw.to_string_lossy());
        if !keys.is_empty() {
            eprintln!("oldwolf tree diag | enabled vs={keys:?}");
        }
        keys
    })
}

fn tree_diag_on() -> bool {
    !tree_diag_keys().is_empty() && crate::live::int(crate::live::Id::TreeDiag) != 0
}

fn vs_key_of(name: &str) -> &str {
    name.split("vs=")
        .nth(1)
        .and_then(|s| s.get(..16))
        .unwrap_or("none")
}

fn tree_diag_match(name: &str) -> Option<String> {
    if !tree_diag_on() {
        return None;
    }
    let keys = tree_diag_keys();
    let vs = vs_key_of(name);
    keys.iter().find(|k| k.as_str() == vs).cloned()
}

#[cfg(windows)]
fn read_guest_words<const N: usize>(va: u64) -> Option<[u32; N]> {
    if va == 0 {
        return None;
    }
    crate::guest::core_memory::hot::own::settle(va, std::mem::size_of::<[u32; N]>() as u64);
    let mut out = [0u32; N];
    let mut got = 0usize;
    let ok = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            va as *const std::ffi::c_void,
            out.as_mut_ptr().cast::<std::ffi::c_void>(),
            std::mem::size_of::<[u32; N]>(),
            &mut got,
        )
    };
    (ok != 0 && got == std::mem::size_of::<[u32; N]>()).then_some(out)
}

#[cfg(not(windows))]
fn read_guest_words<const N: usize>(_va: u64) -> Option<[u32; N]> {
    None
}

fn read_guest_u32(va: u64) -> Option<u32> {
    read_guest_words::<1>(va).map(|w| w[0])
}

fn slot_guest_info(views: &super::super::descriptors::Look<'_>, at: u64) -> (u64, u64, u32) {
    match views.slot(at) {
        Some(super::super::descriptors::Slot::Buffer(b)) => {
            (b.guest_address().unwrap_or(0), b.byte_len(), b.element_stride())
        }
        Some(super::super::descriptors::Slot::Constant { address, size }) => {
            (address, u64::from(size), 16)
        }
        Some(super::super::descriptors::Slot::Plain { address, size, stride }) => (address, u64::from(size), stride),
        _ => (0, 0, 0),
    }
}

/// The textures a material shader of the title reads: its instance constants
/// (entry 7) say where in the material buffer (entry 20) their numbers are, and
/// those count descriptors from the start of a third table.
fn find_swapped(root: &super::super::root::Bound, views: &super::super::descriptors::Look<'_>) {
    let tables: SmallVec<[u64; 16]> = (0..32).filter_map(|slot| root.table_at(slot)).collect();
    let entry = |table: &u64, index: u64| slot_guest_info(views, table + index * 32).0;
    let starts = tables.iter().filter_map(|table| read_guest_words::<8>(entry(table, 7))).map(|words| words[7]);
    let starts: SmallVec<[u32; 8]> = starts.filter(|&start| start < 1 << 28).collect();
    let mut seen = std::collections::HashSet::new();
    for material in tables.iter().map(|table| entry(table, 20)).filter(|&at| at != 0) {
        for &start in &starts {
            // Its layers follow one another, some with their numbers behind word 500.
            let at = material + u64::from(start & !3);
            let words = read_guest_words::<4096>(at).map(|words| words.to_vec());
            let Some(words) = words.or_else(|| read_guest_words::<640>(at).map(|words| words.to_vec())) else { continue };
            for (&number, table) in words.iter().filter(|&&n| n < 1 << 20).flat_map(|n| tables.iter().map(move |t| (n, t))) {
                let at = table + u64::from(number) * 32;
                if seen.insert(at)
                    && let Some(super::super::descriptors::Slot::Image(view)) = views.slot(at)
                    && let Some(texture) = &view.placed
                {
                    texture.found_for_swap();
                }
            }
        }
    }
    let Some(mut walk) = super::super::placed::swap::Walk::due() else { return };
    let mut heaps = std::collections::HashSet::new();
    for handles in tables.iter().filter_map(|&table| views.heap_of(table)) {
        if heaps.insert(handles.clone().next()) {
            for at in handles {
                if let Some(super::super::descriptors::Slot::Image(view)) = views.slot(at)
                    && let Some(texture) = &view.placed
                {
                    walk.look(texture);
                }
            }
        }
    }
    walk.done();
}

fn unpack_tree_pos(v5: u32, v6: u32, bias: [f32; 3], scale: [f32; 3], swz: u32) -> [f32; 3] {
    let ux = v5 >> 8;
    let uy = (v5 & 0xff) | ((v6 & 0xffff) << 8);
    let uz = v6 >> 16;
    let x = (ux as f32).mul_add(scale[0], bias[0]);
    let y = (uy as f32).mul_add(scale[1], bias[1]);
    let z = (uz as f32).mul_add(scale[2], bias[2]);
    match swz {
        0 => [x, y, z],
        1 => [y, z, x],
        _ => [z, x, y],
    }
}

fn capture_tree_diag(
    vs_key: &str,
    root: &super::super::root::Bound,
    views: &super::super::descriptors::Look<'_>,
    mesh: Option<&super::super::mesh::MeshDraw>,
) -> TreeDiag {
    let push0 = root.word_at(4, 0);
    let r0 = root.table_at(0);
    let r1 = root.table_at(1);

    let ac0_va = r0.map_or(0, |b| slot_guest_info(views, b.wrapping_add(0xac0)).0);
    let ac0_raw = push0.and_then(|p0| {
        let off = u64::from((p0.wrapping_shl(2)) & 0x1fff_fffc);
        (ac0_va != 0).then(|| read_guest_u32(ac0_va.wrapping_add(off))).flatten()
    });

    let topo_va = r1.map_or(0, |b| slot_guest_info(views, b.wrapping_add(0x0c0)).0);
    let topo_meshlets = read_guest_u32(topo_va).map(|w| w & 0x1_ffff);
    let topo_m0_vt = read_guest_u32(topo_va.wrapping_add(12))
        .map(|w| ((w & 0x7f) + 1, ((w >> 7) & 0x7f) + 1));

    let inst_va = r1.map_or(0, |b| slot_guest_info(views, b.wrapping_add(0x120)).0);
    let inst0 = read_guest_u32(inst_va).map(|w| w & 0xffff);

    let (mask_va, mask_sz, mask_stride) =
        r1.map_or((0, 0, 0), |b| slot_guest_info(views, b.wrapping_add(0x140)));
    let mask_word_rec = inst0.and_then(|inst| {
        let off = u64::from(inst >> 5) * u64::from(mask_stride.max(4));
        (mask_va != 0).then(|| read_guest_u32(mask_va.wrapping_add(off))).flatten()
    });

    let (wmat_va, _, wmat_st) =
        r1.map_or((0, 0, 0), |b| slot_guest_info(views, b.wrapping_add(0x040)));
    let wmat_row0 = inst0.and_then(|inst| {
        let st = u64::from(if wmat_st == 0 { 48 } else { wmat_st });
        (wmat_va != 0)
            .then(|| read_guest_words::<4>(wmat_va.wrapping_add(u64::from(inst) * st)))
            .flatten()
            .map(|w| w.map(f32::from_bits))
    });

    let (bbase_va, _, bbase_st) =
        r1.map_or((0, 0, 0), |b| slot_guest_info(views, b.wrapping_add(0x100)));
    let c020_va = r1.map_or(0, |b| slot_guest_info(views, b.wrapping_add(0x020)).0);
    let bone_base = inst0.and_then(|inst| {
        let st = u64::from(if bbase_st == 0 { 4 } else { bbase_st });
        let raw = (bbase_va != 0)
            .then(|| read_guest_u32(bbase_va.wrapping_add(u64::from(inst) * st)))
            .flatten()?;
        if raw == u32::MAX {
            read_guest_u32(c020_va.wrapping_add(0x30))
        } else {
            Some(raw)
        }
    });

    let mesh_va = root.address_at(3).unwrap_or(0);
    let mut pos_swz = None;
    let mut pos_verts = [None; 3];
    let mut bone0_idx = None;
    if mesh_va != 0 {
        if let (Some(hdr0), Some(q)) = (
            read_guest_u32(mesh_va),
            read_guest_words::<8>(mesh_va.wrapping_add(0x60)),
        ) {
            let stride = u64::from((hdr0 >> 3) & 60);
            let off = u64::from((hdr0 >> 7) & 0x01ff_fffc);
            let bias = [f32::from_bits(q[0]), f32::from_bits(q[1]), f32::from_bits(q[2])];
            let swz = q[3];
            let scale = [f32::from_bits(q[4]), f32::from_bits(q[5]), f32::from_bits(q[6])];
            pos_swz = Some(swz);
            for (k, slot) in pos_verts.iter_mut().enumerate() {
                if let Some([v5, v6]) = read_guest_words::<2>(
                    mesh_va.wrapping_add(off).wrapping_add(stride * (k as u64)),
                ) {
                    *slot = Some(unpack_tree_pos(v5, v6, bias, scale, swz));
                }
            }
        }
        if let Some(bhdr) = read_guest_u32(mesh_va.wrapping_add(0x20)) {
            let boff = u64::from((bhdr >> 7) & 0x01ff_fffc);
            let bfmt = bhdr & 15;
            if let Some(w) = read_guest_u32(mesh_va.wrapping_add(boff)) {
                let raw_idx = if bfmt == 5 { w & 0xff } else { w };
                bone0_idx = Some(raw_idx & 0xfff);
            }
        }
    }

    let (bone_mat_va, _, bmat_st) =
        r0.map_or((0, 0, 0), |b| slot_guest_info(views, b.wrapping_add(0x0a0)));
    let bone_row0 = bone_base.and_then(|bb| {
        let idx = bb.wrapping_add(bone0_idx.unwrap_or(0));
        let st = u64::from(if bmat_st == 0 { 48 } else { bmat_st });
        (bone_mat_va != 0)
            .then(|| read_guest_words::<4>(bone_mat_va.wrapping_add(u64::from(idx) * st)))
            .flatten()
            .map(|w| w.map(f32::from_bits))
    });

    let (launch_desc, args_va) = match mesh.map(|m| &m.launch) {
        Some(super::super::mesh::MeshLaunch::Direct { groups }) => {
            (format!("direct={groups}"), None)
        }
        Some(super::super::mesh::MeshLaunch::Indirect { arguments, offset }) => {
            let va = arguments.guest_address().map(|a| a.wrapping_add(*offset));
            (format!("indirect off={offset:#x}"), va)
        }
        Some(super::super::mesh::MeshLaunch::Batched { batch, index }) => {
            let off = batch.offset + u64::from(*index) * u64::from(batch.stride);
            let va = batch.arguments.guest_address().map(|a| a.wrapping_add(off));
            (format!("batched idx={index}/{} off={off:#x}", batch.max), va)
        }
        None => ("non_mesh".to_owned(), None),
    };
    let args_rec = args_va.and_then(read_guest_words::<3>);

    TreeDiag {
        vs_key: vs_key.to_owned(),
        push0,
        ac0_va,
        ac0_raw,
        topo_va,
        topo_meshlets,
        topo_m0_vt,
        inst_va,
        inst0,
        mask_va,
        mask_sz,
        mask_stride,
        mask_word_rec,
        wmat_va,
        wmat_row0,
        bone_base,
        bone0_idx,
        bone_mat_va,
        bone_row0,
        mesh_va,
        pos_swz,
        pos_verts,
        launch_desc,
        args_va,
        args_rec,
    }
}

fn fmt_f32x4(v: Option<[f32; 4]>) -> String {
    match v {
        Some([a, b, c, d]) => format!("[{a:.3},{b:.3},{c:.3},{d:.3}]"),
        None => "none".to_owned(),
    }
}

fn fmt_f32x3(v: Option<[f32; 3]>) -> String {
    match v {
        Some([a, b, c]) => format!("[{a:.3},{b:.3},{c:.3}]"),
        None => "none".to_owned(),
    }
}

fn log_tree_diag_draw(
    device: &Device,
    frame: u64,
    draw: &NativeDraw,
    idx: usize,
    total: usize,
    prep: Option<&super::super::mesh::PreparedMesh<'_>>,
) {
    let Some(info) = draw.tree_diag.as_deref() else {
        return;
    };
    static GATE: OnceLock<Mutex<TreeDiagGate>> = OnceLock::new();
    let gate = GATE.get_or_init(|| {
        Mutex::new(TreeDiagGate {
            asked: 0,
            total_logs: 0,
        })
    });
    let asked = {
        let mut g = gate.lock().unwrap_or_else(|e| e.into_inner());
        let asked = crate::live::int(crate::live::Id::TreeDiag);
        if g.asked != asked {
            *g = TreeDiagGate { asked, total_logs: 0 };
        }
        if g.total_logs >= 64 {
            return;
        }
        g.total_logs += 1;
        asked
    };
    let shift = info.push0.map(|p| p >> 29);
    let bit27 = info.push0.map(|p| (p >> 27) & 1);
    let copy_cnt = info.ac0_raw.map(|w| w >> 15);
    let mask_bit_rec = info.inst0.zip(info.mask_word_rec).map(|(i, w)| (w >> (i & 31)) & 1);
    let mask_word_sub = info.inst0.and_then(|inst| {
        let off = u64::from(inst >> 5) * u64::from(info.mask_stride.max(4));
        (info.mask_va != 0).then(|| read_guest_u32(info.mask_va.wrapping_add(off))).flatten()
    });
    let mask_bit_sub = info.inst0.zip(mask_word_sub).map(|(i, w)| (w >> (i & 31)) & 1);
    let mask_g = draw.push.get(3).copied().and_then(|base| base.checked_add(0x140 >> 5));
    let mask_rec = mask_g.and_then(|g| {
        let views = device.views.lock().unwrap_or_else(|e| e.into_inner());
        views.bindless.as_ref().and_then(|b| b.read_record_words(g))
    });
    let args_sub = info.args_va.and_then(read_guest_words::<3>);
    let prep_s = prep.map_or_else(|| "none".to_owned(), |p| p.describe());
    eprintln!(
        "oldwolf tree diag | ask={asked} frame={frame} vs={} idx={idx}/{total} p0={:x?} shift={shift:?} b27={bit27:?} ac0_va={:#x} copy_cnt={copy_cnt:?} topo_va={:#x}(m={:?} vt={:?}) launch=({}) args=(rec={:?} sub={args_sub:?}) prep=({prep_s}) inst_va={:#x} inst0={:?} mask_va={:#x}(%16={} sz={:#x} st={}) mask_rec={mask_rec:x?} mask=(rec={mask_bit_rec:?}/{:x?} sub={mask_bit_sub:?}/{mask_word_sub:x?}) wmat_va={:#x} wmat0={} bbase={:?} b0={:?} bmat_va={:#x} bmat0={} mesh_va={:#x}(%16={} swz={:?}) pos0={} pos1={} pos2={}",
        info.vs_key,
        info.push0,
        info.ac0_va,
        info.topo_va,
        info.topo_meshlets,
        info.topo_m0_vt,
        info.launch_desc,
        info.args_rec,
        info.inst_va,
        info.inst0,
        info.mask_va,
        info.mask_va & 15,
        info.mask_sz,
        info.mask_stride,
        info.mask_word_rec,
        info.wmat_va,
        fmt_f32x4(info.wmat_row0),
        info.bone_base,
        info.bone0_idx,
        info.bone_mat_va,
        fmt_f32x4(info.bone_row0),
        info.mesh_va,
        info.mesh_va & 15,
        info.pos_swz,
        fmt_f32x3(info.pos_verts[0]),
        fmt_f32x3(info.pos_verts[1]),
        fmt_f32x3(info.pos_verts[2]),
    );
}

#[cfg(test)]
mod fitting_tests {
    use super::*;
    use crate::direct::{descriptors, record_bench};

    /// Runs with `OLDWOLF_E5_TARGET=1` only (the switch is read once).
    #[test]
    fn a_shared_exponent_target_takes_its_bits() {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        if !crate::image::draws_shared_exponent() {
            return;
        }
        let dev = record_bench::make_bench_device();
        let gpu = dev.gpu.clone();
        let d = &gpu.device;
        let heap = crate::direct::HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
        let desc = crate::direct::ResourceDesc {
            dimension: 3, alignment: 0, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format: 67,
            sample_count: 1, sample_quality: 0, layout: 0, flags: 1,
        };
        let raw = (&*dev as *const crate::direct::Device).cast_mut().cast();
        let mut out = std::ptr::null_mut();
        let made = unsafe {
            crate::direct::create_committed(raw, &heap, 0, &desc, 0, std::ptr::null(), &crate::direct::RESOURCE, &mut out)
        };
        assert_eq!(made, crate::direct::com::OK);
        let target = unsafe { crate::direct::Ref::<crate::direct::Resource>::borrow_raw(out) }.unwrap();
        target.image().unwrap().initialize();
        let view = descriptors::Attachment::test_color(target.clone()).unwrap();
        assert_eq!(view.format, vk::Format::R32_UINT);
        let host = crate::memory::Buffer::new(&gpu, 64 * 64 * 4, crate::memory::Placement::Mapped).unwrap();
        unsafe {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None).unwrap();
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)).unwrap()[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            let general = [vk::ImageMemoryBarrier2::default()
                .dst_stage_mask(S::ALL_COMMANDS).dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::GENERAL)
                .image(view.image().image)
                .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1))];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&general));
            view.clear_color(cmd, [1.0, 0.5, 0.25, 1.0], false);
            let all = [vk::MemoryBarrier2::default().src_stage_mask(S::ALL_COMMANDS).src_access_mask(A::MEMORY_WRITE)
                .dst_stage_mask(S::ALL_COMMANDS | S::HOST).dst_access_mask(A::MEMORY_READ | A::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&all));
            d.cmd_copy_image_to_buffer(cmd, view.image().image, vk::ImageLayout::GENERAL, host.handle, &[vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: 64, height: 64, depth: 1 })]);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&all));
            d.end_command_buffer(cmd).unwrap();
            let one = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&one)], fence).unwrap();
            d.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            let texels = std::slice::from_raw_parts(host.mapping().unwrap().as_ptr().cast::<u32>(), 64 * 64);
            // 256, 128 and 64 of 2^-8 each: exponent 16.
            assert!(texels.iter().all(|&t| t == (256 | 128 << 9 | 64 << 18 | 16 << 27)), "{:x}", texels[0]);
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }
    }

    #[test]
    fn a_program_fits_targets_of_another_format() {
        use vk::Format as F;
        let dev = record_bench::make_bench_device();
        let target = record_bench::make_rt(&dev, 64, 64, 1);
        target.image().unwrap().initialize();
        let target = descriptors::Attachment::test_color(target).unwrap();
        let (made, _, _) = NativeDraw::test_bench_program(&dev, &target, 77, 1).unwrap();
        let fit = |formats: &[F]| made.clone().fitting(&dev, formats.iter().copied());

        assert!(Arc::ptr_eq(&fit(&made.colors), &made));
        let phone = fit(&[F::B10G11R11_UFLOAT_PACK32]);
        assert_eq!(phone.colors, [F::B10G11R11_UFLOAT_PACK32]);
        assert!(!Arc::ptr_eq(&phone.vk, &made.vk));
        assert!(Arc::ptr_eq(&fit(&[F::B10G11R11_UFLOAT_PACK32]), &phone));
        let _ = phone.build_initial(true, true);
        assert!(phone.current_pipeline().is_some());
        // The pixel program writes floats: no copy for whole numbers.
        assert!(Arc::ptr_eq(&fit(&[F::R32_UINT]), &made));
        assert!(Arc::ptr_eq(&fit(&[]), &made));
    }
}
