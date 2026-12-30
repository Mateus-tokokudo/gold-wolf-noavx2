use std::sync::atomic::{AtomicU64, Ordering};

use super::{
    Device, Pipeline, Program, graphics as raster, load_pipeline, native_program, publish, root, validate_creation,
};
use crate::com::{self, HResult, Iid, Ref, This};
use anyhow::{Context, Result, ensure};

const LUT_HASH: [u8; 16] = [
    0x54, 0x9c, 0xd9, 0x58, 0xf6, 0xc2, 0xf5, 0x43, 0x92, 0x3f, 0x65, 0xb9, 0x3e, 0xaf, 0xe6, 0x9e,
];
const LUT_CODE: &str = "d4d96fac55bf10274f1a7abe07fa1d1c54ef9531ecef2a02ea14ff44db2358a8";

#[repr(C)]
#[derive(Clone, Copy)]
struct Span {
    data: *const u8,
    bytes: usize,
}

impl Span {
    unsafe fn read(&self, maximum: usize) -> Result<&[u8]> {
        if self.bytes == 0 {
            return Ok(&[]);
        }
        ensure!(
            !self.data.is_null() && self.bytes <= maximum,
            "invalid native PSO span"
        );
        // The native method ABI passes read-only spans live through creation.
        Ok(unsafe { std::slice::from_raw_parts(self.data, self.bytes) })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Stage {
    instructions: Span,
    resources: Span,
}

#[repr(C)]
pub(in crate::direct) struct Graphics {
    root: This,
    registers: Span,
    input_layout: Span,
    stages: [Stage; 7],
}

#[repr(C)]
pub(in crate::direct) struct Compute {
    root: This,
    packet: Span,
    shader_hash: Span,
    stage: Stage,
}

const _: () = assert!(size_of::<Graphics>() == 0x108 && size_of::<Compute>() == 0x48);
static COMPUTE_MISSES: AtomicU64 = AtomicU64::new(0);
static GRAPHICS_MISSES: AtomicU64 = AtomicU64::new(0);

fn report(count: &AtomicU64, message: impl FnOnce(u64)) {
    let n = count.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        message(n);
    }
}

fn read_u32(data: &[u8], offset: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        data.get(offset..offset + 4)
            .context("truncated native PSO word")?
            .try_into()
            .unwrap(),
    ))
}

fn resource_signature(records: &[u8]) -> Result<Option<[u8; 16]>> {
    for record in records.chunks(32) {
        match read_u32(record, 0)? {
            0x41 | 0x42 => ensure!(record.len() == 32, "truncated native shader resource"),
            0x43 => {
                let bytes = record.get(4..20).context("truncated native shader hash")?;
                return Ok(Some(bytes.try_into().unwrap()));
            }
            _ => return Ok(None),
        }
    }
    Ok(None)
}

fn graphics_stage<'a>(metadata: &[u8], code: &'a [u8]) -> Result<Option<(u128, &'a [u8])>> {
    ensure!(
        read_u32(metadata, 0)? == 2,
        "unknown native graphics stage header"
    );
    let size = (read_u32(metadata, 4)? as usize)
        .checked_add(12)
        .context("native graphics metadata size overflow")?;
    let code_len = read_u32(metadata, 8)? as usize * 4;
    let code = code
        .get(..code_len)
        .filter(|code| !code.is_empty())
        .context("native graphics code length disagrees with metadata")?;
    let records = metadata
        .get(16..size)
        .context("truncated native graphics metadata")?;
    Ok(resource_signature(records)?.map(|hash| (u128::from_be_bytes(hash), code)))
}

unsafe fn is_lut(desc: &Compute) -> Result<bool> {
    // Stop at the cheap 20-byte stage identity before reading native code.
    let hash = unsafe { desc.shader_hash.read(20)? };
    if hash.get(4..20) != Some(&LUT_HASH) {
        return Ok(false);
    }
    let packet = unsafe { desc.packet.read(0x1c)? };
    let metadata = unsafe { desc.stage.resources.read(1 << 20)? };
    ensure!(
        packet.len() == 0x1c && read_u32(metadata, 0)? == 0x403,
        "invalid native compute header"
    );
    let threads = |i| u16::from_le_bytes(packet[i..i + 2].try_into().unwrap());
    let code = unsafe { desc.stage.instructions.read(1 << 20)? };
    ensure!(
        read_u32(metadata, 8)? as usize * 4 == code.len(),
        "native compute size disagrees with shader code"
    );
    if [threads(0xc), threads(0xe), threads(0x10)] != [8, 8, 1]
        || threads(0x12) & 0x10 != 0
        || read_u32(packet, 0x18)? != 0x138c
        || resource_signature(
            metadata
                .get(0x18..)
                .context("missing native compute records")?,
        )? != Some(LUT_HASH)
        || blake3::hash(code).to_hex().as_str() != LUT_CODE
    {
        return Ok(false);
    }
    let mut offsets = [None; 4];
    for record in metadata
        .get(0x18..)
        .context("missing native compute resource records")?
        .chunks_exact(32)
    {
        match read_u32(record, 0)? {
            0x41 if record[5] == 3 && record[21..23] == [5, 1] => {
                let offset = read_u32(record, 8)?;
                if offset.is_multiple_of(8)
                    && let Some(kind) = offsets.get_mut((offset / 8) as usize)
                {
                    *kind = Some(record[4]);
                }
            }
            0x42 => {}
            0x43 => break,
            _ => return Ok(false),
        }
    }
    Ok(offsets == [Some(0), Some(3), Some(2), Some(2)])
}

pub(in crate::direct) fn stub_native() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_STUB_NATIVE").is_some_and(|v| v == "1"))
}

// Slot 67 supplies the FSPX records separately. Wrap them for the native
// compiler and its disk cache.
fn compute_container(packet: &[u8], code: &[u8], metadata: &[u8]) -> Result<Vec<u8>> {
    ensure!(packet.len() >= 0x1c && metadata.len() >= 0x18 && !code.is_empty()
        && code.len().is_multiple_of(4) && read_u32(metadata, 8)? as usize == code.len() / 4,
        "invalid native compute packet or code size");
    let records = [(0u32, packet), (6, code), (7, metadata)];
    let header = 16 + 16 * records.len();
    let size = header + packet.len() + code.len() + metadata.len();
    let mut result = Vec::with_capacity(44 + size);
    result.extend_from_slice(b"DXBC");
    result.extend_from_slice(&[0; 16]);
    for value in [1, (44 + size) as u32, 1, 36] {
        result.extend_from_slice(&value.to_le_bytes());
    }
    result.extend_from_slice(b"DXIL");
    result.extend_from_slice(&(size as u32).to_le_bytes());
    result.extend_from_slice(b"FSPX");
    for value in [1, records.len() as u32, size as u32] {
        result.extend_from_slice(&value.to_le_bytes());
    }
    let mut offset = header;
    for (kind, bytes) in records {
        for value in [kind, offset as u32, bytes.len() as u32, 0] {
            result.extend_from_slice(&value.to_le_bytes());
        }
        offset += bytes.len();
    }
    for (_, bytes) in records {
        result.extend_from_slice(bytes);
    }
    Ok(result)
}

pub(in crate::direct) unsafe extern "system" fn compute(
    this: This,
    desc: *const Compute,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if let Err(hr) = unsafe { validate_creation::<Pipeline>(iid, out) } {
        return hr;
    }
    let (Some(desc), Some(device)) = (unsafe { desc.as_ref() }, unsafe {
        Ref::<Device>::borrow_raw(this)
    }) else {
        return com::INVALID_ARGUMENT;
    };
    if !desc.root.is_null() && !unsafe { root::belongs_to(desc.root, &device) } {
        return com::INVALID_ARGUMENT;
    }
    if !out.is_null() {
        unsafe { out.write(std::ptr::null_mut()) };
    }
    if !super::super::bindless::enabled() && matches!(unsafe { is_lut(desc) }, Ok(true)) {
        return unsafe { load_pipeline(device, out) };
    }
    let container = (|| -> Result<Vec<u8>> {
        compute_container(
            unsafe { desc.packet.read(0x1000)? },
            unsafe { desc.stage.instructions.read(1 << 20)? },
            unsafe { desc.stage.resources.read(1 << 20)? },
        )
    })();
    let container = match container {
        Ok(container) => container,
        Err(error) => {
            crate::status::pipeline_miss("compute record", &format!("{error:#}"));
            report(&COMPUTE_MISSES, |calls| {
                eprintln!("oldwolf native compute record rejected | slot=67 calls={calls} | {error:#}");
            });
            return com::INVALID_ARGUMENT;
        }
    };
    // The shader_hash span starts with a stage kind word (3 for compute), so
    // bytes 4..20 are not the program hash on retail titles. The program hash
    // sits in the 0x43 record of the stage metadata, as for graphics stages.
    // OLDWOLF_COMPUTE_RECORD_HASH=0 keeps the old span read.
    let record_hash = || -> Option<[u8; 16]> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("OLDWOLF_COMPUTE_RECORD_HASH").is_none_or(|v| v != "0")) {
            return None;
        }
        let metadata = unsafe { desc.stage.resources.read(1 << 20) }.ok()?;
        resource_signature(metadata.get(0x18..)?).ok().flatten()
    };
    let span_hash = || -> Option<[u8; 16]> {
        unsafe { desc.shader_hash.read(20) }.ok()?.get(4..20)?.try_into().ok()
    };
    let enabled = super::super::bindless::enabled();
    let original = if enabled {
        (|| {
            let hash = record_hash().or_else(span_hash)?;
            let code = unsafe { desc.stage.instructions.read(1 << 20) }.ok()?;
            let (stage, bytes) = super::super::shader_archive::stage(hash, code).ok()?;
            (stage == victory_shader::native::HwStage::Cs).then_some(bytes)
        })()
    } else {
        None
    };
    let selected = original.as_deref().unwrap_or(&container);
    let result = if enabled {
        native_program(&device, selected)
    } else {
        Err("native pipelines disabled".into())
    };
    match result {
        Ok(_) if out.is_null() => com::FALSE,
        Ok(program) => publish(device, Program::Native(program), out),
        Err(error) => {
            let identity = record_hash().or_else(span_hash).unwrap_or([0; 16]);
            // The archive match can differ from the synthesized FSPX. Keep
            // the exact compiler input plus slot 67's packet/code/records.
            unsafe { native_miss::compute(desc.root, identity, selected,
                if original.is_some() { &container } else { &[] }, &error) };
            super::super::checkpoints::note_skip_or_miss(
                "cs_miss",
                &format!("{:032x}", u128::from_be_bytes(identity)),
                &error,
            );
            crate::status::pipeline_miss("compute recipe", &error);
            report(&COMPUTE_MISSES, |calls| {
                eprintln!("oldwolf native compute recipe unavailable | slot=67 calls={calls} | {error}");
            });
            com::NOT_IMPLEMENTED
        }
    }
}

#[derive(PartialEq, Eq)]
struct Input<'a> {
    semantic: &'a str,
    // Index, format, slot, offset, classification and instance step.
    fields: [u32; 6],
}

struct GraphicsState<'a> {
    targets: &'a [u8],
    depth: u8,
    topology: u8,
    samples: u8,
    sample_mask: u32,
    inputs: Vec<Input<'a>>,
}

fn graphics_state(bytes: &[u8]) -> Result<GraphicsState<'_>> {
    let header = bytes
        .get(..0x50)
        .context("native graphics input state is too short")?;
    let count = usize::from(header[0x25]);
    let extended = extended_graphics_state();
    let topology = if extended { header[0x26] } else { header[0x26] & 0xf };
    let elements = read_u32(header, 0x4c)?;
    ensure!(
        count <= 8 && (topology <= 4 || (extended && topology == 19)) && elements <= 32,
        "invalid native graphics state count"
    );
    let mut inputs = Vec::with_capacity(elements as usize);
    let mut cursor = 0x50;
    for _ in 0..elements {
        let size = read_u32(bytes, cursor)? as usize;
        cursor += 4;
        ensure!(
            (2..=256).contains(&size),
            "invalid native graphics semantic length"
        );
        let field = bytes
            .get(cursor..cursor + size)
            .context("truncated native graphics semantic")?;
        let [name @ .., 0] = field else {
            anyhow::bail!("unterminated native graphics semantic");
        };
        ensure!(
            !name.contains(&0),
            "native graphics semantic contains an embedded NUL"
        );
        let name = std::str::from_utf8(name).context("invalid native graphics semantic")?;
        cursor += size;
        let mut fields = [0; 6];
        for field in &mut fields {
            *field = read_u32(bytes, cursor)?;
            cursor += 4;
        }
        inputs.push(Input {
            semantic: name,
            fields,
        });
    }
    Ok(GraphicsState {
        targets: &header[0x10..0x10 + count],
        depth: header[0x24],
        topology,
        samples: header[0x28],
        sample_mask: read_u32(header, 0x1c)?,
        inputs,
    })
}

#[path = "native_miss.rs"]
pub(super) mod native_miss;
#[path = "replay.rs"]
pub(crate) mod replay;

struct LiveGraphicsStage<'a> {
    index: usize,
    hash: u128,
    code: &'a [u8],
    raw_code: &'a [u8],
    metadata: &'a [u8],
}

struct NativeGraphics<'a> {
    registers: &'a [u8],
    state: GraphicsState<'a>,
    stages: Vec<LiveGraphicsStage<'a>>,
    raw_inputs: &'a [u8],
}

unsafe fn graphics_record(desc: &Graphics) -> Result<NativeGraphics<'_>> {
    let registers = unsafe { desc.registers.read(1 << 20)? };
    ensure!(!registers.is_empty(), "missing native graphics registers");
    let raw_inputs = unsafe { desc.input_layout.read(1 << 20)? };
    let state = graphics_state(raw_inputs)?;
    let mut stages = Vec::new();
    for (index, stage) in desc.stages.iter().enumerate() {
        if stage.instructions.bytes == 0 && stage.resources.bytes == 0 {
            continue;
        }
        let code = unsafe { stage.instructions.read(1 << 20)? };
        let metadata = unsafe { stage.resources.read(1 << 20)? };
        ensure!(
            !code.is_empty() && !metadata.is_empty(),
            "partial native graphics stage"
        );
        if let Some((hash, normalized)) = graphics_stage(metadata, code)? {
            stages.push(LiveGraphicsStage { index, hash, code: normalized, raw_code: code, metadata });
        }
    }
    Ok(NativeGraphics {
        registers,
        state,
        stages,
        raw_inputs,
    })
}

fn extended_graphics_state() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_EXTENDED_NATIVE_GRAPHICS_STATE").is_none_or(|v| v != "0"))
}

/// Maps an AMD GFX10 `DB_STENCIL_CONTROL` 4-bit op to a D3D12 `D3D12_STENCIL_OP` (1..=8).
fn gfx10_stencil_op(raw: u32) -> Result<u32> {
    Ok(match raw {
        0 => 1,     // KEEP
        1 => 2,     // ZERO
        3 | 4 => 3, // REPLACE_TEST / REPLACE_OP -> REPLACE
        5 => 4,     // ADD_CLAMP -> INCR_SAT
        6 => 5,     // SUB_CLAMP -> DECR_SAT
        7 => 6,     // INVERT
        8 => 7,     // ADD_WRAP -> INCR
        9 => 8,     // SUB_WRAP -> DECR
        _ => anyhow::bail!("unsupported native stencil op {raw}"),
    })
}

/// Maps an AMD GFX10 `CB_BLENDn_CONTROL` 5-bit blend factor to a D3D12 `D3D12_BLEND` (1..=21).
fn gfx10_blend_factor(raw: u32, extended: bool) -> Result<u32> {
    if raw <= 10 || (extended && (13..=20).contains(&raw)) {
        Ok(raw + 1)
    } else {
        anyhow::bail!("unsupported native blend factor {raw}")
    }
}

/// Locates the GFX10 context register block inside a slot-57 register blob.
/// Standard VS+PS blobs place the block at `0x74`; extended (mesh/GS/extra-state)
/// blobs shift it by `+0x54` to `0xc8`, recorded via the tail offset at `0x28`.
fn graphics_context_base(registers: &[u8], extended: bool) -> usize {
    if extended
        && let Ok(w28) = read_u32(registers, 0x28)
        && let Some(base) = ((w28 & 0xffff) as usize).checked_sub(0xa8)
        && read_u32(registers, base).is_ok_and(|magic| magic & 0xffff == 0x01bc)
    {
        return base;
    }
    0x74
}

impl NativeGraphics<'_> {
    fn pipeline(&self, device: &Device) -> Result<raster::native::late::Found> {
        use victory_shader::native::HwStage;
        ensure!(super::super::bindless::enabled(), "native pipelines disabled");
        let mut vertex = None;
        let mut pixel = None;
        let mut mesh = false;
        for live in &self.stages {
            let (stage, container) = match super::super::shader_archive::stage_with_metadata(live.hash.to_be_bytes(), live.code, Some(live.metadata)) {
                Ok(found) => found,
                Err(error) => {
                    return Err(error).with_context(|| format!("graphics stage {}", live.index));
                }
            };
            match stage {
                HwStage::Vs | HwStage::Ms if vertex.is_none() => {
                    mesh = stage == HwStage::Ms;
                    vertex = Some(container);
                }
                HwStage::Ps if pixel.is_none() => pixel = Some(container),
                _ => anyhow::bail!("unsupported or duplicate native graphics stage {stage:?}"),
            }
        }
        let vertex = vertex.context("missing native vertex or mesh stage")?;
        let desc = self.graphics_desc(&vertex, pixel.as_deref(), mesh)?;
        raster::native::late::find(device, &desc).map_err(anyhow::Error::msg)
    }

    fn graphics_desc<'a>(&self, vs: &'a [u8], ps: Option<&'a [u8]>, mesh: bool)
        -> Result<raster::native::Desc<'a>>
    {
        let extended = extended_graphics_state();
        let state = &self.state;
        if extended {
            ensure!(state.targets.len() <= 8, "native graphics pipeline has {} render targets", state.targets.len());
        } else {
            ensure!(state.targets.len() <= 1, "native register layout for multiple blend targets is unverified");
        }
        ensure!(
            state.samples <= 1 && (matches!(state.topology, 0 | 3) || (extended && state.topology == 19)),
            "unsupported native samples/topology"
        );
        let base = graphics_context_base(self.registers, extended);
        let r = |rel: usize| read_u32(self.registers, base + rel);
        let control = r(0x08)?;        // CB_COLOR_CONTROL (0x7c / 0xd0)
        let clip = r(0x28)?;           // PA_CL_CLIP_CNTL (0x9c / 0xf0)
        let mode = r(0x2c)?;           // PA_SU_SC_MODE_CNTL (0xa0 / 0xf4)
        let bias_clamp = r(0x38)?;     // PA_SU_POLY_OFFSET_CLAMP (0xac / 0x100)
        let front_scale = r(0x3c)?;    // PA_SU_POLY_OFFSET_FRONT_SCALE (0xb0 / 0x104)
        let front_offset = r(0x40)?;   // PA_SU_POLY_OFFSET_FRONT_OFFSET (0xb4 / 0x108)
        let depth_control = r(0x44)?;  // DB_DEPTH_CONTROL (0xb8 / 0x10c)
        let cb_mode = (control >> 4) & 7;
        let rop3 = (control >> 16) & 0xff;
        if extended {
            ensure!(
                state.targets.is_empty() || (matches!(cb_mode, 0 | 1) && rop3 == 0xcc),
                "unsupported native color logic operation"
            );
            ensure!(mode >> 3 & 3 == 0, "unsupported native clip or raster offsets");
        } else {
            ensure!(
                state.targets.is_empty() || (cb_mode == 1 && rop3 == 0xcc),
                "unsupported native color logic operation"
            );
            ensure!(
                clip & (3 << 26) == 0 && mode >> 3 & 3 == 0 && [bias_clamp, front_scale, front_offset] == [0; 3],
                "unsupported native clip or raster offsets"
            );
            ensure!(depth_control & 1 == 0, "native stencil registers are unverified");
        }
        let face = match mode & 3 {
            0 => 1,
            1 => 2,
            2 => 3,
            _ => anyhow::bail!("native cull mode rejects both faces"),
        };
        let mut inputs = Vec::with_capacity(state.inputs.len());
        for input in &state.inputs {
            let [index, format, slot, offset, class, step] = input.fields;
            ensure!(slot < 32 && matches!((class, step), (0, 0) | (1, 1)),
                "unsupported native vertex slot or instance divisor");
            inputs.push(raster::native::Element {
                name: input.semantic.to_owned(), index, format, slot, offset, instance: class == 1,
            });
        }
        let mut blend = [0; 82];
        for rt in 0..8 {
            let at = 2 + rt * 10;
            blend[at + 2..at + 8].copy_from_slice(&[2, 1, 1, 2, 1, 1]);
            blend[at + 8] = 4;
        }
        if !state.targets.is_empty() {
            blend[1] = u32::from(state.targets.len() > 1);
            let target_mask = r(0x58)?; // CB_TARGET_MASK (0xcc / 0x120)
            let operation = |v: u32| [1, 2, 4, 5, 3].get(v as usize).copied().context("unsupported native blend operation");
            for rt in 0..state.targets.len() {
                let bits = r(0x5c + 4 * rt)?; // CB_BLEND{rt}_CONTROL (0xd0+4*rt / 0x124+4*rt)
                let color = [bits & 31, (bits >> 5) & 7, (bits >> 8) & 31];
                let alpha = if bits & (1 << 29) != 0 {
                    [(bits >> 16) & 31, (bits >> 21) & 7, (bits >> 24) & 31]
                } else {
                    color
                };
                let enabled = bits & (1 << 30) != 0;
                let write_mask = if cb_mode == 0 { 0 } else { (target_mask >> (4 * rt)) & 15 };
                let at = 2 + rt * 10;
                blend[at..at + 10].copy_from_slice(&[
                    u32::from(enabled),
                    0,
                    if enabled { gfx10_blend_factor(color[0], extended)? } else { 2 },
                    if enabled { gfx10_blend_factor(color[2], extended)? } else { 1 },
                    if enabled { operation(color[1])? } else { 1 },
                    if enabled { gfx10_blend_factor(alpha[0], extended)? } else { 2 },
                    if enabled { gfx10_blend_factor(alpha[2], extended)? } else { 1 },
                    if enabled { operation(alpha[1])? } else { 1 },
                    4,
                    write_mask,
                ]);
            }
        }
        let depth_clip = u32::from(clip & (3 << 26) == 0);
        let bias_int = if front_offset != 0 {
            let f = f32::from_bits(front_offset);
            if f.is_finite() { f.round() as i32 as u32 } else { 0 }
        } else {
            0
        };
        let slope_bits = if front_scale != 0 {
            let f = f32::from_bits(front_scale) / 16.0;
            if f.is_finite() { f.to_bits() } else { 0 }
        } else {
            0
        };
        let raster = [3, face, u32::from(mode & 4 == 0), bias_int, bias_clamp, slope_bits, depth_clip, 0, 0, 0, 0];
        let mut depth = [0, 0, 8, 0, 0xffff, 1, 1, 1, 8, 1, 1, 1, 8];
        depth[0] = u32::from(depth_control & 2 != 0);
        depth[1] = u32::from(depth_control & 4 != 0);
        depth[2] = ((depth_control >> 4) & 7) + 1;
        if depth_control & 1 != 0 {
            let stencil_ctl = r(0x48)?; // DB_STENCIL_CONTROL (0xbc / 0x110)
            let refmask = r(0x4c)?;     // DB_STENCILREFMASK (0xc0 / 0x114)
            let read_mask = (refmask >> 8) & 0xff;
            let write_mask = (refmask >> 16) & 0xff;
            depth[3] = 1;
            depth[4] = read_mask | (write_mask << 8);
            depth[5] = gfx10_stencil_op(stencil_ctl & 0xf)?;
            depth[6] = gfx10_stencil_op((stencil_ctl >> 8) & 0xf)?;
            depth[7] = gfx10_stencil_op((stencil_ctl >> 4) & 0xf)?;
            depth[8] = ((depth_control >> 8) & 7) + 1;
            if depth_control & (1 << 7) != 0 {
                depth[9] = gfx10_stencil_op((stencil_ctl >> 12) & 0xf)?;
                depth[10] = gfx10_stencil_op((stencil_ctl >> 20) & 0xf)?;
                depth[11] = gfx10_stencil_op((stencil_ctl >> 16) & 0xf)?;
                depth[12] = ((depth_control >> 20) & 7) + 1;
            } else {
                depth[9] = depth[5];
                depth[10] = depth[6];
                depth[11] = depth[7];
                depth[12] = depth[8];
            }
        }
        Ok(raster::native::Desc {
            vs, ps, mesh, blend, sample_mask: state.sample_mask, raster, depth,
            depth_bounds: depth_control & 8 != 0, inputs,
            topology: if mesh { 0 } else { u32::from(state.topology) },
            formats: state.targets.iter().map(|&format| u32::from(format)).collect(),
            dsv: u32::from(state.depth), samples: 1,
        })
    }
}

pub(in crate::direct) unsafe extern "system" fn graphics(
    this: This,
    desc: *const Graphics,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if let Err(hr) = unsafe { validate_creation::<Pipeline>(iid, out) } {
        return hr;
    }
    let (Some(desc), Some(device)) = (unsafe { desc.as_ref() }, unsafe {
        Ref::<Device>::borrow_raw(this)
    }) else {
        return com::INVALID_ARGUMENT;
    };
    if !desc.root.is_null() && !unsafe { root::belongs_to(desc.root, &device) } {
        return com::INVALID_ARGUMENT;
    }
    if !out.is_null() {
        unsafe { out.write(std::ptr::null_mut()) };
    }
    match unsafe { graphics_record(desc) } {
        Ok(record) => {
            let error = match record.pipeline(&device) {
                Ok(_) if out.is_null() => return com::FALSE,
                Ok(program) => return unsafe { super::publish_graphics(device, program, desc.root, out) },
                Err(error) => error,
            };
            if native_miss::enabled() {
                for stage in &record.stages {
                    native_miss::record("graphics-stage", stage.hash.to_be_bytes(), &[
                        &(stage.index as u32).to_le_bytes(), stage.raw_code, stage.metadata,
                    ]);
                }
                let ids: Vec<_> = record.stages.iter().flat_map(|s| s.hash.to_be_bytes()).collect();
                unsafe { root::with_payload(desc.root, |signature| {
                    native_miss::record("graphics-recipe", ids.get(..16).and_then(|id| id.try_into().ok()).unwrap_or_default(), &[
                        &ids, record.registers, record.raw_inputs, signature, error.to_string().as_bytes(),
                    ]);
                }) };
            }
            report(&GRAPHICS_MISSES, |calls| {
                let hashes: Vec<_> = record
                    .stages
                    .iter()
                    .map(|stage| (stage.index, format!("{:032x}", stage.hash), stage.code.len()))
                    .collect();
                let state = record.state;
                let elements: Vec<_> = state
                    .inputs
                    .iter()
                    .map(|input| (input.semantic, input.fields))
                    .collect();
                eprintln!(
                    "oldwolf native graphics recipe unavailable | slot=57 calls={calls} registers={} targets={:?} depth={} topology={} samples={} mask={:#x} inputs={elements:?} stages={hashes:?} | {error:#}",
                    record.registers.len(),
                    state.targets,
                    state.depth,
                    state.topology,
                    state.samples,
                    state.sample_mask,
                );
            });
            crate::status::pipeline_miss("graphics recipe", &format!("{error:#}"));
            com::NOT_IMPLEMENTED
        }
        Err(error) => {
            report(&GRAPHICS_MISSES, |calls| {
                eprintln!(
                    "oldwolf native graphics record rejected | slot=57 calls={calls} | {error:#}"
                );
            });
            crate::status::pipeline_miss("graphics record", &format!("{error:#}"));
            com::INVALID_ARGUMENT
        }
    }
}

pub(super) unsafe fn native_lut_fixture(
    device: This,
    root: This,
    code: &[u8],
    out: *mut This,
) -> HResult {
    let mut packet = [0u8; 0x1c];
    packet[0xc..0x12].copy_from_slice(&[8, 0, 8, 0, 1, 0]);
    packet[0x18..].copy_from_slice(&0x138cu32.to_le_bytes());
    let mut hash = [0u8; 20];
    hash[4..].copy_from_slice(&LUT_HASH);
    let mut meta = [0u8; 0x18 + 4 * 32 + 20];
    meta[..4].copy_from_slice(&0x403u32.to_le_bytes());
    meta[8..12].copy_from_slice(&((code.len() / 4) as u32).to_le_bytes());
    for (i, kind) in [0, 3, 2, 2].into_iter().enumerate() {
        let at = 0x18 + i * 32;
        meta[at] = 0x41;
        meta[at + 4] = kind;
        meta[at + 5] = 3;
        meta[at + 8..at + 12].copy_from_slice(&(8 * i as u32).to_le_bytes());
        meta[at + 21..at + 23].copy_from_slice(&[5, 1]);
    }
    let end = 0x18 + 4 * 32;
    meta[end] = 0x43;
    meta[end + 4..].copy_from_slice(&LUT_HASH);
    let span = |bytes: &[u8]| Span {
        data: bytes.as_ptr(),
        bytes: bytes.len(),
    };
    let desc = Compute {
        root,
        packet: span(&packet),
        shader_hash: span(&hash),
        stage: Stage {
            instructions: span(code),
            resources: span(&meta),
        },
    };
    type Native = unsafe extern "system" fn(This, *const Compute, *const Iid, *mut This) -> HResult;
    let native: Native = unsafe { super::super::abi_method(device, 67) };
    unsafe { native(device, &desc, &super::IID, out) }
}

pub(in crate::direct) unsafe fn graphics_fixture(
    device: This,
    root: This,
    pair: raster::Pair,
    artifacts: &std::path::Path,
    out: *mut This,
) -> Result<HResult> {
    let (vertex, pixel, input) = match pair {
        raster::Pair::Blit => (
            ("58d926085fca4999", 0x903b71572235f771cc3d56d82dca4eb0u128),
            ("edc1cad8ffb79bc9", 0xb8e1f7f9f90f9d2198eca2e382969b5a),
            &[
                ("POSITION", 0, 6, 0),
                ("COLOR", 0, 2, 12),
                ("TEXCOORD", 0, 16, 28),
            ][..],
        ),
        raster::Pair::Textured => (
            ("bbc8a9d9207f6dcf", 0x308b965087836edd646c9f5c7f5cc7cb),
            ("82ba5eae46a856a4", 0xb9d0c2083ec690dab6af2622bf50dfc8),
            &[("COLOR", 0, 2, 0), ("POSITION", 0, 16, 16)][..],
        ),
        raster::Pair::Batch => (
            ("5b78f46254d0a0f7", 0xbf0eb1bc20af581caf235b87a1858e05),
            ("013b71326830b11b", 0x1f829a30c7dcd31e255b2d9a84467647),
            &[
                ("COLOR", 0, 2, 0),
                ("COLOR", 1, 2, 16),
                ("POSITION", 0, 16, 32),
            ][..],
        ),
    };
    let code =
        [pixel, vertex].map(|(name, _)| std::fs::read(artifacts.join(format!("{name}.gfx10"))));
    let [pixel_code, vertex_code] = code;
    let code = [
        pixel_code.context("read fixture pixel instructions")?,
        vertex_code.context("read fixture vertex instructions")?,
    ];
    let meta = [pixel, vertex].map(|(_, hash)| {
        let mut bytes = [0; 36];
        bytes[0] = 2;
        bytes[4] = (bytes.len() - 12) as u8;
        bytes[16] = 0x43;
        bytes[20..36].copy_from_slice(&hash.to_be_bytes());
        bytes
    });
    let mut meta = meta;
    for (metadata, instructions) in meta.iter_mut().zip(&code) {
        metadata[8..12].copy_from_slice(&((instructions.len() / 4) as u32).to_le_bytes());
    }
    let span = |data: &[u8]| Span {
        data: data.as_ptr(),
        bytes: data.len(),
    };
    let mut stages = [Stage {
        instructions: span(&[]),
        resources: span(&[]),
    }; 7];
    for index in 0..2 {
        stages[index] = Stage {
            instructions: span(&code[index]),
            resources: span(&meta[index]),
        };
    }
    let mut registers = [0; 0xd4];
    registers[0x7c..0x80].copy_from_slice(&0x00cc0010u32.to_le_bytes());
    registers[0xcc] = 15;
    if pair != raster::Pair::Blit {
        registers[0xd0..0xd4].copy_from_slice(&((1u32 << 30) | (5 << 8) | 4).to_le_bytes());
    }
    let mut state = vec![0; 0x50];
    state[0x10] = 28;
    state[0x1c..0x20].fill(255);
    state[0x24..0x29].copy_from_slice(&[19, 1, 3, 0, 1]);
    state[0x4c] = input.len() as u8;
    for &(name, index, format, offset) in input {
        state.extend_from_slice(&((name.len() + 1) as u32).to_le_bytes());
        state.extend_from_slice(name.as_bytes());
        state.push(0);
        for field in [index, format, 0, offset, 0, 0u32] {
            state.extend_from_slice(&field.to_le_bytes());
        }
    }
    let desc = Graphics {
        root,
        registers: span(&registers),
        input_layout: span(&state),
        stages,
    };
    type Create =
        unsafe extern "system" fn(This, *const Graphics, *const Iid, *mut This) -> HResult;
    let create: Create = unsafe { super::super::abi_method(device, 57) };
    Ok(unsafe { create(device, &desc, &super::IID, out) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wraps_native_compute_packet_for_the_existing_compiler() {
        let mut packet = [0u8; 28];
        packet[12..18].copy_from_slice(&[8, 0, 4, 0, 2, 0]);
        let mut meta = [0u8; 24];
        meta[8..12].copy_from_slice(&1u32.to_le_bytes());
        let code = [0, 0, 0x81, 0xbf];
        let container = compute_container(&packet, &code, &meta).unwrap();
        let container = victory_shader::Container::parse(&container).unwrap();
        let programs = victory_shader::native_programs(
            container.part(victory_shader::FourCC::DXIL).unwrap().data,
        ).unwrap();
        assert_eq!(programs[0].code, code);
        let victory_shader::native::StageIo::Cs(io) = &programs[0].io else { panic!("expected compute"); };
        assert_eq!(io.threads, [8, 4, 2]);
        assert!(compute_container(&packet, &[], &meta).is_err());
    }

    #[test]
    fn native_graphics_input_rejects_truncated_and_unterminated_elements() {
        let mut state = vec![0; 0x50];
        state[0x10] = 28;
        state[0x24..0x26].copy_from_slice(&[20, 1]);
        state[0x26] = 3;
        state[0x28] = 1;
        state[0x4c] = 1;
        state.extend_from_slice(&9u32.to_le_bytes());
        state.extend_from_slice(b"POSITION\0");
        for value in [0u32, 6, 0, 0, 0, 0] {
            state.extend_from_slice(&value.to_le_bytes());
        }
        let shape = graphics_state(&state).unwrap();
        assert_eq!(shape.targets, [28]);
        assert_eq!(shape.depth, 20);
        assert_eq!(shape.inputs[0].semantic, "POSITION");
        assert_eq!(shape.inputs[0].fields[1], 6);
        for end in 0..state.len() {
            assert!(graphics_state(&state[..end]).is_err());
        }
        state[0x50 + 4 + 8] = b'X';
        assert!(graphics_state(&state).is_err());
    }

    #[test]
    fn native_graphics_hash_uses_record_boundaries_and_declared_code_size() {
        let hash = 0x903b71572235f771cc3d56d82dca4eb0u128;
        let mut metadata = [0; 16 + 32 + 20];
        metadata[0] = 2;
        metadata[4] = (metadata.len() - 12) as u8;
        metadata[8] = 2;
        metadata[16] = 0x41;
        metadata[20] = 0x43;
        metadata[48] = 0x43;
        metadata[52..].copy_from_slice(&hash.to_be_bytes());
        let (digest, bytes) = graphics_stage(&metadata, &[0; 12]).unwrap().unwrap();
        assert_eq!(digest, hash);
        assert_eq!(bytes.len(), 8);
        assert!(graphics_stage(&metadata, &[0; 7]).is_err());
        assert!(graphics_stage(&metadata[..metadata.len() - 1], &[0; 8]).is_err());
    }

    #[test]
    fn extended_native_graphics_registers_decode_mrt_stencil_bias_and_dual_src() {
        let mut regs = vec![0u8; 464];
        let mut put = |off: usize, val: u32| regs[off..off + 4].copy_from_slice(&val.to_le_bytes());
        // Extended layout: tail offset at 0x28 = 0x170 -> context base = 0xc8.
        put(0x28, 0x0044_0170);
        put(0xc8, 0x0602_01bc);
        // CB_COLOR_CONTROL at base+0x08 (0xd0): MODE=1, ROP3=0xcc.
        put(0xd0, 0x00cc_0010);
        // PA_CL_CLIP_CNTL at base+0x28 (0xf0): ZCLIP near+far disable (DepthClipEnable=false).
        put(0xf0, 0x0c08_0000);
        // PA_SU_SC_MODE_CNTL at base+0x2c (0xf4): cull back (2), CW.
        put(0xf4, 0x0020_1a42);
        // Depth bias: clamp=0.5, scale=16.0 (-> slope 1.0), offset=2.0 (-> bias 2).
        put(0x100, 0.5f32.to_bits());
        put(0x104, 16.0f32.to_bits());
        put(0x108, 2.0f32.to_bits());
        // DB_DEPTH_CONTROL at base+0x44 (0x10c): stencil=1, z_en=1, z_wr=0, zfunc=6(GE), bf=1, sfunc=7(ALWAYS), sfunc_bf=3(LE).
        put(0x10c, 0x0030_07e3);
        // DB_STENCIL_CONTROL at base+0x48 (0x110): front fail=0(KEEP) zpass=3(REPLACE) zfail=1(ZERO); back fail=0 zpass=8(INCR_WRAP) zfail=7(INVERT).
        put(0x110, 0x0078_0130);
        // DB_STENCILREFMASK at base+0x4c (0x114): read_mask=0xff, write_mask=0xf8.
        put(0x114, 0x01f8_ff00);
        // CB_TARGET_MASK at base+0x58 (0x120): RT0=0xf, RT1=0x7.
        put(0x120, 0x0000_007f);
        // CB_BLEND0_CONTROL at base+0x5c (0x124): enabled, separate alpha, src=1(ONE) dst=15(SRC1_COLOR), asrc=1 adst=17(SRC1_ALPHA).
        put(0x124, (1 << 30) | (1 << 29) | 1 | (15 << 8) | (1 << 16) | (17 << 24));
        // CB_BLEND1_CONTROL at base+0x60 (0x128): disabled.
        put(0x128, 0x8000_0000);

        let native = NativeGraphics {
            registers: &regs,
            state: GraphicsState {
                targets: &[28, 10],
                depth: 45,
                topology: 3,
                samples: 1,
                sample_mask: u32::MAX,
                inputs: Vec::new(),
            },
            stages: Vec::new(),
            raw_inputs: &[],
        };
        let desc = native.graphics_desc(&[], None, false).unwrap();
        assert_eq!(desc.formats, vec![28, 10]);
        assert_eq!(desc.blend[1], 1); // independent blend enabled
        // RT0: enabled, ONE (2), SRC1_COLOR (16), ADD (1), ONE (2), SRC1_ALPHA (18), ADD (1), mask=0xf
        assert_eq!(&desc.blend[2..12], &[1, 0, 2, 16, 1, 2, 18, 1, 4, 0xf]);
        // RT1: disabled, mask=0x7
        assert_eq!(&desc.blend[12..22], &[0, 0, 2, 1, 1, 2, 1, 1, 4, 0x7]);
        // Raster: cull back (3), bias=2, clamp=0.5, slope=1.0, depth_clip=0
        assert_eq!(desc.raster[1], 3);
        assert_eq!(desc.raster[3], 2);
        assert_eq!(desc.raster[4], 0.5f32.to_bits());
        assert_eq!(desc.raster[5], 1.0f32.to_bits());
        assert_eq!(desc.raster[6], 0);
        // Depth & Stencil: z_en=1, z_wr=0, GE(7), stencil=1, mask=0xf8ff, front=[KEEP(1), ZERO(2), REPLACE(3), ALWAYS(8)], back=[KEEP(1), INVERT(6), INCR(7), LE(4)]
        assert_eq!(desc.depth, [1, 0, 7, 1, 0xf8ff, 1, 2, 3, 8, 1, 6, 7, 4]);

        // Verify RectList topology type 19 (0x13) is preserved without 4-bit truncation.
        let mut rect_state = vec![0u8; 0x50];
        rect_state[0x10] = 28;
        rect_state[0x25] = 1;
        rect_state[0x26] = 19;
        rect_state[0x28] = 1;
        let parsed = graphics_state(&rect_state).unwrap();
        assert_eq!(parsed.topology, 19);
        let rect_native = NativeGraphics {
            registers: &regs,
            state: parsed,
            stages: Vec::new(),
            raw_inputs: &rect_state,
        };
        assert_eq!(rect_native.graphics_desc(&[], None, false).unwrap().topology, 19);
    }
}

pub(crate) fn replay_native_graphics(capture: &std::path::Path, archive: &std::path::Path) -> Result<()> {
    use std::{
        collections::{BTreeMap, HashMap, HashSet},
        fs,
        path::PathBuf,
        sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}},
    };
    use victory_shader::native::HwStage;

    use replay::record;
    let mut inputs = Vec::new();
    for entry in fs::read_dir(capture)? {
        let entry = entry?;
        if entry.path().extension().is_some_and(|ext| ext == "owmiss") {
            inputs.push(entry.path());
        }
    }
    inputs.sort_unstable();
    super::super::shader_archive::start(archive.to_owned());
    type FoundStage = (HwStage, Arc<[u8]>);
    let mut original = HashMap::<[u8; 16], Option<FoundStage>>::new();
    let mut seen_stage = HashSet::new();
    let mut stage_counts = [0usize; 3];
    for input in &inputs {
        if !input.file_name().is_some_and(|name| name.to_string_lossy().starts_with("graphics-stage-")) {
            continue;
        }
        let bytes = fs::read(input)?;
        let (hash, fields) = record(&bytes)?;
        ensure!(fields.len() == 3, "bad graphics stage fields");
        let code_size = read_u32(fields[2], 8)? as usize * 4;
        let code = fields[1].get(..code_size).context("truncated captured instruction span")?;
        if !seen_stage.insert((hash, blake3::hash(code), blake3::hash(fields[2]))) {
            continue;
        }
        let legacy = super::super::shader_archive::stage(hash, code);
        let stage = match legacy {
            Ok(found) => {
                stage_counts[0] += 1;
                Some(found)
            }
            Err(_) => match super::super::shader_archive::stage_with_metadata(hash, code, Some(fields[2])) {
                Ok(found) => {
                    stage_counts[1] += 1;
                    Some(found)
                }
                Err(_) => {
                    stage_counts[2] += 1;
                    None
                }
            },
        };
        original
            .entry(hash)
            .and_modify(|current| {
                if *current != stage {
                    *current = None;
                }
            })
            .or_insert(stage);
    }
    println!("oldwolf captured graphics stages | identities={} exact={} specialized={} rejected={}",
        original.len(), stage_counts[0], stage_counts[1], stage_counts[2]);

    let mut stages = HashMap::<[u8; 32], Arc<[u8]>>::new();
    let mut catalog = HashMap::new();
    let mut reasons = BTreeMap::<String, usize>::new();
    let mut recipes = 0;
    for input in inputs {
        if !input.file_name().is_some_and(|name| name.to_string_lossy().starts_with("graphics-recipe-")) {
            continue;
        }
        recipes += 1;
        let result = (|| -> Result<()> {
            let bytes = fs::read(input)?;
            let (_, fields) = record(&bytes)?;
            ensure!(matches!(fields.len(), 3 | 5), "bad graphics recipe fields");
            if fields.len() == 5 { root::check_capture(fields[3])?; }
            let mut vertex = None;
            let mut pixel = None;
            let mut mesh = false;
            ensure!(fields[0].len().is_multiple_of(16), "malformed captured stage list");
            for id in fields[0].chunks_exact(16) {
                let id: [u8; 16] = id.try_into()?;
                let (stage, code) = original.get(&id).and_then(Option::as_ref)
                    .context("captured stage missing or ambiguous")?;
                match stage {
                    HwStage::Vs | HwStage::Ms if vertex.is_none() => {
                        vertex = Some(code);
                        mesh = *stage == HwStage::Ms;
                    }
                    HwStage::Ps if pixel.is_none() => pixel = Some(code),
                    _ => anyhow::bail!("unsupported captured stage combination"),
                }
            }
            let vertex = vertex.context("missing captured vertex or mesh stage")?;
            let native = NativeGraphics {
                registers: fields[1], state: graphics_state(fields[2])?, stages: Vec::new(), raw_inputs: fields[2],
            };
            let desc = native.graphics_desc(vertex, pixel.map(Arc::as_ref), mesh)?;
            let key = raster::native::key(&desc);
            if let std::collections::hash_map::Entry::Vacant(entry) = catalog.entry(key) {
                let recorded = raster::native::make_recorded(key, &desc)?;
                for code in std::iter::once(vertex).chain(pixel) {
                    stages.entry(*blake3::hash(code).as_bytes()).or_insert_with(|| code.clone());
                }
                entry.insert(recorded);
            }
            Ok(())
        })();
        if let Err(error) = result {
            *reasons.entry(error.to_string()).or_default() += 1;
        }
    }
    let candidates = catalog.len();
    let programs: Vec<_> = stages.into_iter().collect();
    println!("oldwolf captured graphics recipes | inputs={recipes} unique_candidates={candidates} shaders={} reasons={reasons:?}",
        programs.len());
    let dir: PathBuf = super::shader_cache_directory()?.join("native");
    let next = AtomicUsize::new(0);
    let translated = Mutex::new(HashSet::new());
    let failures = Mutex::new(BTreeMap::<String, usize>::new());
    let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
    let workers = std::env::var("OLDWOLF_PRECOMPILE_JOBS").ok().and_then(|n| n.parse::<usize>().ok())
        .unwrap_or(cores).clamp(1, cores);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let (next, programs, dir, translated, failures) = (&next, &programs, &dir, &translated, &failures);
            scope.spawn(move || loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some((hash, code)) = programs.get(index) else { break };
                match super::super::bindless::Prepared::load_unthrottled(dir, code) {
                    Ok(_) => { translated.lock().unwrap().insert(*hash); }
                    Err(error) => {
                        let reason = error.strip_prefix("GFX10 code at ")
                            .and_then(|reason| reason.split_once(": ").map(|(_, message)| message))
                            .unwrap_or(&error);
                        let reason = reason.split(" (block ").next().unwrap_or(reason);
                        let reason = reason.split(" (node ").next().unwrap_or(reason);
                        *failures.lock().unwrap().entry(reason.to_owned()).or_default() += 1;
                    }
                }
            });
        }
    });
    let translated = translated.into_inner().unwrap();
    let failures = failures.into_inner().unwrap();
    let mut ready = 0;
    for recipe in catalog.values() {
        if translated.contains(&recipe.vs_hash) && recipe.ps_hash.is_none_or(|hash| translated.contains(&hash)) {
            raster::precompile::record_pso(recipe);
            ready += 1;
        }
    }
    println!("oldwolf captured graphics translation | translated={}/{} complete_recipes={ready}/{candidates} reasons={failures:?}",
        translated.len(), programs.len());
    Ok(())
}
