//! Associates runtime-specialized GFX10 with the archived stage signature.

use anyhow::{Context, Result, ensure};
use victory_shader::{
    Container, FourCC, ResourceType, RootType, UsedResource,
    native::{HwStage, NativeProgram, StageIo},
};

const LIVE_TAG: &[u8; 4] = b"OWL1";
const IDENTITY_PREFIX: usize = 24;

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_LIVE_GRAPHICS_SHADER_CODE").is_none_or(|value| value != "0"))
}

pub(crate) fn archive_code_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_LIVE_GRAPHICS_ARCHIVE_CODE").is_none_or(|value| value != "0"))
}

pub(crate) fn vs_archive_fallback_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_LIVE_VS_ARCHIVE_FALLBACK").is_none_or(|value| value != "0"))
}

/// True when a runtime-specialized vertex shader reads the hardware vertex
/// buffer table in `s[0:1]` (not a root parameter in `program.layout`) to
/// inline vertex attribute fetches. Vulkan binds vertex inputs through
/// `vkCmdBindVertexBuffers` and the archived VS `StageIo::Vs::inputs`.
fn vs_uses_inline_vbt(program: &NativeProgram, code: &[u8]) -> Result<bool> {
    if program.stage != HwStage::Vs {
        return Ok(false);
    }
    let root_covers_vbt = program.layout.iter().any(|p| {
        if p.sgprs == 0 {
            return false;
        }
        let first = u32::from(program.stage.user_sgpr(p.user_data));
        first < 2
    });
    if root_covers_vbt {
        return Ok(false);
    }
    let insts = victory_shader::gfx10::decode(code)?;
    let reads_s01 = |op: &victory_shader::gfx10::Operand| {
        matches!(op, victory_shader::gfx10::Operand::Scalar { code: c, dwords } if *c < 2 && *dwords > 0)
    };
    for inst in &insts {
        match inst.fields(program.wave64) {
            victory_shader::gfx10::Fields::Sop { src, .. } => {
                if src.iter().any(reads_s01) {
                    return Ok(true);
                }
            }
            victory_shader::gfx10::Fields::Smem { base, soffset, .. } => {
                if reads_s01(&base) || reads_s01(&soffset) {
                    return Ok(true);
                }
            }
            _ => {}
        }
    }
    Ok(false)
}

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

/// The archive supplies the signature and stage ABI. The slot-57 resource
/// records describe which resources the specialized machine code uses.
/// Returns `(program, kept_archived_code)`.
fn recover(container: &Container<'_>, mut program: NativeProgram, code: &[u8], metadata: &[u8]) -> Result<(NativeProgram, bool)> {
    ensure!(matches!(program.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms), "live code is not a graphics stage");
    ensure!(code.len() >= IDENTITY_PREFIX && program.code.get(..IDENTITY_PREFIX) == code.get(..IDENTITY_PREFIX),
        "live shader identity prefix differs");
    ensure!(word(metadata, 0) == Some(2) && word(metadata, 8).is_some_and(|n| n as usize * 4 == code.len()),
        "invalid graphics stage header");
    let end = word(metadata, 4).context("missing graphics resource size")? as usize + 12;
    let bytes = metadata.get(16..end).context("truncated graphics resource records")?;
    let mut used = Vec::new();
    for entry in bytes.chunks(32) {
        match word(entry, 0) {
            Some(0x43) => {
                let archive_hash = container.part(FourCC::HASH).and_then(|part| part.data.get(4..20));
                ensure!(archive_hash.is_some() && archive_hash == entry.get(4..20), "live stage resource hash differs");
                if archive_code_enabled() || (vs_archive_fallback_enabled() && vs_uses_inline_vbt(&program, code)?) {
                    return Ok((program, true));
                }
                program.used = used;
                program.code = code.to_vec();
                if let StageIo::Ps { patches, .. } = &mut program.io {
                    // The title has already applied the specialized exports.
                    patches.clear();
                }
                return Ok((program, false));
            }
            Some(0x42) if entry.len() == 32 => continue,
            Some(0x41) if entry.len() == 32 => {}
            _ => anyhow::bail!("unknown live graphics resource record"),
        }
        let root = match entry[5] {
            0 => RootType::Constants,
            1 => RootType::Descriptor,
            3 => RootType::Table,
            4 => RootType::ImmediateSampler,
            5 => RootType::ResourceHeap,
            6 => RootType::SamplerHeap,
            _ => anyhow::bail!("unknown live graphics root type"),
        };
        let kind = match entry[4] {
            0 => ResourceType::Srv,
            1 => ResourceType::Sampler,
            2 => ResourceType::Cbv,
            3 => ResourceType::Uav,
            _ => anyhow::bail!("unknown live graphics resource type"),
        };
        let table_offset_dwords = word(entry, 8).unwrap();
        let lower_bound = word(entry, 12).unwrap();
        let [mut dwords, user_data, slot] = entry[20..23].try_into().unwrap();
        let root_binding = program.layout.iter().find(|param| {
            if param.root != root || param.slot != slot {
                return false;
            }
            if root == RootType::ImmediateSampler {
                return param.base_register == lower_bound;
            }
            param.user_data == user_data && param.sgprs != 0
        }).context("live graphics resource has a different root binding")?;
        if root == RootType::Constants && u32::from(dwords) > root_binding.sgprs {
            // The slot-57 CBV record stores a four-dword descriptor width.
            // The same slot and SGPR in the root layout declare the constant count.
            ensure!(kind == ResourceType::Cbv && table_offset_dwords == 0 && word(entry, 16) == Some(0)
                && dwords == 4, "unverified live graphics root constant width");
            dwords = root_binding.sgprs as u8;
        }
        let stride = program.used.iter().find(|resource| {
            resource.kind == kind && resource.root == root && resource.lower_bound == lower_bound
                && resource.table_offset_dwords == table_offset_dwords && resource.slot == slot
        }).map_or(0, |resource| resource.stride);
        used.push(UsedResource { kind, root, table_offset_dwords, lower_bound, stride, dwords, user_data, slot });
    }
    anyhow::bail!("live graphics resource hash is missing")
}

pub(crate) fn attach(bytes: &[u8], program: NativeProgram, code: &[u8], metadata: &[u8]) -> Result<(HwStage, Vec<u8>)> {
    let (recovered, result) = attach_recovered(bytes, program, code, metadata)?;
    Ok((recovered.stage, result))
}

pub(crate) fn attach_recovered(bytes: &[u8], program: NativeProgram, code: &[u8], metadata: &[u8]) -> Result<(NativeProgram, Vec<u8>)> {
    let container = Container::parse(bytes)?;
    let (recovered, kept_archived) = recover(&container, program, code, metadata)?;
    let archive_size = word(bytes, 24).context("missing archive size")? as usize;
    if kept_archived {
        return Ok((recovered, bytes[..archive_size].to_vec()));
    }
    let mut result = Vec::with_capacity(archive_size + 12 + code.len() + metadata.len());
    result.extend_from_slice(&bytes[..archive_size]);
    result.extend_from_slice(LIVE_TAG);
    result.extend_from_slice(&(code.len() as u32).to_le_bytes());
    result.extend_from_slice(&(metadata.len() as u32).to_le_bytes());
    result.extend_from_slice(code);
    result.extend_from_slice(metadata);
    Ok((recovered, result))
}

pub(crate) fn specialize(bytes: &[u8], container: &Container<'_>, program: NativeProgram) -> Result<NativeProgram> {
    let archive_size = word(bytes, 24).context("missing archive size")? as usize;
    let trailer = bytes.get(archive_size..).context("invalid archive size")?;
    if !trailer.starts_with(LIVE_TAG) {
        return Ok(program);
    }
    ensure!(enabled(), "live graphics specialization disabled");
    let code_bytes = word(trailer, 4).context("missing live instruction size")? as usize;
    let meta_bytes = word(trailer, 8).context("missing live metadata size")? as usize;
    ensure!(12 + code_bytes + meta_bytes == trailer.len(), "live shader trailer size disagrees");
    let (code, metadata) = trailer[12..].split_at(code_bytes);
    // Relative VGPR instructions depend on the runtime register allocation.
    // The archived register count describes a different machine-code build.
    ensure!(victory_shader::gfx10::decode(code)?.iter().all(|instruction|
        instruction.name().is_none_or(|name| !(name.starts_with("v_movrel") || name == "v_swaprel_b32"))),
        "live graphics code uses relative VGPRs");
    Ok(recover(container, program, code, metadata)?.0)
}
