//! Offline inspection of the title's original mesh instructions.

mod packed;
mod probe;
pub mod vertex;

use std::{
    collections::{BTreeMap, HashSet},
    path::Path,
};

use anyhow::{Context, Result};
use victory_shader::{
    Container, FourCC, gfx10,
    native::{HwStage, NativeProgram, StageIo},
};

pub fn probe() -> Result<()> {
    probe::run()
}

pub fn census(path: &Path, filter: Option<&str>) -> Result<()> {
    let mut seen = HashSet::new();
    let mut profiles = BTreeMap::<_, (u32, String)>::new();
    let mut version_counts = BTreeMap::<_, u32>::new();
    let mut records = 0;
    let mut parsed = 0;
    let mut visit = |name: &str, bytes: &[u8]| {
        if filter.is_some_and(|filter| !name.contains(filter)) {
            return;
        }
        records += 1;
        let Ok(container) = Container::parse(bytes) else {
            return;
        };
        let Some(part) = container
            .part(FourCC::DXIL)
            .or(container.part(FourCC::ACCC))
        else {
            return;
        };
        let kind = part
            .data
            .get(2..4)
            .filter(|_| part.data.get(8..12) == Some(b"DXIL"))
            .map(|kind| u16::from_le_bytes([kind[0], kind[1]]));
        if matches!(kind, Some(13 | 14)) {
            *version_counts.entry(kind.unwrap()).or_default() += 1;
        }
        let Ok(programs) = victory_shader::native_programs(part.data) else {
            return;
        };
        parsed += 1;
        for native in programs
            .into_iter()
            .filter(|native| native.stage == HwStage::Ms)
        {
            if !seen.insert(blake3::hash(bytes)) {
                continue;
            }
            let profile = profile(&native).unwrap_or_else(|error| format!("rejected {error:#}"));
            let entry = profiles
                .entry(profile)
                .or_insert_with(|| (0, name.to_owned()));
            entry.0 += 1;
        }
    };
    if path.is_dir() {
        for entry in path.read_dir()? {
            let path = entry?.path();
            if path
                .extension()
                .is_some_and(|ext| ext == "xbox-dxbc" || ext == "dxbc")
            {
                visit(&path.to_string_lossy(), &std::fs::read(&path)?);
            }
        }
    } else if path
        .extension()
        .is_some_and(|ext| ext == "xbox-dxbc" || ext == "dxbc")
    {
        visit(&path.to_string_lossy(), &std::fs::read(path)?);
    } else {
        let file = std::fs::read(path)?;
        for (name, bytes) in super::sgd5_containers(&file) {
            visit(&name, &bytes);
        }
    }
    println!(
        "oldwolf mesh census | records={records} native-parsed={parsed} unique-mesh={} dxil-mesh={} dxil-amplification={}",
        seen.len(),
        version_counts.get(&13).unwrap_or(&0),
        version_counts.get(&14).unwrap_or(&0)
    );
    for (profile, (count, example)) in profiles {
        println!("{count:6} {profile} [{example}]");
    }
    Ok(())
}

fn profile(native: &NativeProgram) -> Result<String> {
    let StageIo::Ms(io) = &native.io else {
        anyhow::bail!("missing mesh I/O")
    };
    let code = native.patched_code();
    let insts = gfx10::decode(&code)?;
    let barriers = insts
        .iter()
        .filter(|inst| inst.name() == Some("s_barrier"))
        .count();
    let primitive_exports = insts
        .iter()
        .filter(|inst| {
            matches!(
                inst.fields(native.wave64),
                gfx10::Fields::Exp { target: 20, .. }
            )
        })
        .count();
    Ok(format!(
        "wave{} threads={} max={}v/{}p topology={} lds={} barriers={} primitive-exports={} packed7-loads={} checked-exports={}",
        if native.wave64 { 64 } else { 32 },
        io.threads,
        io.max_vertices,
        io.max_primitives,
        io.topology,
        io.lds_bytes,
        barriers,
        primitive_exports,
        if native.wave64 {
            packed::sources(&insts).count()
        } else {
            0
        },
        if native.wave64 {
            packed::bounds_exports(&insts)
        } else {
            0
        }
    ))
}

pub fn inspect(path: &Path) -> Result<()> {
    let bytes = std::fs::read(path)?;
    let container = Container::parse(&bytes)?;
    let part = container
        .part(FourCC::DXIL)
        .or(container.part(FourCC::ACCC))
        .context("missing program part")?;
    let native = victory_shader::native_programs(part.data)?
        .into_iter()
        .find(|native| native.stage == HwStage::Ms)
        .context("missing native mesh stage")?;
    println!("{}", profile(&native)?);
    println!("{:#?}", native.layout);
    for inst in gfx10::decode(&native.patched_code())? {
        println!("{:06x} {}", inst.offset, inst.text(native.wave64));
    }
    Ok(())
}
