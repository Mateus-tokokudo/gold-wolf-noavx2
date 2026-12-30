//! `mesh-paths <shaders.rpf | folder> [table.tsv]`: how each unique mesh
//! program of an archive would be drawn, by the first and by the second
//! translation, and what keeps the rest on the compute replay.
//! `OLDWOLF_CENSUS_THREADS` sets the threads (2).

use std::{
    collections::{BTreeMap, HashSet},
    path::Path,
    sync::{Mutex, atomic::{AtomicUsize, Ordering}},
};

use anyhow::Result;
use victory_shader::native::HwStage;

use super::{MeshSelection, copies::Copies};
use crate::spirv;

fn path(container: &[u8], v2: bool) -> (String, String) {
    let mut sampler = |_: [u32; 4]| 0;
    let made = spirv::with_v2(v2, || {
        spirv::with_wave_sections(true, || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| spirv::lower::compile(container, &mut sampler)))
        })
    });
    let why = spirv::take_mesh_note();
    match made {
        Err(_) => ("none".into(), "the translator stopped".into()),
        Ok(Err(error)) => ("none".into(), error),
        Ok(Ok(program)) => match program.mesh.map(|m| m.selection) {
            None => ("replay".into(), why),
            Some(MeshSelection::Direct) => ("vertex".into(), "one group per meshlet".into()),
            Some(MeshSelection::DirectMod) => ("vertex".into(), "groups wrap around the meshlets".into()),
            Some(MeshSelection::List(_)) => ("vertex".into(), "list".into()),
            Some(MeshSelection::FlaggedList { .. }) => ("vertex".into(), "list behind a flag".into()),
            Some(MeshSelection::Copies(Copies { lists: Some(_), .. })) => ("vertex".into(), "copies, with lists".into()),
            Some(MeshSelection::Copies(_)) => ("vertex".into(), "copies".into()),
        },
    }
}

pub fn run(input: &Path, table: Option<&Path>) -> Result<()> {
    let mut inputs: Vec<(String, Vec<u8>)> = Vec::new();
    if input.is_file() {
        let file = std::fs::read(input)?;
        inputs.extend(spirv::sgd5_containers(&file).filter(|(_, bytes)| spirv::lower::peek_stage(bytes) == Some(HwStage::Ms)));
    } else {
        for entry in std::fs::read_dir(input)? {
            let path = entry?.path();
            if path.extension().is_some_and(|ext| ext == "xbox-dxbc" || ext == "dxbc") {
                inputs.push((path.file_stem().unwrap_or_default().to_string_lossy().into_owned(), std::fs::read(&path)?));
            }
        }
    }
    let mut seen = HashSet::new();
    let inputs: Vec<_> = inputs
        .into_iter()
        .map(|(name, bytes)| (name, blake3::hash(&bytes), bytes))
        .filter(|(_, hash, _)| seen.insert(*hash))
        .collect();
    let threads = std::env::var("OLDWOLF_CENSUS_THREADS").ok().and_then(|n| n.parse().ok()).unwrap_or(2);
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::with_capacity(inputs.len()));
    std::thread::scope(|scope| -> Result<()> {
        for _ in 0..threads {
            std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(scope, || {
                spirv::note_meshes(true);
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some((_, _, bytes)) = inputs.get(k) else { break };
                    let found = [path(bytes, false), path(bytes, true)];
                    rows.lock().unwrap().push((k, found));
                }
            })?;
        }
        Ok(())
    })?;
    let mut rows = rows.into_inner().unwrap();
    rows.sort_unstable();
    println!("mesh paths | unique mesh programs {}", inputs.len());
    for (which, name) in ["first translation", "second translation"].iter().enumerate() {
        let mut classes = BTreeMap::<(String, String), Vec<usize>>::new();
        for (k, found) in &rows {
            // Places in the program are for the table.
            let (path, why) = &found[which];
            let why = why.split(' ').filter(|word| !word.starts_with("0x")).collect::<Vec<_>>().join(" ");
            classes.entry((path.clone(), why)).or_default().push(*k);
        }
        let on = |path: &str| classes.iter().filter(|c| c.0.0 == path).map(|c| c.1.len()).sum::<usize>();
        println!("{name}: vertex path {}, replay {}, not drawn {}", on("vertex"), on("replay"), on("none"));
        let mut classes: Vec<_> = classes.into_iter().collect();
        classes.sort_by_key(|(_, programs)| std::cmp::Reverse(programs.len()));
        for ((path, why), programs) in classes {
            let some: Vec<_> =
                programs.iter().take(3).map(|&k| format!("{} {}", &inputs[k].1.to_hex()[..16], inputs[k].0)).collect();
            println!("  {:5} {path} | {why} | {}", programs.len(), some.join(", "));
        }
    }
    if let Some(table) = table {
        let mut text = String::from("key\tname\tfirst\twhy\tsecond\twhy\n");
        for (k, [(a, b), (c, d)]) in &rows {
            text += &format!("{}\t{}\t{a}\t{b}\t{c}\t{d}\n", &inputs[*k].1.to_hex()[..32], inputs[*k].0);
        }
        std::fs::write(table, text)?;
    }
    Ok(())
}
