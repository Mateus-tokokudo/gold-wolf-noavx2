//! Offline replay uses the same variant selection and cache writer as creation.
use super::{read_u32, root};
use crate::direct::bindless::{Prepared, build_stamp};
use anyhow::{Context, Result, ensure};
use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
};

pub(super) fn record(bytes: &[u8]) -> Result<([u8; 16], Vec<&[u8]>)> {
    ensure!(bytes.starts_with(b"OWM1"), "unknown miss capture format");
    let id = bytes
        .get(4..20)
        .context("missing capture identity")?
        .try_into()?;
    let count = read_u32(bytes, 20)? as usize;
    ensure!((1..=5).contains(&count), "bad miss field count");
    let mut cursor = 24 + 4 * count;
    let mut fields = Vec::with_capacity(count);
    for index in 0..count {
        let next = cursor
            .checked_add(read_u32(bytes, 24 + 4 * index)? as usize)
            .context("field overflow")?;
        fields.push(bytes.get(cursor..next).context("truncated miss field")?);
        cursor = next;
    }
    ensure!(cursor == bytes.len(), "trailing capture bytes");
    Ok((id, fields))
}

fn group(reason: &str) -> &str {
    let reason = reason
        .strip_prefix("GFX10 code at ")
        .and_then(|s| s.split_once(": "))
        .map_or(reason, |p| p.1);
    reason
        .split(" (block ")
        .next()
        .unwrap()
        .split(" (node ")
        .next()
        .unwrap()
}

pub(crate) fn validate(program: &Prepared) -> Result<()> {
    use std::io::Write;
    let words = &program.words;
    ensure!(!words.is_empty(), "empty SPIR-V module");
    let mut file = tempfile::Builder::new().suffix(".spv").tempfile()?;
    let bytes: Vec<_> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    file.write_all(&bytes)?;
    let mut validator = std::process::Command::new("spirv-val");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        validator.creation_flags(CREATE_NO_WINDOW);
    }
    let output = validator
        .args(["--target-env", "vulkan1.3"])
        .arg(file.path())
        .output()?;
    ensure!(
        output.status.success(),
        "spirv-val: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(())
}

pub(crate) struct Replay<'a> {
    pub(crate) variant: Option<&'a crate::direct::shader_archive::ComputeVariant>,
    pub(crate) selected: &'a std::cell::Cell<&'static str>,
    pub(crate) check: bool,
}

pub(crate) fn run(capture: &Path, archive: Option<&Path>) -> Result<()> {
    let start = std::time::Instant::now();
    ensure!(
        std::env::var_os("OLDWOLF_SHADER_DIR").is_some_and(|s| !s.is_empty()),
        "set OLDWOLF_SHADER_DIR to a fresh cache directory"
    );
    let incremental = std::env::var_os("OLDWOLF_REPLAY_INCREMENTAL").is_some_and(|v| v == "1");
    ensure!(
        incremental || std::env::var_os("OLDWOLF_TRANSLATION_CACHE_OVERLAY")
            .is_none_or(|v| v.is_empty() || v == "0"),
        "unset cache overlays for cold replay"
    );
    let dir = super::super::shader_cache_directory()?.join("native");
    let mut paths = Vec::new();
    let mut graphics = false;
    for entry in fs::read_dir(capture)? {
        let entry = entry?;
        let path = entry.path();
        if !path.extension().is_some_and(|x| x == "owmiss") {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("compute-recipe-") {
            paths.push(path);
        } else if name.starts_with("graphics-recipe-") {
            graphics = true;
        } else {
            ensure!(
                name.starts_with("graphics-stage-"),
                "unknown capture {name}"
            );
        }
    }
    ensure!(
        !paths.is_empty() || graphics,
        "no recipes in {}",
        capture.display()
    );
    ensure!(
        !graphics || archive.is_some(),
        "graphics recipes require a shader archive as second argument"
    );
    let variants = std::env::var_os("OLDWOLF_COMPUTE_ARCHIVE_VARIANT")
        .is_some_and(|v| v == "1" || v == "layout");
    if variants {
        crate::direct::shader_archive::start(
            archive
                .context("compute variants require shaders.rpf")?
                .to_owned(),
        );
    }
    paths.sort_unstable();
    fs::create_dir_all(dir.parent().unwrap())?;
    fs::create_dir(&dir).with_context(|| format!("need a fresh cache at {}", dir.display()))?;
    // Constant sampler slots are line numbers in the primary cache.
    // Seed a private copy before any worker allocates slots.
    if let Some(source) = std::env::var_os("OLDWOLF_REPLAY_SAMPLERS") {
        fs::copy(source, dir.join("samplers.txt")).context("seed replay sampler slots")?;
    }
    let check = variants || std::env::var_os("OLDWOLF_REPLAY_SPIRV_VAL").is_some_and(|v| v == "1");
    let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
    let jobs = std::env::var("OLDWOLF_PRECOMPILE_JOBS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(cores)
        .clamp(1, cores);
    let next = AtomicUsize::new(0);
    let mut rows = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..jobs)
            .map(|_| {
                scope.spawn(|| -> Result<Vec<_>> {
                    let mut rows = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(path) = paths.get(i) else { break };
                        let raw = fs::read(path)?;
                        let (id, fields) =
                            record(&raw).with_context(|| path.display().to_string())?;
                        ensure!(
                            matches!(fields.len(), 1 | 4),
                            "bad compute recipe {}",
                            path.display()
                        );
                        if fields.len() == 4 {
                            root::check_capture(fields[1])?;
                        }
                        let key = blake3::hash(fields[0]).to_hex()[..32].to_owned();
                        let variant = if variants {
                            crate::direct::shader_archive::compute_variant(id, fields[0])?
                        } else {
                            None
                        };
                        let selected = std::cell::Cell::new("live");
                        let reason = match Prepared::load_program(
                            &dir,
                            fields[0],
                            false,
                            Some(Replay { variant: variant.as_ref(), selected: &selected, check }),
                        ) {
                            Ok(p) => {
                                ensure!(
                                    p.stage == 2 && p.cached_path().is_some(),
                                    "invalid compute cache {key}"
                                );
                                None
                            }
                            Err(e) => Some(e),
                        };
                        rows.push((
                            i,
                            key,
                            u128::from_be_bytes(id),
                            fields.len() == 1,
                            variant.is_some(),
                            selected.get(),
                            reason,
                        ));
                    }
                    Ok(rows)
                })
            })
            .collect();
        let mut all = Vec::new();
        for worker in workers {
            all.extend(worker.join().expect("replay worker")?);
        }
        Ok::<_, anyhow::Error>(all)
    })?;
    rows.sort_by_key(|row| row.0);
    let mut groups = BTreeMap::new();
    let mut refused = 0;
    let mut legacy = 0;
    let mut reused = 0;
    let mut tsv = String::from("container\tidentity\tresult\tcapture\tprogram\n");
    let mut matched = 0;
    let mut programs = BTreeMap::new();
    for (i, key, id, old, found, selected, reason) in &rows {
        if reason.is_none() {
            *programs.entry(selected).or_insert(0usize) += 1;
            reused += usize::from(*selected == "cached");
        }
        if *found {
            matched += 1;
        }
        use std::fmt::Write;
        if *old {
            legacy += 1;
        }
        if let Some(e) = reason {
            *groups.entry(group(e)).or_insert(0usize) += 1;
            refused += 1;
        }
        writeln!(
            tsv,
            "{key}\t{id:032x}\t{}\t{}\t{selected}",
            reason
                .as_deref()
                .unwrap_or("ok")
                .replace(['\r', '\n', '\t'], " "),
            paths[*i].file_name().unwrap().to_string_lossy()
        )?;
    }
    fs::write(dir.parent().unwrap().join("replay.tsv"), tsv)?;
    println!(
        "compute captured={} legacy={} archive_matches={matched} ready={} refused={} stamp={:016x} validated={} seconds={:.3}",
        rows.len(),
        legacy,
        rows.len() - refused,
        refused,
        build_stamp(),
        if check { rows.len() - refused - reused } else { 0 },
        start.elapsed().as_secs_f64()
    );
    println!("ready by program {programs:?}");
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|p| std::cmp::Reverse(p.1));
    for (reason, n) in groups {
        println!("{n:5} {reason}");
    }
    if graphics {
        super::replay_native_graphics(capture, archive.unwrap())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strict_framing() {
        let mut b = b"OWM1".to_vec();
        b.extend([7; 16]);
        b.extend(4u32.to_le_bytes());
        for n in [1u32, 0, 0, 2] {
            b.extend(n.to_le_bytes());
        }
        b.extend(b"abc");
        for i in 0..b.len() {
            assert!(record(&b[..i]).is_err());
        }
        assert_eq!(record(&b).unwrap().1, [&b"a"[..], b"", b"", b"bc"]);
        b.push(0);
        assert!(record(&b).is_err());
        b[20..24].fill(255);
        assert!(record(&b).is_err());
    }
}
