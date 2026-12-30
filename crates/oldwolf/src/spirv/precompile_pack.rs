//! Build- and input-specific list of GPU-independent compute artifacts.

use std::{io::Write, path::{Path, PathBuf}};

use anyhow::{Context, Result, anyhow, ensure};

use crate::direct::bindless::{Prepared, build_stamp};

const INDEX: &str = "pretranslated-compute.txt";
const FORMAT: &str = "OLDWOLF-COMPUTE-1";

pub(super) struct Translation {
    pub total: usize,
    pub ok: usize,
    pub failed: usize,
    pub other: usize,
}

pub(super) struct ComputeJob {
    pub hash: Option<String>,
    pub words: usize,
    source: Source,
}

enum Source {
    Prepared(Prepared),
    Cached(PathBuf),
}

impl ComputeJob {
    pub fn translated(program: Prepared, hash: Option<String>) -> Self {
        let words = program.word_count();
        Self { hash, words, source: Source::Prepared(program) }
    }

    pub fn load_words(&self) -> Result<Vec<u32>, String> {
        match &self.source {
            Source::Prepared(program) => program.load_words(),
            Source::Cached(path) => Prepared::read_cached_words(path, self.words),
        }
    }
}

fn input_hash(input: &Path) -> Result<blake3::Hash> {
    // The packaged mode targets a game archive or one explicitly named
    // container. Existing dump-directory precompile still accepts loose files.
    let path = if input.is_dir() { input.join("shaders.rpf") } else { input.to_owned() };
    let file = std::fs::File::open(&path).with_context(|| format!("open {}", path.display()))?;
    Ok(blake3::Hasher::new().update_reader(std::io::BufReader::new(file))?.finalize())
}

pub(super) fn write(cache: &Path, input: &Path, translated: &Translation, jobs: &[ComputeJob]) -> Result<()> {
    let path = cache.join(INDEX);
    let mut file = tempfile::NamedTempFile::new_in(cache)?;
    writeln!(
        file, "{FORMAT} {} {} {} {} {} {} {} {}",
        build_stamp(), super::compute_profile(), input_hash(input)?, translated.total, translated.ok,
        translated.failed, translated.other, jobs.len(),
    )?;
    for job in jobs {
        let hash = job.hash.as_deref().context("translation pack missing compute hash")?;
        ensure!(
            matches!(&job.source, Source::Prepared(program) if program.cached_path().is_some()),
            "compute program {hash} was not written to disk",
        );
        writeln!(file, "{hash} {}", job.words)?;
    }
    file.as_file().sync_all()?;
    file.persist(&path).with_context(|| format!("publish {}", path.display()))?;
    Ok(())
}

pub(super) fn read(cache: &Path, input: &Path) -> Result<(Translation, Vec<ComputeJob>)> {
    let path = cache.join(INDEX);
    let text = std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
    let mut lines = text.lines();
    let mut header = lines.next().context("empty translation index")?.split_ascii_whitespace();
    ensure!(header.next() == Some(FORMAT), "unknown translation index format");
    ensure!(
        header.next().and_then(|s| s.parse().ok()) == Some(build_stamp()),
        "translation index built with a different shader compiler",
    );
    ensure!(
        header.next().and_then(|s| s.parse().ok()) == Some(super::compute_profile()),
        "translation index built with a different shader profile",
    );
    ensure!(
        header.next() == Some(input_hash(input)?.to_hex().as_str()),
        "translation index built for a different shader archive",
    );
    fn number(field: Option<&str>) -> Result<usize> {
        field.and_then(|value| value.parse().ok()).ok_or_else(|| anyhow!("invalid translation index count"))
    }
    let translated = Translation {
        total: number(header.next())?,
        ok: number(header.next())?,
        failed: number(header.next())?,
        other: number(header.next())?,
    };
    let count = number(header.next())?;
    ensure!(
        header.next().is_none() && count <= translated.ok
            && translated.ok.checked_add(translated.failed).and_then(|n| n.checked_add(translated.other))
                == Some(translated.total),
        "inconsistent translation index counts",
    );
    let mut seen = std::collections::HashSet::new();
    let mut jobs = Vec::new();
    for line in lines {
        let mut row = line.split_ascii_whitespace();
        let hash = row.next().context("missing compute hash")?;
        ensure!(
            hash.len() == 32 && hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                && seen.insert(hash),
            "invalid or duplicate compute hash {hash}",
        );
        let words = number(row.next())?;
        ensure!(
            words >= 5 && words.checked_mul(4).is_some_and(|bytes| i64::try_from(bytes).is_ok())
                && row.next().is_none(),
            "invalid compute size for {hash}",
        );
        jobs.push(ComputeJob {
            hash: Some(hash.to_owned()),
            words,
            source: Source::Cached(cache.join(format!("{hash}.owc"))),
        });
    }
    ensure!(jobs.len() == count, "incomplete translation index");
    Ok((translated, jobs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the packaged compute-list clear shader"]
    fn real_compute_pack_has_no_driver_state() {
        let input = std::env::var_os("OLDWOLF_REAL_CLEAR_FIXTURE").expect("compute-list clear container");
        let input = Path::new(&input);
        let source = tempfile::tempdir().unwrap();
        let relocated = tempfile::tempdir().unwrap();
        let (translation, programs) = super::super::translate_jobs(input, source.path(), 1, true).unwrap();
        assert_eq!(programs.len(), 1);
        write(source.path(), input, &translation, &programs).unwrap();
        let hash = programs[0].hash.as_deref().unwrap();
        for name in [INDEX.to_owned(), format!("{hash}.owc")] {
            std::fs::copy(source.path().join(&name), relocated.path().join(name)).unwrap();
        }
        assert!(!source.path().join("oldwolf-native.vkpso").exists());
        let (loaded, restored) = read(relocated.path(), input).unwrap();
        assert_eq!((loaded.total, loaded.ok, loaded.failed, loaded.other), (1, 1, 0, 0));
        assert_eq!(restored.len(), 1);
        assert_eq!(programs[0].load_words().unwrap(), restored[0].load_words().unwrap());
    }
}

