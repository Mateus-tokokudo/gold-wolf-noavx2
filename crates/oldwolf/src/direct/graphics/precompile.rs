//! Persistent graphics PSO key catalog (`graphics-psos.bin`) and offline
//! precompiler invoked by `oldwolf.exe precompile`.
//!
//! Records translator-independent D3D12 PSO keys (raw DXBC container hashes,
//! input layout elements, ISG1/OSG1 signatures, attachment formats, and state)
//! so recorded keys survive SPIR-V translator updates.

pub(in crate::direct) mod world;

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use anyhow::{Context, Result};
use ash::vk;

use crate::direct::bindless::{self, Prepared};

use super::native::{self, Element, GraphicsRecipe};

const REC_MAGIC: [u8; 4] = *b"OWG1";

#[derive(Clone, Debug)]
pub(crate) struct RecordedGraphicsPso {
    pub(crate) full_key: [u8; 32],
    pub(crate) mesh: bool,
    pub(crate) rect: bool,
    pub(crate) samples: u32,
    pub(crate) vs_hash: [u8; 32],
    pub(crate) ps_hash: Option<[u8; 32]>,
    pub(crate) colors: Vec<u32>,
    pub(crate) dsv: u32,
    pub(crate) inputs: Vec<Element>,
    pub(crate) vs_in_sig: Vec<(u32, String, u32)>,
    pub(crate) vs_out_sig: Vec<(u32, String, u32)>,
    pub(crate) ps_in_sig: Vec<(u32, String, u32)>,
    pub(crate) blend: [u32; 82],
    pub(crate) sample_mask: u32,
    pub(crate) raster: [u32; 11],
    pub(crate) depth: [u32; 13],
    pub(crate) depth_bounds: bool,
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    push_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn push_sig(out: &mut Vec<u8>, sig: &[(u32, String, u32)]) {
    push_u32(out, sig.len() as u32);
    for (reg, name, idx) in sig {
        push_u32(out, *reg);
        push_str(out, name);
        push_u32(out, *idx);
    }
}

struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn u8(&mut self) -> Option<u8> {
        let b = *self.data.get(self.at)?;
        self.at += 1;
        Some(b)
    }
    fn u32(&mut self) -> Option<u32> {
        let s = self.data.get(self.at..self.at + 4)?;
        self.at += 4;
        Some(u32::from_le_bytes(s.try_into().unwrap()))
    }
    fn hash(&mut self) -> Option<[u8; 32]> {
        let s = self.data.get(self.at..self.at + 32)?;
        self.at += 32;
        Some(s.try_into().unwrap())
    }
    fn string(&mut self) -> Option<String> {
        let n = self.u32()? as usize;
        if n > 1024 {
            return None;
        }
        let s = self.data.get(self.at..self.at + n)?;
        self.at += n;
        Some(String::from_utf8_lossy(s).into_owned())
    }
    fn sig(&mut self) -> Option<Vec<(u32, String, u32)>> {
        let n = self.u32()? as usize;
        if n > 128 {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push((self.u32()?, self.string()?, self.u32()?));
        }
        Some(out)
    }
}

impl RecordedGraphicsPso {
    fn encode(&self) -> Vec<u8> {
        let mut body = Vec::with_capacity(640);
        body.extend_from_slice(&self.full_key);
        let flags = u8::from(self.mesh)
            | (u8::from(self.rect) << 1)
            | (u8::from(self.ps_hash.is_some()) << 2)
            | (u8::from(self.depth_bounds) << 3);
        body.push(flags);
        push_u32(&mut body, self.samples);
        body.extend_from_slice(&self.vs_hash);
        if let Some(ps) = self.ps_hash {
            body.extend_from_slice(&ps);
        }
        push_u32(&mut body, self.colors.len() as u32);
        for &c in &self.colors {
            push_u32(&mut body, c);
        }
        push_u32(&mut body, self.dsv);
        push_u32(&mut body, self.inputs.len() as u32);
        for e in &self.inputs {
            push_str(&mut body, &e.name);
            push_u32(&mut body, e.index);
            push_u32(&mut body, e.format);
            push_u32(&mut body, e.slot);
            push_u32(&mut body, e.offset);
            body.push(u8::from(e.instance));
        }
        push_sig(&mut body, &self.vs_in_sig);
        push_sig(&mut body, &self.vs_out_sig);
        push_sig(&mut body, &self.ps_in_sig);
        for &w in &self.blend {
            push_u32(&mut body, w);
        }
        push_u32(&mut body, self.sample_mask);
        for &w in &self.raster {
            push_u32(&mut body, w);
        }
        for &w in &self.depth {
            push_u32(&mut body, w);
        }

        let mut framed = Vec::with_capacity(8 + body.len());
        framed.extend_from_slice(&REC_MAGIC);
        push_u32(&mut framed, body.len() as u32);
        framed.extend_from_slice(&body);
        framed
    }

    fn decode(body: &[u8]) -> Option<Self> {
        let mut r = Reader { data: body, at: 0 };
        let full_key = r.hash()?;
        let flags = r.u8()?;
        let mesh = flags & 1 != 0;
        let rect = flags & 2 != 0;
        let has_ps = flags & 4 != 0;
        let depth_bounds = flags & 8 != 0;
        let samples = r.u32()?;
        let vs_hash = r.hash()?;
        let ps_hash = if has_ps { Some(r.hash()?) } else { None };
        let n_colors = r.u32()? as usize;
        if n_colors > 8 {
            return None;
        }
        let mut colors = Vec::with_capacity(n_colors);
        for _ in 0..n_colors {
            colors.push(r.u32()?);
        }
        let dsv = r.u32()?;
        let n_inputs = r.u32()? as usize;
        if n_inputs > 32 {
            return None;
        }
        let mut inputs = Vec::with_capacity(n_inputs);
        for _ in 0..n_inputs {
            inputs.push(Element {
                name: r.string()?,
                index: r.u32()?,
                format: r.u32()?,
                slot: r.u32()?,
                offset: r.u32()?,
                instance: r.u8()? != 0,
            });
        }
        let vs_in_sig = r.sig()?;
        let vs_out_sig = r.sig()?;
        let ps_in_sig = r.sig()?;
        let mut blend = [0u32; 82];
        for w in &mut blend {
            *w = r.u32()?;
        }
        let sample_mask = r.u32()?;
        let mut raster = [0u32; 11];
        for w in &mut raster {
            *w = r.u32()?;
        }
        let mut depth = [0u32; 13];
        for w in &mut depth {
            *w = r.u32()?;
        }
        Some(Self {
            full_key,
            mesh,
            rect,
            samples,
            vs_hash,
            ps_hash,
            colors,
            dsv,
            inputs,
            vs_in_sig,
            vs_out_sig,
            ps_in_sig,
            blend,
            sample_mask,
            raster,
            depth,
            depth_bounds,
        })
    }
}

pub(crate) fn catalog_path() -> Result<PathBuf> {
    // The first one holds the same states over and over, each with other bytes
    // left behind in it, and all of it is read at the start.
    let clean = crate::live::on(crate::live::Id::KeyClean);
    Ok(crate::direct::pipeline::shader_directory()?
        .join("native")
        .join(if clean { "graphics-psos-2.bin" } else { "graphics-psos.bin" }))
}

fn decode_catalog(bytes: &[u8]) -> Vec<RecordedGraphicsPso> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        if bytes[at..at + 4] != REC_MAGIC {
            break;
        }
        let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        at += 8;
        let Some(body) = bytes.get(at..at + len) else {
            break;
        };
        at += len;
        if let Some(rec) = RecordedGraphicsPso::decode(body)
            && seen.insert(rec.full_key)
        {
            out.push(rec);
        }
    }
    out
}

pub(crate) fn read_catalog(path: &Path) -> Result<Vec<RecordedGraphicsPso>> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    Ok(decode_catalog(&bytes))
}

/// Shipped compact world graphics pipeline recipes (`OWG1` hashes, states, and
/// layouts only — zero shader code), decompressed from embedded `world.z`.
pub(crate) fn read_embedded_world() -> Result<Vec<RecordedGraphicsPso>> {
    const WORLD_Z: &[u8] = include_bytes!("world.z");
    anyhow::ensure!(WORLD_Z.len() >= 4, "embedded world.z truncated");
    let expected = u32::from_le_bytes(WORLD_Z[..4].try_into().unwrap()) as usize;
    let mut out = vec![0u8; expected];
    let mut state = zlib_rs::Inflate::new(true, 15);
    let status = state
        .decompress(&WORLD_Z[4..], &mut out, zlib_rs::InflateFlush::Finish)
        .map_err(|e| anyhow::anyhow!("decompress world.z: {e:?}"))?;
    anyhow::ensure!(
        status == zlib_rs::Status::StreamEnd && state.total_out() as usize == expected,
        "embedded world.z size mismatch ({} != {expected})",
        state.total_out()
    );
    Ok(decode_catalog(&out))
}

struct Recorder {
    path: PathBuf,
    seen: HashSet<[u8; 32]>,
    file: Option<fs::File>,
}

static RECORDER: OnceLock<Mutex<Option<Recorder>>> = OnceLock::new();

pub(crate) fn record_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_GFX_RECORD").is_none_or(|v| v != "0"))
}

/// Appends a newly observed graphics PSO key to `graphics-psos.bin` if unseen.
pub(crate) fn record_pso(rec: &RecordedGraphicsPso) {
    if !record_enabled() {
        return;
    }
    let cell = RECORDER.get_or_init(|| {
        let Ok(path) = catalog_path() else {
            return Mutex::new(None);
        };
        let mut seen = HashSet::new();
        if let Ok(existing) = read_catalog(&path) {
            for e in existing {
                seen.insert(e.full_key);
            }
        }
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let file = OpenOptions::new().create(true).append(true).open(&path).ok();
        Mutex::new(Some(Recorder { path, seen, file }))
    });
    let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut() else { return };
    if !state.seen.insert(rec.full_key) {
        return;
    }
    let bytes = rec.encode();
    if let Some(file) = state.file.as_mut()
        && let Err(error) = file.write_all(&bytes)
    {
        eprintln!(
            "oldwolf graphics catalog write failed | {} | {error}",
            state.path.display()
        );
    }
}

const PROGRESS_FORMAT: &str = "OLDWOLF-GFX-RESUME-1";

struct Job {
    key: [u8; 32],
    recipe: GraphicsRecipe,
    shaders: String,
}

fn artifact_id(path: &Path) -> Option<[u8; 32]> {
    let metadata = fs::metadata(path).ok()?;
    let changed = metadata.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?;
    let mut hash = blake3::Hasher::new();
    hash.update(&metadata.len().to_le_bytes());
    hash.update(&changed.as_nanos().to_le_bytes());
    Some(*hash.finalize().as_bytes())
}

fn progress_version() -> blake3::Hash {
    let mut hash = blake3::Hasher::new();
    hash.update(&bindless::build_stamp().to_le_bytes());
    hash.update(include_bytes!("native.rs"));
    hash.update(include_bytes!("../mesh/replay.rs"));
    hash.finalize()
}

fn restore_progress(
    progress: &str,
    cache: blake3::Hash,
    version: blake3::Hash,
) -> Option<BTreeSet<[u8; 32]>> {
    let mut lines = progress.lines();
    let mut header = lines.next()?.split_whitespace();
    if header.next()? != PROGRESS_FORMAT
        || blake3::Hash::from_hex(header.next()?).ok()? != cache
        || blake3::Hash::from_hex(header.next()?).ok()? != version
        || header.next().is_some()
    {
        return None;
    }
    lines.map(|line| blake3::Hash::from_hex(line).ok().map(|hash| *hash.as_bytes())).collect()
}

fn save_progress(path: &Path, cache: blake3::Hash, version: blake3::Hash, done: &BTreeSet<[u8; 32]>) -> Result<()> {
    let mut file = tempfile::NamedTempFile::new_in(path.parent().context("missing graphics cache directory")?)?;
    writeln!(file, "{PROGRESS_FORMAT} {cache} {version}")?;
    for &key in done {
        writeln!(file, "{}", blake3::Hash::from_bytes(key))?;
    }
    file.as_file().sync_all()?;
    file.persist(path).with_context(|| format!("replace {}", path.display()))?;
    Ok(())
}

/// `OLDWOLF_GFX_PRECOMPILE_CHECK=1`: how many of the chosen pipelines the next
/// launch finds in its driver caches (`OLDWOLF_PSO_EXTRA` included). Builds and
/// writes nothing.
fn check_cached(gpu: &crate::gpu::Gpu, cache: vk::PipelineCache, jobs: &[Job]) -> Result<()> {
    anyhow::ensure!(gpu.pipeline_cache_control, "this driver cannot probe a pipeline cache");
    let start = std::time::Instant::now();
    let mut misses = 0;
    let (mut words, mut large, mut giant) = (0, 0, 0);
    for job in jobs {
        if !holds(gpu, cache, &job.recipe, false)? {
            misses += 1;
            let count = job.recipe.word_count();
            words += count;
            large += usize::from(count >= 80_000);
            giant += usize::from(count >= crate::pipeline_cache::GIANT_WORDS);
            if misses <= 16 {
                println!("oldwolf precompile graphics miss | {} words={count}", job.shaders);
            }
        }
    }
    println!("oldwolf precompile graphics check | pipelines={} hits={} misses={misses} (words={words} from_80k={large} from_200k={giant}) elapsed_s={:.1}",
        jobs.len(), jobs.len() - misses, start.elapsed().as_secs_f64());
    Ok(())
}

/// Whether the driver finds everything this pipeline is made of. `only`: in
/// `cache` itself, for the driver also says yes to what a cache of its own
/// holds. The compute half of a mesh replay cannot tell the two apart; it is
/// built and written together with the drawing half, which can.
fn holds(gpu: &crate::gpu::Gpu, cache: vk::PipelineCache, recipe: &GraphicsRecipe, only: bool) -> Result<bool> {
    let cache_only = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
    if recipe.mesh_replay.is_some() {
        let words = recipe.vs.load_words().map_err(anyhow::Error::msg)?;
        match crate::direct::mesh::replay::create_pipeline(gpu, recipe.layout, cache, &words, c"main", cache_only) {
            Ok(pipeline) => unsafe { gpu.device.destroy_pipeline(pipeline, None) },
            Err(_) => return Ok(false),
        }
    }
    match native::create_vk_graphics_pipeline(gpu, recipe, cache, cache_only) {
        Ok((pipeline, in_cache)) => {
            unsafe { gpu.device.destroy_pipeline(pipeline, None) };
            Ok(in_cache || !only)
        }
        Err(_) => Ok(false),
    }
}

fn compile_one(gpu: &crate::gpu::Gpu, cache: vk::PipelineCache, job: &Job, ordinal: usize) -> Result<bool> {
    let recipe = &job.recipe;
    let key = blake3::Hash::from_bytes(job.key);
    let phase = |phase| victory_loader::set_crash_context(Some(format!(
        "graphics precompile {ordinal} key={key} {} phase={phase}", job.shaders
    )));
    let mut hit = true;
    let cache_only = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
    if recipe.mesh_replay.is_some() {
        phase("load mesh replay shader");
        let words = recipe.vs.load_words().map_err(anyhow::Error::msg)?;
        let compute = |flags| crate::direct::mesh::replay::create_pipeline(
            gpu, recipe.layout, cache, &words, c"main", flags,
        );
        phase("probe mesh replay cache");
        let cached = gpu.pipeline_cache_control.then(|| compute(cache_only).ok()).flatten();
        let pipeline = if let Some(pipeline) = cached {
            pipeline
        } else {
            hit = false;
            phase("compile mesh replay");
            compute(vk::PipelineCreateFlags::empty())?
        };
        phase("destroy mesh replay pipeline");
        unsafe { gpu.device.destroy_pipeline(pipeline, None) };
    }
    phase("probe graphics cache");
    let env_noopt = std::env::var_os("OLDWOLF_GFX_PRECOMPILE_NOOPT").is_some_and(|v| v == "1");
    let retry_noopt = crate::pipeline_journal::needs_noopt(recipe.crash_key())?;
    let noopt = env_noopt || retry_noopt;
    let probe_flags = if retry_noopt {
        cache_only | vk::PipelineCreateFlags::DISABLE_OPTIMIZATION
    } else {
        cache_only
    };
    let cached = (gpu.pipeline_cache_control && !env_noopt)
        .then(|| native::create_vk_graphics_pipeline(gpu, recipe, cache, probe_flags).ok()).flatten();
    let (pipe, graphics_hit) = if let Some((pipe, _)) = cached {
        (pipe, true)
    } else {
        phase("compile graphics pipeline");
        // `OLDWOLF_GFX_PRECOMPILE_NOOPT=1` or post-crash `retry_noopt`: compile without driver optimization.
        eprintln!("oldwolf precompile build | crash_key={} words={} noopt={noopt}", recipe.crash_key(), recipe.word_count());
        native::create_vk_graphics_pipeline(gpu, recipe, cache,
            if noopt { vk::PipelineCreateFlags::DISABLE_OPTIMIZATION } else { vk::PipelineCreateFlags::empty() })
            .map_err(|(_, error)| error)?
    };
    phase("destroy graphics pipeline");
    unsafe { gpu.device.destroy_pipeline(pipe, None) };
    Ok(hit && graphics_hit)
}

/// Exercise one recorded recipe with Vulkan validation. Leave the catalog,
/// driver cache, and resume journal untouched.
pub(crate) fn check_key(requested: &str) -> Result<()> {
    let requested = blake3::Hash::from_hex(requested).context("invalid graphics key")?;
    let cache_dir = crate::direct::pipeline::shader_directory()?.join("native");
    let records = read_catalog(&cache_dir.join("graphics-psos.bin"))?;
    victory_loader::report_crashes();
    let gpu = if std::env::var_os("OLDWOLF_VK_VALIDATION").is_some_and(|v| v == "0") {
        crate::gpu::Gpu::open()?
    } else {
        crate::gpu::Gpu::open_validated()?
    };
    let eds = native::eds_enabled(&gpu);
    let (set_layout, layout, _, _, _) = bindless::create_layout(&gpu, bindless::CANONICAL_VIEWS)?;
    let result = (|| {
        let mut shaders = HashMap::new();
        let mut load = |hash: [u8; 32]| {
            shaders.entry(hash).or_insert_with(|| {
                let hex = blake3::Hash::from_bytes(hash).to_hex();
                let path = bindless::stage_path(&cache_dir, &hex);
                let id = artifact_id(&path)?;
                Prepared::load_cached_file(&path)?.ok().map(|p| (Arc::new(p), id))
            }).clone()
        };
        for rec in &records {
            let Some((vs, vs_id)) = load(rec.vs_hash) else { continue };
            let (ps, ps_id) = if let Some(hash) = rec.ps_hash {
                let Some((ps, id)) = load(hash) else { continue };
                (Some(ps), id)
            } else {
                (None, [0; 32])
            };
            let Ok((vk_key, recipe)) = native::build_recipe_from_recorded(&gpu, layout, rec, vs, ps, eds) else { continue };
            let key = checkpoint_key(vk_key, vs_id, ps_id);
            if [key, vk_key, rec.full_key].iter().all(|k| k != requested.as_bytes()) {
                continue;
            }
            let vs = blake3::Hash::from_bytes(rec.vs_hash).to_hex();
            let ps = rec.ps_hash.map_or_else(|| "none".to_owned(), |hash| blake3::Hash::from_bytes(hash).to_hex()[..16].to_owned());
            let shaders = format!("vs={} ps={ps}", &vs[..16]);
            println!("oldwolf graphics check | checkpoint={} vk={} recorded={} {shaders} eds={eds} formats={:?} dsv={} inputs={:?}",
                blake3::Hash::from_bytes(key), blake3::Hash::from_bytes(vk_key),
                blake3::Hash::from_bytes(rec.full_key), rec.colors, rec.dsv, rec.inputs);
            let cache = if std::env::var_os("OLDWOLF_GFX_CHECK_EMPTY_CACHE").is_some_and(|v| v == "1") {
                unsafe { gpu.device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)? }
            } else {
                let cache = crate::pipeline_cache::PipelineCache::open(&gpu, &cache_dir.join("oldwolf-native.vkpso"))?;
                let hit = compile_one(&gpu, cache.handle, &Job { key, recipe, shaders }, 1)?;
                println!("oldwolf graphics check passed | cache_hit={hit}");
                return Ok(());
            };
            let result = compile_one(&gpu, cache, &Job { key, recipe, shaders }, 1);
            unsafe { gpu.device.destroy_pipeline_cache(cache, None) };
            println!("oldwolf graphics check passed | cache_hit={}", result?);
            return Ok(());
        }
        anyhow::bail!("graphics key {requested} is absent for the current shader cache and EDS settings")
    })();
    victory_loader::set_crash_context(None);
    unsafe {
        gpu.buffer_views.forget(&gpu.device, layout);
        gpu.device.destroy_pipeline_layout(layout, None);
        gpu.device.destroy_descriptor_set_layout(set_layout, None);
    }
    result
}

fn checkpoint_key(vk_key: [u8; 32], vs_id: [u8; 32], ps_id: [u8; 32]) -> [u8; 32] {
    let mut key = blake3::Hasher::new();
    key.update(&vk_key);
    key.update(&vs_id);
    key.update(&ps_id);
    *key.finalize().as_bytes()
}

/// The list of the launcher (`OLDWOLF_GRAPHICS_PRECOMPILE_CATALOG`), which goes
/// before the one in here.
fn catalog_of_the_launcher() -> Option<PathBuf> {
    std::env::var_os("OLDWOLF_GRAPHICS_PRECOMPILE_CATALOG")
        .filter(|value| value != "0" && !value.is_empty())
        .map(PathBuf::from)
}

/// The programs of the pipelines that [`run`] builds from a list. It cannot
/// translate one, so all of them have to have their file by then.
pub(crate) fn listed_programs() -> Result<HashSet<[u8; 32]>> {
    programs_of(catalog_of_the_launcher().as_deref())
}

fn programs_of(launcher: Option<&Path>) -> Result<HashSet<[u8; 32]>> {
    let mut all = read_embedded_world()?;
    if let Some(path) = launcher {
        all.extend(read_catalog(path)?);
    }
    Ok(all.iter().flat_map(|r| [Some(r.vs_hash), r.ps_hash]).flatten().collect())
}

/// Builds the recorded graphics catalog with durable, keyed cache checkpoints.
pub(crate) fn run() -> Result<()> {
    let start = std::time::Instant::now();
    let cache_dir = crate::direct::pipeline::shader_directory()?.join("native");
    let custom_cat = catalog_of_the_launcher();
    let (records, cat_desc) = match custom_cat {
        Some(path) => (read_catalog(&path)?, path.display().to_string()),
        None if crate::programs::enabled() => {
            let mut merged = read_embedded_world()?;
            let mut seen_keys: HashSet<[u8; 32]> = merged.iter().map(|r| r.full_key).collect();
            for name in ["graphics-psos-2.bin", "graphics-psos.bin"] {
                for rec in read_catalog(&cache_dir.join(name))? {
                    if seen_keys.insert(rec.full_key) {
                        merged.push(rec);
                    }
                }
            }
            (merged, "embedded world.z".to_owned())
        }
        None => {
            let path = cache_dir.join("graphics-psos.bin");
            (read_catalog(&path)?, path.display().to_string())
        }
    };
    if records.is_empty() {
        println!("oldwolf precompile graphics | catalog empty ({cat_desc})");
        return Ok(());
    }

    // Only one graphics precompiler may replace the cache and its journal.
    let lock = OpenOptions::new().read(true).write(true).create(true).truncate(false)
        .open(cache_dir.join("graphics-precompile.lock"))?;
    lock.try_lock().context("graphics precompile is already active for this directory")?;
    victory_loader::report_crashes();
    victory_loader::set_crash_context(Some("graphics precompile: open Vulkan device and cache".into()));
    let gpu = crate::gpu::Gpu::open()?;
    let eds = native::eds_enabled(&gpu);
    let (set_layout, layout, _, _, _) = bindless::create_layout(&gpu, bindless::CANONICAL_VIEWS)?;
    let cache_path = cache_dir.join("oldwolf-native.vkpso");
    let progress_path = cache_dir.join("graphics-precompile.progress");
    let cache = crate::pipeline_cache::PipelineCache::open(&gpu, &cache_path)?;
    println!("oldwolf graphics cache | restored={} bytes", cache.restored_bytes);
    let version = progress_version();
    let mut digest = if cache.restored_bytes == 0 {
        None
    } else {
        let file = fs::File::open(&cache_path)?;
        Some(blake3::Hasher::new().update_reader(io::BufReader::new(file))?.finalize())
    };
    let check = std::env::var_os("OLDWOLF_GFX_PRECOMPILE_CHECK").is_some_and(|v| v == "1");
    if check {
        crate::pipeline_cache::merge_extra(&gpu, cache.handle);
    }
    // `OLDWOLF_GFX_PRECOMPILE_SKIP_KNOWN=1`: what the caches of
    // `OLDWOLF_PSO_EXTRA` hold is neither built again nor written here. Not
    // with `OLDWOLF_GFX_PRECOMPILE_NOOPT`: they hold the optimized ones.
    let noopt = std::env::var_os("OLDWOLF_GFX_PRECOMPILE_NOOPT").is_some_and(|v| v == "1");
    let known = (!check && !noopt && gpu.pipeline_cache_control
        && std::env::var_os("OLDWOLF_GFX_PRECOMPILE_SKIP_KNOWN").is_some_and(|v| v == "1"))
        .then(|| -> Result<_> {
            let info = vk::PipelineCacheCreateInfo::default();
            let known = unsafe { gpu.device.create_pipeline_cache(&info, None)? };
            crate::pipeline_cache::merge_extra(&gpu, known);
            Ok(known)
        })
        .transpose()?;
    let mut completed = fs::read_to_string(&progress_path).ok().filter(|_| !check)
        .and_then(|text| restore_progress(&text, digest?, version)).unwrap_or_default();
    victory_loader::set_crash_context(None);
    // `OLDWOLF_GFX_PRECOMPILE_WORLD=1`: only pipelines in the world PSO list
    // (what the next launch warms), shader cache bounded to keep RAM flat.
    let world = std::env::var_os("OLDWOLF_GFX_PRECOMPILE_WORLD")
        .is_some_and(|v| v == "1")
        .then(|| match std::env::var_os("OLDWOLF_GFX_PRECOMPILE_WORLD_FROM") {
            Some(path) => world::World::of_another_driver(Path::new(&path)).map(Some),
            None => Ok(world::World::open(&gpu)),
        })
        .transpose()
        .context("OLDWOLF_GFX_PRECOMPILE_WORLD_FROM")?
        .flatten();
    let mut not_world = 0;

    // Each record resumes only against the same builder and shader files.
    let mut shaders: HashMap<[u8; 32], Option<(Arc<Prepared>, [u8; 32])>> = HashMap::new();
    let load = |shaders: &mut HashMap<[u8; 32], Option<(Arc<Prepared>, [u8; 32])>>, hash: [u8; 32]| {
        shaders.entry(hash).or_insert_with(|| {
            let hex = blake3::Hash::from_bytes(hash).to_hex();
            let path = bindless::stage_path(&cache_dir, &hex);
            let id = artifact_id(&path)?;
            Prepared::load_cached_file(&path)?.ok().map(|stage| (Arc::new(stage), id))
        }).clone()
    };
    // `OLDWOLF_GFX_PRECOMPILE_LIST=<file>`: write the shader keys of the chosen
    // pipelines there and build nothing.
    let list = std::env::var_os("OLDWOLF_GFX_PRECOMPILE_LIST").map(PathBuf::from);
    // Developer export. Never send selected recipes to the driver.
    let mut subset = if list.is_some() && world.is_some() {
        std::env::var_os("OLDWOLF_EXPORT_WORLD").map(fs::File::create).transpose()?
    } else { None };
    let mut exported = HashSet::new();
    let mut listed = BTreeSet::new();
    // `OLDWOLF_GFX_PRECOMPILE_MIN_WORDS=<n>`: only pipelines whose programs have
    // that many words together, the largest first. A first draw waits longest
    // for those, so a run that is stopped early has built the worst of them.
    let least = std::env::var("OLDWOLF_GFX_PRECOMPILE_MIN_WORDS").ok().and_then(|n| n.parse::<usize>().ok());
    let mut small = 0;
    let mut jobs = Vec::new();
    let mut seen = HashSet::new();
    let mut missing = 0;
    let mut unsupported = 0;
    let mut quarantined = 0;
    let mut resumed = 0;
    for rec in &records {
        if world.is_some() && shaders.len() > 4096 {
            shaders.clear();
        }
        let Some((vs, vs_id)) = load(&mut shaders, rec.vs_hash) else { missing += 1; continue };
        let (ps, ps_id) = if let Some(hash) = rec.ps_hash {
            let Some((ps, id)) = load(&mut shaders, hash) else { missing += 1; continue };
            (Some(ps), id)
        } else {
            (None, [0; 32])
        };
        let (vk_key, recipe) = match native::build_recipe_from_recorded(&gpu, layout, rec, vs, ps, eds) {
            Ok(result) => result,
            Err(error) => {
                if unsupported < 8 {
                    eprintln!("oldwolf graphics recipe unavailable | key={} | {error:#}", blake3::Hash::from_bytes(rec.full_key));
                }
                unsupported += 1;
                continue;
            }
        };
        if world.as_ref().is_some_and(|w| !w.contains(&recipe.world_key())) {
            not_world += 1;
            continue;
        }
        if let Some(file) = subset.as_mut() && exported.insert(recipe.world_key()) {
            file.write_all(&rec.encode())?;
        }
        if !seen.insert(vk_key) {
            continue;
        }
        if least.is_some_and(|least| recipe.word_count() < least) {
            small += 1;
            continue;
        }
        if list.is_some() {
            listed.extend([Some((rec.vs_hash, if rec.mesh { "ms" } else { "vs" })), rec.ps_hash.map(|hash| (hash, "ps"))].into_iter().flatten());
            continue;
        }
        if crate::pipeline_journal::quarantined(recipe.crash_key())? {
            quarantined += 1;
            if quarantined <= 64 {
                let vs = blake3::Hash::from_bytes(rec.vs_hash).to_hex();
                let ps = rec.ps_hash.map_or_else(|| "none".to_owned(), |hash| blake3::Hash::from_bytes(hash).to_hex()[..16].to_owned());
                eprintln!("oldwolf precompile quarantined | vs={} ps={ps}", &vs[..16]);
            }
            continue;
        }
        let key = checkpoint_key(vk_key, vs_id, ps_id);
        if completed.contains(&key) {
            resumed += 1;
            continue;
        }
        let vs = blake3::Hash::from_bytes(rec.vs_hash).to_hex();
        let ps = rec.ps_hash.map_or_else(|| "none".to_owned(), |hash| blake3::Hash::from_bytes(hash).to_hex()[..16].to_owned());
        jobs.push(Job { key, recipe, shaders: format!("vs={} ps={ps}", &vs[..16]) });
    }
    if let Some(path) = list {
        let lines: String = listed.iter()
            .map(|&(hash, stage)| format!("{} {stage}\n", &blake3::Hash::from_bytes(hash).to_hex()[..32])).collect();
        fs::write(&path, lines).with_context(|| format!("write {}", path.display()))?;
        println!("oldwolf world export | keys={}", exported.len());
        println!("oldwolf precompile graphics list | recorded_keys={} pipelines={} shaders={} missing_owc={missing} not_world={not_world}", records.len(), seen.len(), listed.len());
    }
    jobs.sort_unstable_by_key(|job| (job.recipe.word_count(), job.key));
    if least.is_some() || crate::programs::enabled() {
        jobs.reverse();
        jobs.truncate(crate::warm::limit());
        println!("oldwolf precompile graphics large | pipelines={} words={} left_out={small}",
            jobs.len(), jobs.iter().map(|job| job.recipe.word_count()).sum::<usize>());
    }
    if check {
        return check_cached(&gpu, cache.handle, &jobs);
    }
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let setting = |key, default| std::env::var(key).ok().and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0).unwrap_or(default);
    let workers = setting("OLDWOLF_PRECOMPILE_JOBS", cores).min(cores);
    let batch_size = setting("OLDWOLF_GFX_CHECKPOINT_EVERY", 128);
    let mut built = 0;
    let mut cached = 0;
    let mut elsewhere = 0;
    let mut failed = 0;
    println!(
        "oldwolf precompile graphics start | recorded_keys={} distinct_vk_pipelines={} resume={} pending={} eds={eds} missing_owc={missing} unsupported={unsupported} quarantined={quarantined} not_world={not_world} workers={workers} checkpoint={batch_size}",
        records.len(), seen.len(), resumed, jobs.len(),
    );

    let progress = crate::warm::Progress::default();
    progress.track("graphics", jobs.len(), || -> Result<()> {
    for (batch_index, batch) in jobs.chunks(batch_size).enumerate() {
        let first = batch_index * batch_size;
        let next = AtomicUsize::new(0);
        let outcomes = Mutex::new(Vec::with_capacity(batch.len()));
        let worker_count = workers.min(batch.len());
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = batch.get(index) else { break };
                    let result = match known
                        .filter(|_| !crate::pipeline_journal::needs_noopt(job.recipe.crash_key()).unwrap_or(false))
                        .map(|known| holds(&gpu, known, &job.recipe, true))
                    {
                        Some(Ok(true)) => Ok(None),
                        _ => compile_one(&gpu, cache.handle, job, first + index + 1).map(Some),
                    };
                    victory_loader::set_crash_context(None);
                    progress.finish(result.as_ref().ok().map(|hit| hit.unwrap_or(true)));
                    outcomes.lock().unwrap_or_else(|e| e.into_inner()).push((index, result));
                });
            }
        });
        let mut changed = false;
        for (index, result) in outcomes.into_inner().unwrap_or_else(|e| e.into_inner()) {
            let job = &batch[index];
            match result {
                // Not for the journal: that cache may be left out another time.
                Ok(None) => elsewhere += 1,
                Ok(Some(hit)) => {
                    if hit {
                        cached += 1;
                    } else {
                        changed = true;
                        built += 1;
                    }
                    completed.insert(job.key);
                }
                Err(error) => {
                    failed += 1;
                    {
                        eprintln!("oldwolf graphics precompile failed | key={} {} | {error:#}",
                            blake3::Hash::from_bytes(job.key), job.shaders);
                    }
                }
            }
        }
        // All workers have returned. The driver blob is published before the
        // journal, whose digest protects against a crash between renames.
        victory_loader::set_crash_context(Some(format!("graphics precompile cache checkpoint after {} jobs", first + batch.len())));
        if changed || digest.is_none() {
            let (bytes, saved) = cache.checkpoint().map_err(crate::warm::map_disk_full_err)?;
            digest = Some(saved);
            println!("oldwolf graphics checkpoint | completed={} cache_bytes={bytes}", completed.len());
        }
        if let Some(saved) = digest {
            save_progress(&progress_path, saved, version, &completed).map_err(crate::warm::map_disk_full_err)?;
        }
        victory_loader::set_crash_context(None);
        println!("oldwolf graphics saved done={}/{} built={built} cached={cached} elsewhere={elsewhere} resume={resumed} fail={failed} elapsed_s={:.0}",
            first + batch.len(), jobs.len(), start.elapsed().as_secs_f64());
        let _ = io::stdout().flush();
    }

    Ok(())
    })?;
    unsafe {
        if let Some(known) = known {
            gpu.device.destroy_pipeline_cache(known, None);
        }
        gpu.buffer_views.forget(&gpu.device, layout);
        gpu.device.destroy_pipeline_layout(layout, None);
        gpu.device.destroy_descriptor_set_layout(set_layout, None);
    }
    println!(
        "oldwolf precompile graphics done | recorded_keys={} distinct_vk_pipelines={} built={built} cached={cached} elsewhere={elsewhere} resume={resumed} fail={failed} elapsed_s={:.1}",
        records.len(), seen.len(), start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphics_checkpoint_rejects_mismatched_cache_and_invalid_journal() {
        let temp = tempfile::tempdir().unwrap();
        let progress = temp.path().join("progress");
        let cache = blake3::hash(b"saved Vulkan cache");
        let version = blake3::hash(b"recipe version");
        let completed = BTreeSet::from([[1; 32], [2; 32]]);
        save_progress(&progress, cache, version, &completed).unwrap();
        let saved = fs::read_to_string(&progress).unwrap();
        assert_eq!(restore_progress(&saved, cache, version), Some(completed));
        assert!(restore_progress(&saved, blake3::hash(b"older cache"), version).is_none());
        assert!(restore_progress(&saved, cache, blake3::hash(b"older builder")).is_none());
        assert!(restore_progress(&format!("{saved}partial"), cache, version).is_none());
    }

    #[test]
    fn recorded_graphics_pso_roundtrip_and_truncation_safety() {
        let rec = RecordedGraphicsPso {
            full_key: [0xAB; 32],
            mesh: false,
            rect: true,
            samples: 1,
            vs_hash: [0x11; 32],
            ps_hash: Some([0x22; 32]),
            colors: vec![28, 65],
            dsv: 19,
            inputs: vec![Element {
                name: "POSITION".into(),
                index: 0,
                format: 6,
                slot: 0,
                offset: 0,
                instance: false,
            }],
            vs_in_sig: vec![(0, "POSITION".into(), 0)],
            vs_out_sig: vec![(0, "TEXCOORD".into(), 0)],
            ps_in_sig: vec![(0, "TEXCOORD".into(), 0)],
            blend: [0; 82],
            sample_mask: u32::MAX,
            raster: [3, 3, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            depth: [1, 1, 2, 0, 0xffff, 1, 1, 1, 8, 1, 1, 1, 8],
            depth_bounds: true,
        };
        let mut bytes = rec.encode();
        // Duplicate + truncated tail should both be handled cleanly.
        let mut combined = bytes.clone();
        combined.extend_from_slice(&bytes);
        bytes.truncate(bytes.len() - 7);
        combined.extend_from_slice(&bytes);

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("graphics-psos.bin");
        fs::write(&path, &combined).unwrap();
        let loaded = read_catalog(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].full_key, rec.full_key);
        assert_eq!(loaded[0].vs_hash, rec.vs_hash);
        assert_eq!(loaded[0].ps_hash, rec.ps_hash);
        assert_eq!(loaded[0].colors, rec.colors);
        assert_eq!(loaded[0].dsv, rec.dsv);
        assert_eq!(loaded[0].inputs.len(), 1);
        assert_eq!(loaded[0].inputs[0].name, "POSITION");
        assert!(loaded[0].rect);
        assert!(loaded[0].depth_bounds);

        // What is only on the launcher's list is translated too.
        let (without, with) = (programs_of(None).unwrap(), programs_of(Some(&path)).unwrap());
        assert!(!without.contains(&rec.vs_hash) && with.contains(&rec.vs_hash) && with.contains(&[0x22; 32]));
        assert!(without.is_subset(&with));
    }

    /// Translates and builds the states of a list (`OLDWOLF_GRAPHICS_PRECOMPILE_CATALOG`)
    /// whose programs are named in the file `OLDWOLF_LIST_PAIRS`, 16 digits of each
    /// and one pair a line, from the title's own `OLDWOLF_GAME_SHADERS`. Only the
    /// one pipeline whose key begins with `OLDWOLF_ONLY_VK`, if that is set.
    /// `OLDWOLF_WITH=<prefix>=<options>`: that program with these options.
    #[test]
    #[ignore = "needs a card and the title's shaders.rpf"]
    fn gpu_states_of_the_list_are_built() -> Result<()> {
        crate::programs::with_clean(states_of_the_list_are_built)
    }

    fn env_of(name: &str) -> Result<String> {
        std::env::var(name).with_context(|| name.to_owned())
    }

    fn states_of_the_list_are_built() -> Result<()> {
        let other = env_of("OLDWOLF_WITH").unwrap_or_default();
        let env = env_of;
        let named: HashSet<String> = fs::read_to_string(env("OLDWOLF_LIST_PAIRS")?)?.lines().map(str::to_owned).collect();
        let hex = |hash: &[u8; 32]| blake3::Hash::from_bytes(*hash).to_hex()[..16].to_owned();
        let pair = |r: &RecordedGraphicsPso| format!("{} {}", hex(&r.vs_hash), r.ps_hash.as_ref().map_or("none".to_owned(), hex));
        let mut records = read_catalog(&catalog_of_the_launcher().context("no list")?)?;
        records.retain(|r| named.contains(&pair(r)));
        let mut wanted: HashSet<[u8; 32]> = records.iter().flat_map(|r| [Some(r.vs_hash), r.ps_hash]).flatten().collect();
        println!("states={} pairs={} programs={}", records.len(), named.len(), wanted.len());
        let dir = crate::direct::pipeline::shader_directory()?.join("native");
        fs::create_dir_all(&dir)?;
        let archive = fs::read(env("OLDWOLF_GAME_SHADERS")?)?;
        let mut shaders = HashMap::new();
        for record in victory_game::sgd5::records(&archive) {
            let Some(bytes) = record.unpack() else { continue };
            let hash = *blake3::hash(&bytes).as_bytes();
            if !wanted.remove(&hash) { continue; }
            let clock = std::time::Instant::now();
            let options = other.split_once('=').filter(|o| hex(&hash).starts_with(o.0)).map(|o| o.1.to_owned());
            match crate::programs::with_options(options, || Prepared::load_unthrottled(&dir, &bytes)) {
                Ok(made) => {
                    println!("program {} words={} ms={}", hex(&hash), made.load_words().map_or(0, |w| w.len()), clock.elapsed().as_millis());
                    shaders.insert(hash, Arc::new(made));
                }
                Err(why) => println!("program {} refused: {why}", hex(&hash)),
            }
        }
        println!("programs that are not in the archive: {}", wanted.len());
        crate::pipeline_journal::install_exception_handler();
        let gpu = crate::gpu::Gpu::open()?;
        let eds = native::eds_enabled(&gpu);
        let (_, layout, _, _, _) = bindless::create_layout(&gpu, bindless::CANONICAL_VIEWS)?;
        let cache = unsafe { gpu.device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)? };
        let mut seen = HashSet::new();
        for rec in &records {
            let Some(vs) = shaders.get(&rec.vs_hash).cloned() else { continue };
            let ps = rec.ps_hash.and_then(|h| shaders.get(&h).cloned());
            if rec.ps_hash.is_some() != ps.is_some() { continue; }
            let (vk_key, recipe) = native::build_recipe_from_recorded(&gpu, layout, rec, vs, ps, eds)?;
            if !seen.insert(vk_key) { continue; }
            let (words, vk) = (recipe.word_count(), blake3::Hash::from_bytes(vk_key).to_hex());
            println!("{} vk={vk} words={words}", pair(rec));
            if let Ok(out) = std::env::var("OLDWOLF_ISA_OUT") {
                what_the_card_runs(&gpu, cache, &recipe, &format!("{out}\\{}", &vk[..16]))?;
                continue;
            }
            if std::env::var("OLDWOLF_ONLY_VK").is_ok_and(|only| !vk.starts_with(&only)) { continue; }
            let clock = std::time::Instant::now();
            let hit = compile_one(&gpu, cache, &Job { key: vk_key, recipe, shaders: pair(rec) }, seen.len());
            println!("  hit={hit:?} ms={}", clock.elapsed().as_millis());
        }
        println!("pipelines={}", seen.len());
        Ok(())
    }

    /// The second translation of a program (`programs::short`) reads and writes
    /// what the first does, and is the shorter one. `OLDWOLF_CONTAINERS=<folder>`
    /// with the title's programs.
    #[test]
    #[ignore = "needs programs of the title"]
    fn a_second_translation_fits_where_the_first_was() {
        let folder = std::env::var_os("OLDWOLF_CONTAINERS").expect("OLDWOLF_CONTAINERS");
        let mut looked = 0;
        for file in fs::read_dir(folder).unwrap() {
            let container = fs::read(file.unwrap().path()).unwrap();
            if crate::programs::short(&blake3::hash(&container).to_hex()).is_none() { continue; }
            let dir = tempfile::tempdir().unwrap();
            let load = || crate::programs::with_clean(|| Prepared::load_unthrottled(dir.path(), &container)).unwrap();
            let (first, short) = (load(), crate::programs::with_short(load));
            println!("words {} -> {}", first.word_count(), short.word_count());
            println!("table_uses {} -> {}, push {} -> {}, dynamic {} -> {}", first.table_uses.len(), short.table_uses.len(),
                first.push_dwords, short.push_dwords, first.dynamic_tables, short.dynamic_tables);
            println!("io {:?} -> {:?}", first.io_vars, short.io_vars);
            assert_ne!(first.cached_path(), short.cached_path());
            let roots = first.fits(&short).unwrap();
            println!("root words moved {roots:?}");
            let mut words = short.load_words().unwrap();
            assert!(roots.is_empty() || crate::direct::bindless::remap_push_indices(&mut words, &roots));
            if let Some(out) = std::env::var_os("OLDWOLF_SHORT_OUT") {
                let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
                let name = blake3::hash(&container).to_hex()[..16].to_owned();
                fs::write(std::path::Path::new(&out).join(format!("{name}.first.spv")), bytes(&first.load_words().unwrap())).unwrap();
                fs::write(std::path::Path::new(&out).join(format!("{name}.short.spv")), bytes(&words)).unwrap();
            }
            let hash = blake3::hash(&container).to_hex();
            let (long, now) = if crate::programs::was(&hash).is_some() { (&short, &first) } else { (&first, &short) };
            // The pass in front of the glass only had its searches held.
            assert!(now.word_count() * 3 < long.word_count() * 2 || now.word_count() < long.word_count() + 200);
            let open = crate::picture::open_searches(&now.load_words().unwrap());
            println!("open searches {} -> {open}", crate::picture::open_searches(&long.load_words().unwrap()));
            assert!(open == 0 || crate::programs::was(&hash).is_none());
            looked += 1;
        }
        assert!(looked > 0);
    }

    /// The registers, scratch memory and code of a pipeline's pixel program on
    /// this card, its code to `<out>.isa.txt`.
    fn what_the_card_runs(gpu: &crate::gpu::Gpu, cache: vk::PipelineCache, recipe: &GraphicsRecipe, out: &str) -> Result<()> {
        let info = gpu.shader_info.as_ref().context("no VK_AMD_shader_info")?;
        let clock = std::time::Instant::now();
        let (pipeline, _) = native::create_vk_graphics_pipeline(gpu, recipe, cache, vk::PipelineCreateFlags::empty()).map_err(|(_, why)| why)?;
        let ms = clock.elapsed().as_millis();
        let stage = vk::ShaderStageFlags::FRAGMENT;
        // SAFETY: the pipeline just made, which nothing uses.
        let (stats, code) = unsafe { (info.get_shader_info_statistics(pipeline, stage)?, info.get_shader_info_disassembly(pipeline, stage)?) };
        let used = stats.resource_usage;
        let code = String::from_utf8_lossy(&code);
        println!(
            "  card vgpr={} sgpr={} scratch={} lines={} image={} buffer={} scratch_ops={} ms={ms}",
            used.num_used_vgprs, used.num_used_sgprs, used.scratch_mem_usage_in_bytes, code.lines().count(),
            code.matches("image_").count(), code.matches("buffer_load").count(), code.matches("scratch_").count(),
        );
        fs::write(format!("{out}.isa.txt"), &*code)?;
        // SAFETY: as above.
        unsafe { gpu.device.destroy_pipeline(pipeline, None) };
        Ok(())
    }

    #[test]
    fn embedded_world_catalog_decodes_cleanly() {
        let recs = read_embedded_world().expect("embedded world.z decodes");
        assert!(recs.len() >= 2000, "expected >= 2000 world recipes, got {}", recs.len());
    }
}
