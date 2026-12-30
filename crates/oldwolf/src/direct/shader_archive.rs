//! Index of the original package's DXBC HASH records, for ABI calls that
//! provide native code and hashes but omit the compiler's container metadata.

use std::{
    collections::HashMap,
    fs::File,
    os::windows::fs::FileExt,
    os::windows::io::AsRawHandle,
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
};

use anyhow::{Context, Result, anyhow, ensure};
use victory_shader::{Container, FourCC, native::{HwStage, NativeProgram}};

type Location = (u64, usize);
type LookupKey = ([u8; 16], blake3::Hash, Option<blake3::Hash>);

fn code_fallback() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_SHADER_ARCHIVE_CODE_MATCH").is_none_or(|v| v != "0"))
}

fn program_data<'a>(container: &Container<'a>) -> Option<&'a [u8]> {
    container.part(FourCC::DXIL).or_else(|| container.part(FourCC::ACCC)).map(|part| part.data)
}

fn matches_graphics_patch(program: &NativeProgram, live: &[u8]) -> bool {
    use victory_shader::native::StageIo;
    let StageIo::Ps { patches, .. } = &program.io else { return false };
    if patches.is_empty() || program.code.len() != live.len() {
        return false;
    }
    let mut ranges: Vec<_> = patches.iter().map(|patch| {
        let start = patch.offset as usize * 4;
        start..start + patch.code.len() * 4
    }).collect();
    ranges.sort_by_key(|range| range.start);
    let mut checked = 0;
    for range in ranges {
        if range.start < checked || range.end > live.len()
            || live[checked..range.start] != program.code[checked..range.start]
        {
            return false;
        }
        checked = range.end;
    }
    live[checked..] == program.code[checked..]
}
use windows_sys::Win32::{
    Foundation::CloseHandle,
    System::Memory::{
        CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY, UnmapViewOfFile,
    },
};

pub(crate) struct ReadOnlyMapping {
    view: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    size: usize,
}

impl ReadOnlyMapping {
    pub(crate) fn new(file: &File) -> Result<Self> {
        let size = usize::try_from(file.metadata()?.len())?;
        ensure!(size > 0 && size <= isize::MAX as usize, "invalid mapped file size");
        let mapping = unsafe {
            CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            )
        };
        ensure!(!mapping.is_null(), "map read-only file: {}", std::io::Error::last_os_error());
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, size) };
        let error = view.Value.is_null().then(std::io::Error::last_os_error);
        unsafe { CloseHandle(mapping) };
        if let Some(error) = error {
            return Err(error).context("view read-only file mapping");
        }
        Ok(Self { view, size })
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        // The view remains live for the lifetime of this borrow.
        unsafe { std::slice::from_raw_parts(self.view.Value.cast::<u8>(), self.size) }
    }
}

impl Drop for ReadOnlyMapping {
    fn drop(&mut self) {
        unsafe { UnmapViewOfFile(self.view) };
    }
}

struct Archive {
    file: File,
    entries: HashMap<[u8; 16], Vec<Location>>,
    codes: HashMap<[u8; 32], Vec<Location>>,
    programs: Mutex<HashMap<LookupKey, Option<(HwStage, Arc<[u8]>)>>>,
}

static STARTED: OnceLock<()> = OnceLock::new();
static ARCHIVE: OnceLock<Result<Archive, String>> = OnceLock::new();

pub(crate) fn start(path: PathBuf) {
    if STARTED.set(()).is_err() {
        return;
    }
    let launched = std::thread::Builder::new()
        .name("oldwolf-shader-archive".into())
        .spawn(move || {
            let result = std::panic::catch_unwind(|| Archive::index(&path))
                .map_err(|_| "shader archive indexing panicked".to_owned())
                .and_then(|result| result.map_err(|error| format!("{error:#}")));
            let _ = ARCHIVE.set(result);
        });
    if let Err(error) = launched {
        let _ = ARCHIVE.set(Err(error.to_string()));
    }
}

impl Archive {
    fn index(path: &std::path::Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let map = ReadOnlyMapping::new(&file)?;
        let data = map.bytes();
        ensure!(data.len() >= 16, "invalid shader archive size");
        let mut entries: HashMap<[u8; 16], Vec<Location>> = HashMap::new();
        let mut codes: HashMap<[u8; 32], Vec<Location>> = HashMap::new();
        for record in victory_game::sgd5::records(data) {
            let Some(bytes) = record.unpack() else {
                continue;
            };
            let Ok(container) = Container::parse(&bytes) else {
                continue;
            };
            let length =
                u32::from_le_bytes(data[record.offset - 4..record.offset].try_into().unwrap())
                    as usize;
            let Some(start) = record.offset.checked_sub(8) else {
                continue;
            };
            let location = (start as u64, length + 8);
            if let Some(hash) = container.part(FourCC::HASH).and_then(|part| part.data.get(4..20)) {
                entries.entry(hash.try_into().unwrap()).or_default().push(location);
            }
            if code_fallback()
                && let Some(data) = program_data(&container)
                && let Ok(programs) = victory_shader::native_programs(data)
            {
                for (index, program) in programs.iter().enumerate() {
                    if programs[..index].iter().any(|prior| prior.stage == program.stage) {
                        continue;
                    }
                    let mut insert = |code: &[u8]| {
                        let locations = codes.entry(*blake3::hash(code).as_bytes()).or_default();
                        if locations.last() != Some(&location) {
                            locations.push(location);
                        }
                    };
                    insert(&program.code);
                    if program.stage == HwStage::Ps {
                        insert(&program.patched_code());
                    }
                }
            }
        }
        println!("oldwolf shader archive indexed | hashes={} native_code_keys={}", entries.len(), codes.len());
        Ok(Self {
            file,
            entries,
            codes,
            programs: Mutex::default(),
        })
    }

    fn find(&self, hash: [u8; 16], code: &[u8], metadata: Option<&[u8]>) -> Result<Option<(HwStage, Arc<[u8]>)>> {
        let metadata = metadata.filter(|_| crate::spirv::live_graphics::enabled());
        let key = (hash, blake3::hash(code), metadata.map(blake3::hash));
        let keyed = self.entries.get(&hash).map(Vec::as_slice).unwrap_or_default();
        let by_code = self.codes.get(key.1.as_bytes()).map(Vec::as_slice).unwrap_or_default();
        if let Some(program) = self
            .programs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(program.clone());
        }
        let mut matched = self.match_records(keyed, code, code_fallback())?;
        if matched.is_none() {
            matched = self.match_records(by_code, code, false)?;
        }
        if matched.is_none() && let Some(metadata) = metadata {
            matched = self.match_live(keyed, code, metadata)?;
        }
        self.programs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, matched.clone());
        Ok(matched)
    }

    fn read_record(&self, (offset, length): Location) -> Result<Option<Vec<u8>>> {
        let mut packed = vec![0; length];
        let mut read = 0;
        while read < packed.len() {
            let n = self.file.seek_read(&mut packed[read..], offset + read as u64)?;
            ensure!(n != 0, "shader archive truncated");
            read += n;
        }
        Ok(victory_game::sgd5::records(&packed).find(|r| r.offset == 8).and_then(|r| r.unpack()))
    }

    fn match_live(&self, records: &[Location], code: &[u8], metadata: &[u8]) -> Result<Option<(HwStage, Arc<[u8]>)>> {
        static SEMANTIC_DEDUP: OnceLock<bool> = OnceLock::new();
        let semantic_dedup = *SEMANTIC_DEDUP.get_or_init(|| {
            std::env::var_os("OLDWOLF_LIVE_GRAPHICS_SEMANTIC_DEDUP").is_none_or(|v| v != "0")
        });
        type LiveSigs = (Option<Vec<u8>>, Option<Vec<u8>>, Option<Vec<u8>>);
        let mut matched: Option<(HwStage, Arc<[u8]>, Option<(NativeProgram, LiveSigs)>)> = None;
        for &record in records {
            let Some(bytes) = self.read_record(record)? else { continue };
            let Ok(container) = Container::parse(&bytes) else { continue };
            let Some(data) = program_data(&container) else { continue };
            let Ok(programs) = victory_shader::native_programs(data) else { continue };
            let Some(program) = programs.into_iter().find(|program|
                matches!(program.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs)) else { continue };
            let sigs = semantic_dedup.then(|| (
                container.part(FourCC::ISG1).map(|p| p.data.to_vec()),
                container.part(FourCC::OSG1).map(|p| p.data.to_vec()),
                container.part(FourCC::PSG1).map(|p| p.data.to_vec()),
            ));
            match crate::spirv::live_graphics::attach_recovered(&bytes, program, code, metadata) {
                Ok((recovered, attached)) => {
                    let stage = recovered.stage;
                    if let Some((prior_stage, prior_bytes, prior_sem)) = &matched {
                        let same = if semantic_dedup {
                            *prior_stage == stage
                                && prior_sem.as_ref().is_some_and(|(pp, ps)| {
                                    pp == &recovered && sigs.as_ref() == Some(ps)
                                })
                        } else {
                            *prior_stage == stage && prior_bytes.as_ref() == attached
                        };
                        ensure!(same, "ambiguous archive reflection for live graphics shader");
                    } else {
                        matched = Some((stage, Arc::from(attached), sigs.map(|s| (recovered, s))));
                    }
                }
                Err(error) => {
                    static REJECTIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = REJECTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if n <= 8 || n.is_power_of_two() {
                        eprintln!("oldwolf live graphics archive rejected | total={n} code={} reason={error:#}", blake3::hash(code));
                    }
                }
            }
        }
        Ok(matched.map(|(stage, bytes, _)| (stage, bytes)))
    }

    fn match_records(&self, records: &[Location], code: &[u8], match_patches: bool) -> Result<Option<(HwStage, Arc<[u8]>)>> {
        let mut matched: Option<(NativeProgram, Arc<[u8]>)> = None;
        for &record in records {
            let Some(bytes) = self.read_record(record)? else { continue };
            let Ok(container) = Container::parse(&bytes) else {
                continue;
            };
            let Some(data) = program_data(&container) else { continue };
            let Ok(programs) = victory_shader::native_programs(data) else {
                continue;
            };
            let candidates = programs.iter().enumerate().filter_map(|(index, program)| {
                (!programs[..index].iter().any(|prior| prior.stage == program.stage)).then_some(program)
            }).filter(|program| {
                program.code == code
                    || (program.stage == HwStage::Ps && program.patched_code() == code)
                    || match_patches && matches_graphics_patch(program, code)
            });
            for program in candidates {
                if let Some((prior, _)) = &matched {
                    ensure!(prior == program, "ambiguous shader archive code or metadata");
                } else {
                    matched = Some((program.clone(), Arc::from(bytes.as_slice())));
                }
            }
            if !code_fallback() && matched.is_some() {
                break;
            }
        }
        Ok(matched.map(|(program, bytes)| (program.stage, bytes)))
    }
}

pub(crate) struct ComputeVariant {
    pub(crate) reflected: NativeProgram,
    pub(crate) archive: Vec<u8>,
}

/// Return the kit's precompiled compute program only for the same shader
/// and binding ABI. The slot-67 recompilation can omit direct heap entries
/// from its 0x41 list. Scarlett dxc -dumpbin (22210) shows s10 and s11
/// as DX12_RESOURCE_HEAP_PTR and DX12_SAMPLER_HEAP_PTR in the full layout.
pub(super) fn compute_variant(hash: [u8; 16], live: &[u8]) -> Result<Option<ComputeVariant>> {
    let archive = ARCHIVE.wait().as_ref().map_err(|e| anyhow!("{e}"))?;
    let Some(records) = archive.entries.get(&hash) else { return Ok(None) };
    let c = Container::parse(live)?;
    let Some(data) = program_data(&c).filter(|d| d.starts_with(b"FSPX")) else { return Ok(None) };
    // Check the shader's own 0x43 record, not just the OWM1 filename/header.
    let word = |i: usize| -> Option<usize> {
        Some(u32::from_le_bytes(data.get(i..i+4)?.try_into().ok()?) as usize)
    };
    let live = victory_shader::native::fspx_program(data)?;
    let Some(metadata) = (0..word(8).unwrap_or(0)).find_map(|i| {
        let at = 16 + 16 * i;
        if word(at)? != 7 { return None; }
        let offset = word(at + 4)?;
        data.get(offset + 24..offset + word(at + 8)?)
    }) else { return Ok(None) };
    let identity = metadata.chunks_exact(32).find(|v| v[..4] == 0x43u32.to_le_bytes());
    if identity.is_none_or(|v| v[4..20] != hash) { return Ok(None); }
    let mut matched: Option<(NativeProgram, Vec<u8>)> = None;
    for &record in records {
        let Some(bytes) = archive.read_record(record)? else { continue };
        let c = Container::parse(&bytes)?;
        let Some(data) = program_data(&c) else { continue };
        let Some(program) = victory_shader::native_programs(data)?.into_iter().next() else { continue };
        if !compatible_compute(&program, &live) { continue; }
        if let Some((prior, _)) = &matched {
            ensure!(prior == &program, "ambiguous compute archive variants");
        } else {
            matched = Some((program, bytes));
        }
    }
    Ok(matched.map(|(arch, archive)| ComputeVariant {
        reflected: reflect_compute(live, &arch),
        archive,
    }))
}

/// Preserve the late compiler's code, IO, register pressure and resource
/// list. The full root layout also supplies the exact count of inlined
/// constants (a four-dword 0x41 CBV may really supply just one word).
pub(crate) fn reflect_compute(mut live: NativeProgram, arch: &NativeProgram) -> NativeProgram {
    live.layout.clone_from(&arch.layout);
    live
}

pub(crate) fn compatible_compute(arch: &NativeProgram, live: &NativeProgram) -> bool {
    use victory_shader::{RootType, native::StageIo};
    let (StageIo::Cs(a), StageIo::Cs(b)) = (&arch.io, &live.io) else { return false };
    // The first 24 bytes encode the shader identity in two native instructions.
    // Wave mode affects lane operations, while LDS allocation and enabled
    // system IDs are private to each compiled program.
    if arch.stage != HwStage::Cs || live.stage != HwStage::Cs
        || arch.wave64 != live.wave64 || a.threads != b.threads || a.user_sgprs() != b.user_sgprs()
        || live.code.len() < 24 || arch.code.get(..24) != live.code.get(..24)
    { return false; }
    // The optimized variant can eliminate an input, never add a binding.
    // Root descriptors occupy two SGPRs even when the view is four dwords.
    arch.used.iter().all(|x| live.used.iter().any(|y|
        x.kind == y.kind && x.root == y.root && x.slot == y.slot && x.user_data == y.user_data
        && x.lower_bound == y.lower_bound && x.table_offset_dwords == y.table_offset_dwords
        && (x.dwords == y.dwords || (x.root == RootType::Descriptor && x.dwords == 4 && y.dwords == 2))
    )) && live.used.iter().all(|x| arch.layout.iter().any(|p|
        p.root == x.root && p.slot == x.slot && p.user_data == x.user_data
    ))
}

pub(super) fn stage(hash: [u8; 16], code: &[u8]) -> Result<(HwStage, Arc<[u8]>)> {
    stage_with_metadata(hash, code, None)
}

pub(super) fn stage_with_metadata(hash: [u8; 16], code: &[u8], metadata: Option<&[u8]>) -> Result<(HwStage, Arc<[u8]>)> {
    ensure!(STARTED.get().is_some(), "no title shader archive");
    let archive = ARCHIVE
        .wait()
        .as_ref()
        .map_err(|error| anyhow!("{error}"))?;
    archive.find(hash, code, metadata)?.with_context(|| {
        format!(
            "no original container matching stage {:032x} and its instructions (blake3={} bytes={} identity_candidates={} code_candidates={})",
            u128::from_be_bytes(hash), blake3::hash(code), code.len(),
            archive.entries.get(&hash).map_or(0, Vec::len),
            archive.codes.get(blake3::hash(code).as_bytes()).map_or(0, Vec::len)
        )
    })
}
