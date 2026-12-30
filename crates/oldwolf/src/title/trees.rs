//! What the title asks of its ray tracing tree builder (`XboxBvhBuilder.dll`),
//! seen at the calls themselves (`OLDWOLF_TREE_CALLS=<folder>`).
//!
//! Every build goes through a few functions of that library with the plain
//! D3D12 structures: the list of instances of a scene, the finished trees
//! that come packed from the files, the trees of moving bodies. Counts are
//! logged every five seconds, and the instance lists are written to the
//! folder. With `OLDWOLF_OWN_TREES` most of it is made by [`own_trees`] instead.
//! Without either switch the title is bound to the library directly.

use std::{
    collections::BTreeMap,
    ffi::c_void,
    io::Write,
    path::PathBuf,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use super::own_trees;
use victory_loader::{ImportResolver, Resolution};
use victory_pe::ImportSymbol;

const DLL: &str = "xboxbvhbuilder.dll";
const INSTANCE_BYTES: usize = 64;
/// Instance lists kept, the newest over the oldest, and trees whose first bytes
/// go with one.
const LISTS: usize = 6;
const TREES_PER_LIST: usize = 256;
const TREE_HEAD: usize = 256;

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct Build {
    pub(super) dest: u64,
    pub(super) kind: u32,
    flags: u32,
    pub(super) count: u32,
    pub(super) layout: u32,
    /// The address of the instances on the card, or a pointer to geometries.
    pub(super) what: u64,
    pub(super) source: u64,
    scratch: u64,
}

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Batched {
    build: Build,
    postbuilds: u32,
    postbuild: *const c_void,
    extra_bytes: usize,
    extra: *const c_void,
}

const _: () = assert!(size_of::<Build>() == 48 && size_of::<Batched>() == 80);

/// The library's own functions, in the order of [`NAMES`].
static REAL: [AtomicUsize; 7] = [const { AtomicUsize::new(0) }; 7];
/// The start of each decorated name up to the class.
const NAMES: [&str; 7] = [
    "?BuildRaytracingAccelerationStructure@",
    "?BuildRaytracingAccelerationStructureBatched2X@",
    "?CopyRaytracingAccelerationStructure@",
    "?RehydrateRaytracingAccelerationStructureBatched2X@",
    "?RehydrateRaytracingAccelerationStructureBatchedX@",
    "?RehydrateRaytracingAccelerationStructureX@",
    "?GetRaytracingAccelerationStructurePrebuildInfo@",
];

#[derive(Default)]
struct Seen {
    calls: [u64; 6],
    /// By destination: builds, instances, flags, list, whether it had a source.
    scenes: BTreeMap<u64, (u64, u32, u32, u64, bool)>,
    /// Fresh and refitted trees of single models, and their geometries.
    models: [u64; 2],
    geometries: u64,
    unpacked: u64,
    written: usize,
    packed: packed::Capture,
    since: Option<Instant>,
}

static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

fn folder() -> Option<&'static PathBuf> {
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOLDER
        .get_or_init(|| std::env::var_os("OLDWOLF_TREE_CALLS").filter(|v| !v.is_empty() && v != "0").map(PathBuf::from))
        .as_ref()
}

/// Copies title memory; false if any of it is not there.
pub(super) fn read(address: u64, bytes: &mut [u8]) -> bool {
    crate::guest::core_memory::hot::own::settle(address, bytes.len() as u64);
    let mut got = 0;
    // SAFETY: the system copies into a slice of ours and reports bad addresses.
    let ok = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            address as *const c_void,
            bytes.as_mut_ptr().cast(),
            bytes.len(),
            &mut got,
        )
    };
    ok != 0 && got == bytes.len()
}

/// Writes a scene's instances, and the head of the trees they name.
fn write_list(n: usize, dest: u64, list: u64, count: u32) -> std::io::Result<String> {
    let Some(folder) = folder() else { return Ok(String::new()) };
    let mut raw = vec![0u8; count as usize * INSTANCE_BYTES];
    if !read(list, &mut raw) {
        return Ok(format!("instances at {list:#x} are not readable"));
    }

    let mut trees: Vec<u64> = raw
        .chunks_exact(INSTANCE_BYTES)
        .map(|one| u64::from_le_bytes(one[56..64].try_into().unwrap_or_default()))
        .filter(|&tree| tree != 0)
        .collect();
    let used = trees.len();
    trees.sort_unstable();
    trees.dedup();
    let mut out = Vec::new();
    let mut readable = 0;
    for &tree in trees.iter().take(TREES_PER_LIST) {
        let mut head = [0u8; TREE_HEAD];
        readable += usize::from(read(tree, &mut head));
        out.write_all(&tree.to_le_bytes())?;
        out.write_all(&head)?;
    }
    for (name, bytes) in [(format!("tree-instances-{n}.bin"), raw), (format!("tree-heads-{n}.bin"), out)] {
        if packed::limit().is_some() {
            packed::send(name, bytes);
        } else {
            std::fs::write(folder.join(name), bytes)?;
        }
    }
    Ok(format!("scene={dest:#x} instances={count} with_a_tree={used} trees={} readable={readable}/{}", trees.len(), trees.len().min(TREES_PER_LIST)))
}

fn note(call: usize, builds: impl Iterator<Item = Build>) {
    let mut held = SEEN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let seen = held.get_or_insert_with(Seen::default);
    seen.calls[call] += 1;
    for build in builds {
        if call >= 3 {
            seen.unpacked += 1;
            seen.packed.record(call, build);
        } else if build.kind == 0 {
            let scene = seen.scenes.entry(build.dest).or_default();
            *scene = (scene.0 + 1, build.count, build.flags, build.what, build.source != 0);
        } else {
            seen.models[usize::from(build.flags & 0x20 != 0)] += 1;
            seen.geometries += u64::from(build.count);
        }
    }
    let since = *seen.since.get_or_insert_with(Instant::now);
    if since.elapsed().as_secs() < 5 {
        return;
    }
    let scenes = seen
        .scenes
        .iter()
        .map(|(dest, (times, count, flags, list, source))| {
            format!("{dest:#x}: x{times} instances={count} flags={flags:#x} list={list:#x} source={source}")
        })
        .collect::<Vec<_>>()
        .join("; ");
    eprintln!(
        "oldwolf tree calls | ms={} build={} batched={} copy={} unpack={:?} unpacked_trees={} | models new={} refit={} geometries={} | scenes [{scenes}]",
        since.elapsed().as_millis(),
        seen.calls[0],
        seen.calls[1],
        seen.calls[2],
        &seen.calls[3..],
        seen.unpacked,
        seen.models[0],
        seen.models[1],
        seen.geometries,
    );
    if own_trees::on() {
        own_trees::report();
    }
    let largest = seen.scenes.iter().max_by_key(|(_, scene)| scene.1).map(|(&dest, scene)| (dest, scene.3, scene.1));
    if let Some((dest, list, count)) = largest.filter(|&(_, _, count)| count > 200 && folder().is_some())
    {
        let n = seen.written % LISTS;
        match write_list(n, dest, list, count) {
            Ok(line) => eprintln!("oldwolf tree list | n={n} {line}"),
            Err(error) => eprintln!("oldwolf tree list | n={n} {error}"),
        }
        seen.written += 1;
    }
    let written = seen.written;
    let packed = std::mem::take(&mut seen.packed);
    *seen = Seen { written, packed, since: Some(Instant::now()), ..Seen::default() };
}

/// # Safety
/// `at` is null or points to `count` structures of the title.
unsafe fn builds(at: *const Build, count: u32) -> impl Iterator<Item = Build> {
    let count = if at.is_null() { 0 } else { count as usize };
    // SAFETY: the caller's promise.
    (0..count).map(move |i| unsafe { at.add(i).read_unaligned() })
}

macro_rules! real {
    ($n:expr, fn($($t:ty),*) $(-> $r:ty)?) => {
        // The address was taken from the library's export of this signature.
        std::mem::transmute::<usize, unsafe extern "system" fn($($t),*) $(-> $r)?>(REAL[$n].load(Ordering::Relaxed))
    };
}

type P = *mut c_void;

unsafe extern "system" fn build(this: P, commands: P, desc: *const Build, infos: u32, info: P) {
    note(0, unsafe { builds(desc, 1) });
    unsafe { real!(0, fn(P, P, *const Build, u32, P))(this, commands, desc, infos, info) }
}

unsafe extern "system" fn build_batched(this: P, commands: P, count: u32, descs: *const Batched) {
    let all = if descs.is_null() { 0 } else { count as usize };
    note(1, (0..all).map(|i| unsafe { (&raw const (*descs.add(i)).build).read_unaligned() }));
    if own_trees::on() {
        let rest: Vec<Batched> = (0..all)
            .map(|i| unsafe { descs.add(i).read_unaligned() })
            .filter(|one| !unsafe { own_trees::take(commands, one.build, one.postbuilds != 0) })
            .collect();
        if !rest.is_empty() {
            unsafe { real!(1, fn(P, P, u32, *const Batched))(this, commands, rest.len() as u32, rest.as_ptr()) };
        }
        return;
    }
    unsafe { real!(1, fn(P, P, u32, *const Batched))(this, commands, count, descs) }
}

unsafe extern "system" fn copy(this: P, commands: P, dest: u64, source: u64, mode: u32) {
    note(2, std::iter::empty());
    unsafe { real!(2, fn(P, P, u64, u64, u32))(this, commands, dest, source, mode) }
}

unsafe extern "system" fn unpack_batched2(this: P, commands: P, count: u32, descs: *const Build, sizes: *const u64) -> i32 {
    note(3, unsafe { builds(descs, count) });
    if own_trees::on() && unsafe { own_trees::unpack(commands, builds(descs, count)) } {
        return 0;
    }
    unsafe { real!(3, fn(P, P, u32, *const Build, *const u64) -> i32)(this, commands, count, descs, sizes) }
}

unsafe extern "system" fn unpack_batched(this: P, commands: P, count: u32, descs: *const Build) -> i32 {
    note(4, unsafe { builds(descs, count) });
    unsafe { real!(4, fn(P, P, u32, *const Build) -> i32)(this, commands, count, descs) }
}

unsafe extern "system" fn unpack(this: P, device: P, desc: *const Build) -> i32 {
    note(5, unsafe { builds(desc, 1) });
    unsafe { real!(5, fn(P, P, *const Build) -> i32)(this, device, desc) }
}

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Inputs {
    kind: u32,
    flags: u32,
    count: u32,
    layout: u32,
    what: u64,
}

/// How much memory the title is told to give a scene's tree: what we make for it
/// has to fit in there. One line for each count that was not asked for before.
unsafe extern "system" fn sizes(this: P, inputs: *const Inputs, stream: P, info: *mut [u64; 3]) {
    unsafe { real!(6, fn(P, *const Inputs, P, *mut [u64; 3]))(this, inputs, stream, info) };
    if inputs.is_null() || info.is_null() {
        return;
    }
    // SAFETY: the library has just read the one and written the other.
    let (inputs, [result, scratch, update]) = unsafe { (inputs.read_unaligned(), info.read_unaligned()) };
    static ASKED: Mutex<std::collections::BTreeSet<(u32, u32)>> = Mutex::new(std::collections::BTreeSet::new());
    let mut asked = ASKED.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if inputs.kind == 0 && asked.len() < 200 && asked.insert((inputs.count, inputs.flags)) {
        eprintln!(
            "oldwolf tree size | instances={} flags={:#x} result={result} scratch={scratch} update={update}",
            inputs.count, inputs.flags
        );
    }
}

/// Puts the functions above in front of the library's.
pub(super) struct Resolver<'a>(pub &'a dyn ImportResolver);

impl ImportResolver for Resolver<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.0.resolve(dll, symbol);
        let (Resolution::Found { address, provenance }, ImportSymbol::Name { name, .. }) = (found, symbol) else {
            return found;
        };
        if folder().is_none() && !own_trees::on() || !dll.eq_ignore_ascii_case(DLL) {
            return found;
        }
        let Some(n) = NAMES.iter().position(|start| name.starts_with(start)) else { return found };
        REAL[n].store(address, Ordering::Relaxed);
        eprintln!("oldwolf tree calls | bound {}", NAMES[n]);
        let ours = [
            build as *const (),
            build_batched as *const (),
            copy as *const (),
            unpack_batched2 as *const (),
            unpack_batched as *const (),
            unpack as *const (),
            sizes as *const (),
        ][n];
        Resolution::Found { address: ours as usize, provenance }
    }
}

/// OWPACK01 (little endian): 80-byte header followed by 32-byte section records,
/// then the raw data. Each snapshot owns all its bytes before the hook returns.
pub(super) mod packed {
    use super::{Build, folder, read};
    use std::{collections::HashSet, path::PathBuf, sync::{OnceLock, mpsc}};

    /// `OLDWOLF_TREE_PACKED_MIB`, else 512.
    fn cap() -> usize {
        static CAP: OnceLock<usize> = OnceLock::new();
        *CAP.get_or_init(|| {
            let mib = std::env::var("OLDWOLF_TREE_PACKED_MIB").ok().and_then(|v| v.trim().parse::<usize>().ok());
            mib.unwrap_or(512).clamp(1, 3072) << 20
        })
    }
    /// Files that may wait for the disk.
    const IN_LINE: usize = 256;
    pub(in crate::title) const HEADER: usize = 80;
    pub(in crate::title) const ENTRY: usize = 32;
    const DESC: usize = 56;
    const BAD_READ: u32 = 1;
    const INVALID: u32 = 2;
    const TOO_BIG: u32 = 3;
    const ABSENT: u32 = 4;
    pub(in crate::title) const SOURCE: u32 = 1;
    pub(in crate::title) const GEOMETRY: u32 = 2;
    pub(in crate::title) const VERTICES: u32 = 3;
    pub(in crate::title) const INDICES: u32 = 4;
    pub(in crate::title) const TRANSFORM: u32 = 5;
    const AABBS: u32 = 6;
    /// Where packed vertices lie: three floats of offset, which axis has 16 bits,
    /// three floats of scale, right in front of the vertices.
    pub(in crate::title) const PLACE: u32 = 7;
    const PLACE_BYTES: u64 = 32;

    /// Why a file has no vertices, by the state and the address of the entry.
    pub(in crate::title) fn why_not(state: u32, address: u64) -> &'static str {
        match state {
            BAD_READ if address == 0 => "no vertices: no address",
            BAD_READ => "no vertices: nothing to read there yet",
            INVALID => "no vertices: a format we do not know",
            TOO_BIG => "no vertices: too many bytes",
            ABSENT => "no vertices: none counted",
            _ => "no vertices",
        }
    }

    fn word(b: &[u8], i: usize) -> u32 {
        u32::from_le_bytes(b[i..i+4].try_into().unwrap())
    }

    fn long(b: &[u8], i: usize) -> u64 {
        u64::from_le_bytes(b[i..i+8].try_into().unwrap())
    }

    fn put(b: &mut [u8], i: usize, x: u32) {
        b[i..i+4].copy_from_slice(&x.to_le_bytes());
    }

    fn address(b: &mut [u8], i: usize, x: u64) {
        b[i..i+8].copy_from_slice(&x.to_le_bytes());
    }

    // Access only the last element's actual bytes, not padding past the buffer.
    fn span(n: u64, stride: u64, width: u64) -> u64 {
        if n == 0 { return 0 }
        if width == 0 || (n > 1 && stride < width) { return u64::MAX }
        (n - 1).saturating_mul(stride).saturating_add(width)
    }

    /// Format 53 with the top bit of its first word is the title's own list: a
    /// head of 12 bytes, 16 for each cluster, 4 for each triangle, then the
    /// vertices of the clusters, 2 bytes each.
    fn index_size(at: u64, format: u32, count: u32) -> u64 {
        let width = match format { 39 | 42 => 4, 53 | 57 => 2, _ => 0 };
        let mut head = [0; 12];
        if format == 53 && at != 0 && count != 0 && read(at, &mut head) && word(&head, 0) >> 31 != 0 {
            let tag = word(&head, 0);
            let clusters = u64::from(tag & if tag >> 30 & 1 != 0 { 0xffff } else { 0x3fff_ffff });
            let triangles = u64::from(word(&head, 4));
            let vertices = u64::from(word(&head, 8));
            if (1..=triangles).contains(&clusters) && triangles * 3 == u64::from(count)
                && (1..=clusters * 128).contains(&vertices)
            {
                return 12 + 16 * clusters + 4 * triangles + 2 * vertices;
            }
        }
        span(u64::from(count), width, width)
    }

    /// How many vertices the list names. The count in the description can be the
    /// room of a whole pool, of which not all is there.
    fn vertices_named(at: u64, bytes: u64, format: u32) -> Option<u64> {
        if at == 0 || bytes == 0 || bytes > 64 << 20 { return None }
        let mut list = vec![0; bytes as usize];
        if !read(at, &mut list) { return None }
        let top = match format {
            39 | 42 => list.as_chunks::<4>().0.iter().map(|four| u32::from_le_bytes(*four)).max()?,
            _ => match super::super::tree_make::indices(&list) {
                Ok(all) => u32::from(all.into_iter().max()?),
                Err(_) => u32::from(list.as_chunks::<2>().0.iter().map(|two| u16::from_le_bytes(*two)).max()?),
            },
        };
        Some(u64::from(top) + 1)
    }

    fn vertex_size(dxgi: u32) -> u64 {
        match dxgi {
            6 => 12, // R32G32B32_FLOAT
            10 | 11 | 13 | 16 => 8,
            24 | 28 | 31 | 34 | 35 | 37 => 4,
            49 | 51 => 2,
            _ => 0,
        }
    }

    struct File {
        data: Vec<u8>,
        next: usize,
        budget: usize,
    }

    impl File {
        fn reserve(&mut self, len: u64) -> bool {
            let used = self.data.len();
            if len > (self.budget - used) as u64 { return false }
            let end = used + len as usize;
            if end <= self.data.capacity() { return true }
            // Avoid moving a large source again for every small geometry.
            let grow = self.data.capacity().clamp(4096, 4 << 20);
            let capacity = end.max(used + grow).min(self.budget);
            self.data.try_reserve_exact(capacity - used).is_ok()
        }

        // kind, geometry ordinal, original pointer, requested length, offset, status.
        // Length is also the stored size on success. Failure never exposes partial data.
        fn section(&mut self, kind: u32, index: u32, ptr: u64, len: u64, mut status: u32) -> bool {
            let i = self.next;
            self.next += ENTRY;
            let at = self.data.len();
            if status == 0 {
                if len == 0 {
                    status = ABSENT;
                } else if len == u64::MAX {
                    status = INVALID;
                } else if ptr == 0 || ptr.checked_add(len).is_none() {
                    status = BAD_READ;
                } else if !self.reserve(len) {
                    status = TOO_BIG;
                } else {
                    self.data.resize(at + len as usize, 0);
                    if !read(ptr, &mut self.data[at..]) {
                        self.data.truncate(at);
                        status = BAD_READ;
                    }
                }
            }
            put(&mut self.data, i, kind);
            put(&mut self.data, i+4, index);
            address(&mut self.data, i+8, ptr);
            address(&mut self.data, i+16, len);
            put(&mut self.data, i+24, if status == 0 { at as u32 } else { 0 });
            put(&mut self.data, i+28, status);
            status == 0
        }

        fn geometry(&mut self, b: Build, index: u32) {
            let stride = if b.layout == 1 { 8 } else { DESC as u64 };
            let slot = b.what.checked_add(u64::from(index)*stride);
            let mut ptr = slot.unwrap_or(0);
            let mut status = 0;
            if b.what == 0 || ptr == 0 {
                status = BAD_READ;
            } else if b.layout == 1 {
                let mut p = [0; 8];
                if read(ptr, &mut p) { ptr = u64::from_le_bytes(p) } else { status = BAD_READ }
            } else if b.layout != 0 {
                status = INVALID;
            }
            let at = self.data.len();
            if !self.section(GEOMETRY, index, ptr, DESC as u64, status) { return }
            let d = &self.data[at..];
            match word(d, 0) {
                0 => {
                    let transform = long(d, 8);
                    let indices = long(d, 32);
                    let vertices = long(d, 40);
                    let ii = index_size(indices, word(d, 16), word(d, 24));
                    let count = u64::from(word(d, 28));
                    let count = vertices_named(indices, ii, word(d, 16)).map_or(count, |named| named.min(count));
                    let vi = span(count, long(d, 48), vertex_size(word(d, 20)));
                    let packed = (word(d, 20), long(d, 48)) == (16, 8) && vertices >= PLACE_BYTES;
                    self.section(VERTICES, index, vertices, vi, 0);
                    self.section(INDICES, index, indices, ii, 0);
                    self.section(TRANSFORM, index, transform, if transform == 0 { 0 } else { 48 }, 0);
                    let (at, size) = if packed { (vertices - PLACE_BYTES, PLACE_BYTES) } else { (0, 0) };
                    self.section(PLACE, index, at, size, 0);
                }
                1 => {
                    let size = span(long(d, 8), long(d, 24), 24);
                    self.section(AABBS, index, long(d, 16), size, 0);
                }
                _ => { put(&mut self.data, 24, INVALID); }
            }
        }
    }

    #[derive(Default)]
    pub(super) struct Capture {
        seen: HashSet<(u64, u64, u32, u32)>,
        bytes: usize,
    }

    impl Capture {
        fn snapshot(&mut self, call: usize, b: Build, count: usize) -> Option<Vec<u8>> {
            let budget = cap() - self.bytes;
            if self.seen.len() >= count || budget < HEADER + ENTRY { return None }
            let mut head = [0; 64];
            let ok = b.source != 0 && read(b.source, &mut head);
            // XboxBvh4Header.totalSizeIn64BNodes (+4), crc32 (+8).
            let nodes = word(&head, 4);
            let key = if ok { (b.source, 0, nodes, word(&head, 8)) } else { (b.source, b.dest, 0, 0) };
            if !self.seen.insert(key) { return None }
            let mut n = b.count as usize;
            let mut error = 0;
            if b.kind != 1 || b.layout > 1 {
                n = 0;
                error = INVALID;
            } else if n > (budget - HEADER - ENTRY) / (5 * ENTRY) {
                n = 0;
                error = TOO_BIG;
            }
            let table = HEADER + ENTRY * (1 + 5*n);
            let mut data = Vec::new();
            data.try_reserve_exact(table).ok()?;
            data.resize(table, 0);
            data[..8].copy_from_slice(b"OWPACK01");
            put(&mut data, 8, call as u32);
            put(&mut data, 12, HEADER as u32);
            put(&mut data, 24, error);
            put(&mut data, 28, ENTRY as u32);
            address(&mut data, 32, b.dest);
            for (j, x) in [b.kind, b.flags, b.count, b.layout].into_iter().enumerate() {
                put(&mut data, 40+4*j, x);
            }
            address(&mut data, 56, b.what);
            address(&mut data, 64, b.source);
            address(&mut data, 72, b.scratch);
            let mut f = File { data, next: HEADER, budget };
            let status = if !ok { BAD_READ } else if nodes == 0 { INVALID } else { 0 };
            f.section(SOURCE, u32::MAX, b.source, u64::from(nodes)*64, status);
            for index in 0..n { f.geometry(b, index as u32); }
            put(&mut f.data, 16, ((f.next - HEADER)/ENTRY) as u32);
            let size = f.data.len();
            put(&mut f.data, 20, size as u32);
            self.bytes += size;
            Some(f.data)
        }

        // Called under SEEN, but the writer never takes that lock.
        pub(super) fn record(&mut self, call: usize, b: Build) {
            let Some(limit) = limit() else { return };
            if let Some(data) = self.snapshot(call, b, limit) {
                let n = self.seen.len();
                send(format!("packed-{n:05}.owp"), data);
            }
        }
    }

    /// A tree as it lies there now, with all it is made from.
    pub(in crate::title) fn whole(b: Build) -> Option<Vec<u8>> {
        Capture::default().snapshot(3, b, usize::MAX)
    }

    pub(super) fn limit() -> Option<usize> {
        static LIMIT: OnceLock<Option<usize>> = OnceLock::new();
        *LIMIT.get_or_init(|| {
            folder()?;
            std::env::var("OLDWOLF_TREE_PACKED").ok()?.parse().ok().filter(|&n| n > 0)
        })
    }

    fn write(dir: &std::path::Path, name: &str, bytes: &[u8]) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join(name), bytes)
    }

    pub(super) fn send(name: String, data: Vec<u8>) {
        static TX: OnceLock<Option<mpsc::SyncSender<(String, Vec<u8>)>>> = OnceLock::new();
        let tx = TX.get_or_init(|| {
            let dir: PathBuf = folder()?.clone();
            let (tx, rx) = mpsc::sync_channel::<(String, Vec<u8>)>(IN_LINE);
            std::thread::Builder::new().name("tree-writer".into()).spawn(move || {
                for (name, bytes) in rx {
                    if name.ends_with(".owp") {
                        let mut good = 0;
                        let mut total = 0;
                        for rec in bytes[HEADER..].chunks_exact(ENTRY).take(word(&bytes, 16) as usize) {
                            if word(rec, 0) == VERTICES {
                                total += 1;
                                good += usize::from(word(rec, 28) == 0);
                            }
                        }
                        let call = ["unpack_batched2", "unpack_batched", "unpack"][word(&bytes, 8) as usize - 3];
                        eprintln!("oldwolf tree capture | {name} {call} source_status={} vertices={good}/{total}",
                            word(&bytes, HEADER+28));
                    }
                    if let Err(e) = write(&dir, &name, &bytes) {
                        eprintln!("oldwolf tree capture | {name}: {e}");
                    }
                }
            }).ok()?;
            Some(tx)
        });
        if tx.as_ref().is_none_or(|s| s.send((name, data)).is_err()) {
            eprintln!("oldwolf tree capture | writer unavailable");
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn packed_round_trip() {
            let mut source = [0x6a; 192];
            put(&mut source, 4, 3);
            let v = [0x45u8; 44]; // 3 float3, stride 16
            let i = [0u8, 0, 1, 0, 2, 0];
            let m = [0x32u8; 48];
            let mut d = [0; DESC];
            address(&mut d, 8, m.as_ptr() as u64);
            put(&mut d, 16, 57);
            put(&mut d, 20, 6);
            put(&mut d, 24, 3);
            put(&mut d, 28, 3);
            address(&mut d, 32, i.as_ptr() as u64);
            address(&mut d, 40, v.as_ptr() as u64);
            address(&mut d, 48, 16);
            let mut b = Build { dest: 123, kind: 1, flags: 9, count: 1, layout: 0,
                what: d.as_ptr() as u64, source: source.as_ptr() as u64, scratch: 55 };
            let mut c = Capture::default();
            let bytes = c.snapshot(3, b, 2).unwrap();
            assert!(c.snapshot(4, b, 2).is_none());
            let dir = std::env::temp_dir().join(format!("ow-tree-{}", std::process::id()));
            write(&dir, "test.owp", &bytes).unwrap();
            let file = std::fs::read(dir.join("test.owp")).unwrap();
            std::fs::remove_file(dir.join("test.owp")).unwrap();
            let _ = std::fs::remove_dir(dir);
            assert_eq!(file, bytes);
            assert_eq!(&file[..8], b"OWPACK01");
            assert_eq!(word(&file, 8), 3);
            assert_eq!(word(&file, 16), 6);
            assert_eq!([0, 28].map(|x| word(&file, HEADER + 5*ENTRY + x)), [PLACE, ABSENT]);
            assert_eq!(word(&file, 20) as usize, file.len());
            assert_eq!(long(&file, 32), b.dest);
            assert_eq!([40,44,48,52].map(|x| word(&file,x)), [1,9,1,0]);
            assert_eq!([56,64,72].map(|x| long(&file,x)), [b.what,b.source,b.scratch]);
            for (j, raw) in [&source[..], &d[..], &v[..], &i[..], &m[..]].into_iter().enumerate() {
                let p = HEADER + ENTRY*j;
                assert_eq!(word(&file, p), j as u32 + 1);
                assert_eq!(word(&file, p+28), 0);
                let at = word(&file, p+24) as usize;
                assert_eq!(&file[at..at+long(&file,p+16) as usize], raw);
            }
            let pointer = d.as_ptr() as u64;
            b.layout = 1;
            b.what = (&pointer as *const u64) as u64;
            address(&mut d, 40, 1);
            b.source = 1;
            let bad = c.snapshot(5, b, 2).unwrap();
            assert_eq!(word(&bad, HEADER+28), BAD_READ);
            assert_eq!(word(&bad, HEADER+ENTRY+28), 0);
            assert_eq!(word(&bad, HEADER+2*ENTRY+28), BAD_READ);
            assert_eq!(word(&bad, HEADER+3*ENTRY+28), 0);
            b.dest += 1;
            assert!(c.snapshot(5, b, 2).is_none());
            let mut c = Capture { bytes: cap() - HEADER - ENTRY, ..Capture::default() };
            let limited = c.snapshot(4, b, 3).unwrap();
            assert_eq!(word(&limited, 24), TOO_BIG);
            assert_eq!(c.bytes, cap());
        }

        #[test]
        fn packed_indices_and_place() {
            let mut list = [0u8; 188];
            for (at, x) in [(0, 0x8000_0001), (4, 20), (8, 40)] {
                put(&mut list, at, x);
            }
            let at = list.as_ptr() as u64;
            assert_eq!([(53, 60), (53, 63), (57, 60), (39, 60)].map(|(format, n)| index_size(at, format, n)), [188, 126, 120, 240]);
            let vertices = [0x31u8; 32 + 40 * 8];
            let mut d = [0; DESC];
            for (at, x) in [(16, 53), (20, 16), (24, 60), (28, 40)] {
                put(&mut d, at, x);
            }
            address(&mut d, 32, at);
            address(&mut d, 40, vertices.as_ptr() as u64 + 32);
            address(&mut d, 48, 8);
            let b = Build { dest: 0, kind: 1, flags: 0, count: 1, layout: 0, what: d.as_ptr() as u64, source: 0, scratch: 0 };
            let mut f = File { data: vec![0; 5 * ENTRY], next: 0, budget: 1 << 20 };
            f.geometry(b, 0);
            let place = &f.data[4 * ENTRY..5 * ENTRY];
            assert_eq!((word(place, 0), long(place, 16), word(place, 28)), (PLACE, 32, 0));
            assert_eq!(long(place, 8), vertices.as_ptr() as u64);
        }
    }
}
