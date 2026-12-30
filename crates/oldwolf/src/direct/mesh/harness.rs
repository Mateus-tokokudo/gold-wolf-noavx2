//! Offline RX 580 replay-vs-VS mesh equality harness + live draw input capture
//! (`OLDWOLF_MESH_CAPTURE=<hash,...>`, default OFF; CLI: `oldwolf mesh-compare`).
//!
//! For any mesh `.owc` and captured (or synthetic fake) draw inputs, runs:
//!   (a) the current compute replay path (`direct/mesh/replay.rs` ABI), and
//!   (b) a pluggable [`VsPathEvaluator`] (stub, to be filled with the new VS path,
//!       using [`evaluate_vs_via_gs_capture`] to read back exact IEEE-754 `gl_Position`
//!       and all attribute rows on RX 580 with `rasterizerDiscardEnable = true`),
//! then compares clip positions + all vertex attributes bit-for-bit and by max ULP.

use std::{
    collections::HashSet,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

use anyhow::{Context, Result, bail, ensure};
use ash::vk;

use crate::{
    direct::bindless,
    gpu::Gpu,
    memory::{Buffer, Placement},
    spirv::{
        lower::mesh::{DRAW_BYTES, GROUP_BASE, HEADER, HEADER_BYTES, Replay},
        words::{Module, Type, op},
    },
};

const CAPTURE_MAGIC: &[u8; 8] = b"OWMC1\0\0\0";
const CAPTURE_VERSION: u32 = 1;
const MAX_CAPTURE_BUFFERS: usize = 16;
const MAX_CAPTURE_BUFFER_BYTES: u64 = 4 << 20;
const MAX_CAPTURE_TOTAL_BYTES: u64 = 32 << 20;
const MAX_CAPTURE_WILDCARD_SHADERS: usize = 64;

// ---- Live capture switch: OLDWOLF_MESH_CAPTURE=<hash,...> ----

struct CaptureConfig {
    patterns: Vec<String>,
    wildcard: bool,
    dir: PathBuf,
}

fn capture_config() -> Option<&'static CaptureConfig> {
    static CFG: OnceLock<Option<CaptureConfig>> = OnceLock::new();
    CFG.get_or_init(|| {
        let raw = std::env::var("OLDWOLF_MESH_CAPTURE").ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "0" {
            return None;
        }
        let mut patterns = Vec::new();
        let mut wildcard = false;
        for part in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if part == "*" {
                wildcard = true;
            } else {
                patterns.push(part.strip_prefix("vs=").unwrap_or(part).to_ascii_lowercase());
            }
        }
        if !wildcard && patterns.is_empty() {
            return None;
        }
        let dir = std::env::var_os("OLDWOLF_MESH_CAPTURE_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                crate::direct::pipeline::shader_directory()
                    .unwrap_or_else(|_| PathBuf::from("."))
                    .join("mesh-captures")
            });
        Some(CaptureConfig {
            patterns,
            wildcard,
            dir,
        })
    })
    .as_ref()
}

pub(in crate::direct) fn capture_armed() -> bool {
    capture_config().is_some()
}

fn captured_set() -> &'static Mutex<HashSet<String>> {
    static SET: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    SET.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Checks if `label` matches `OLDWOLF_MESH_CAPTURE=<hash,...>` and claims its
/// single capture slot. Returns `(shader_hash, output_path)` once per shader.
pub(in crate::direct) fn claim_live_capture(label: &str) -> Option<(String, PathBuf)> {
    let cfg = capture_config()?;
    let hash = super::stats::mesh_hash_from_label(label).to_ascii_lowercase();
    if hash.is_empty() {
        return None;
    }
    let matched = cfg.wildcard
        || cfg
            .patterns
            .iter()
            .any(|p| hash.starts_with(p.as_str()) || p.starts_with(hash.as_str()));
    if !matched {
        return None;
    }
    let mut set = captured_set().lock().unwrap_or_else(|e| e.into_inner());
    if set.contains(&hash) || (cfg.wildcard && set.len() >= MAX_CAPTURE_WILDCARD_SHADERS) {
        return None;
    }
    set.insert(hash.clone());
    let path = cfg.dir.join(format!("{hash}.owmc"));
    Some((hash, path))
}

// ---- OWMC1 binary capture format ----

/// Kind of captured GPU buffer in an `OWMC1` input snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum CapturedBufferKind {
    RootBda = 0,
    BindlessSlot = 1,
    Topology = 2,
    VertexData = 3,
}

impl CapturedBufferKind {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::RootBda),
            1 => Ok(Self::BindlessSlot),
            2 => Ok(Self::Topology),
            3 => Ok(Self::VertexData),
            _ => bail!("unknown OWMC1 buffer kind {v}"),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CapturedBuffer {
    pub(crate) kind: CapturedBufferKind,
    pub(crate) slot: u32,
    pub(crate) original_va: u64,
    pub(crate) stride: u32,
    pub(crate) data: Vec<u8>,
}

/// Complete captured inputs for one mesh draw (`OWMC1`).
#[derive(Clone)]
pub(crate) struct MeshInputCapture {
    pub(crate) shader_hash: String,
    pub(crate) replay: Replay,
    pub(crate) groups: u32,
    pub(crate) push: [u32; 32],
    pub(crate) buffers: Vec<CapturedBuffer>,
}

impl MeshInputCapture {
    /// Deterministic synthetic inputs so the equality harness runs before any live capture exists.
    pub(crate) fn fake_for_shader(shader_hash: &str, replay: Replay, groups: u32) -> Self {
        let mut push = [0u32; 32];
        // Non-trivial float scale in push[0] (1.25f) and deterministic seed words.
        push[0] = 1.25f32.to_bits();
        push[1] = 0.5f32.to_bits();
        push[2] = 0x0000_0001;
        let mut fake_buf = vec![0u8; 4096];
        for (i, chunk) in fake_buf.chunks_exact_mut(4).enumerate() {
            let v = (i as u32).wrapping_mul(0x9e37_79b9);
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        Self {
            shader_hash: shader_hash.to_owned(),
            replay,
            groups: groups.max(1),
            push,
            buffers: vec![CapturedBuffer {
                kind: CapturedBufferKind::BindlessSlot,
                slot: 0,
                original_va: 0,
                stride: 16,
                data: fake_buf,
            }],
        }
    }

    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(CAPTURE_MAGIC);
        out.extend_from_slice(&CAPTURE_VERSION.to_le_bytes());
        let hash_bytes = self.shader_hash.as_bytes();
        out.extend_from_slice(&(hash_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(hash_bytes);
        for w in [
            self.replay.vertices,
            self.replay.primitives,
            self.replay.vertex_bytes,
            self.groups,
        ] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for w in self.push {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&(self.buffers.len() as u32).to_le_bytes());
        for b in &self.buffers {
            out.push(b.kind as u8);
            out.extend_from_slice(&[0u8; 3]);
            out.extend_from_slice(&b.slot.to_le_bytes());
            out.extend_from_slice(&b.original_va.to_le_bytes());
            out.extend_from_slice(&b.stride.to_le_bytes());
            out.extend_from_slice(&(b.data.len() as u32).to_le_bytes());
            out.extend_from_slice(&b.data);
        }
        out
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() >= 16, "OWMC1 capture truncated");
        ensure!(&bytes[..8] == CAPTURE_MAGIC, "invalid OWMC1 magic");
        let mut at = 8usize;
        let read_u32 = |at: &mut usize| -> Result<u32> {
            let s = bytes.get(*at..*at + 4).context("OWMC1 EOF u32")?;
            *at += 4;
            Ok(u32::from_le_bytes(s.try_into()?))
        };
        let read_u64 = |at: &mut usize| -> Result<u64> {
            let s = bytes.get(*at..*at + 8).context("OWMC1 EOF u64")?;
            *at += 8;
            Ok(u64::from_le_bytes(s.try_into()?))
        };
        let ver = read_u32(&mut at)?;
        ensure!(ver == CAPTURE_VERSION, "unsupported OWMC1 version {ver}");
        let hash_len = read_u32(&mut at)? as usize;
        let hash_slice = bytes.get(at..at + hash_len).context("OWMC1 EOF hash")?;
        at += hash_len;
        let shader_hash = std::str::from_utf8(hash_slice)
            .context("OWMC1 invalid utf8 hash")?
            .to_owned();
        let vertices = read_u32(&mut at)?;
        let primitives = read_u32(&mut at)?;
        let vertex_bytes = read_u32(&mut at)?;
        let groups = read_u32(&mut at)?;
        let mut push = [0u32; 32];
        for w in &mut push {
            *w = read_u32(&mut at)?;
        }
        let buf_count = read_u32(&mut at)? as usize;
        ensure!(buf_count <= 256, "OWMC1 buffer count {buf_count} too large");
        let mut buffers = Vec::with_capacity(buf_count);
        for _ in 0..buf_count {
            let kind = CapturedBufferKind::from_u8(*bytes.get(at).context("OWMC1 EOF kind")?)?;
            at += 4;
            let slot = read_u32(&mut at)?;
            let original_va = read_u64(&mut at)?;
            let stride = read_u32(&mut at)?;
            let len = read_u32(&mut at)? as usize;
            let data = bytes.get(at..at + len).context("OWMC1 EOF buf data")?.to_vec();
            at += len;
            buffers.push(CapturedBuffer {
                kind,
                slot,
                original_va,
                stride,
                data,
            });
        }
        ensure!(at == bytes.len(), "OWMC1 trailing bytes ({} != {})", at, bytes.len());
        Ok(Self {
            shader_hash,
            replay: Replay {
                vertices,
                primitives,
                vertex_bytes,
            },
            groups,
            push,
            buffers,
        })
    }

    pub(crate) fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
        {
            let f = File::create(&tmp)?;
            let mut w = BufWriter::new(f);
            w.write_all(&self.encode())?;
            w.flush()?;
        }
        fs::rename(&tmp, path).inspect_err(|_| {
            let _ = fs::remove_file(&tmp);
        })?;
        Ok(())
    }

    pub(crate) fn load(path: &Path) -> Result<Self> {
        let raw = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Self::decode(&raw).with_context(|| format!("decode {}", path.display()))
    }
}

// ---- Pending live capture (GPU copy -> disk on retire) ----

struct StagedBufferMeta {
    kind: CapturedBufferKind,
    slot: u32,
    original_va: u64,
    stride: u32,
    staging_offset: u64,
    size: u64,
}

pub(in crate::direct) struct PendingInputCapture {
    path: PathBuf,
    shader_hash: String,
    replay: Replay,
    direct_groups: u32,
    groups_staging_offset: Option<u64>,
    push: [u32; 32],
    staging: Buffer,
    entries: Vec<StagedBufferMeta>,
    saved: Mutex<bool>,
}

impl PendingInputCapture {
    /// Record GPU copies of a draw's bindless buffer inputs (and indirect group count
    /// if applicable) into a mapped staging buffer so `complete()` can save `<hash>.owmc`
    /// once the GPU submission retires (safe on both legacy and `OLDWOLF_CORE_THREADS=1`).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::direct) unsafe fn record(
        gpu: &Arc<Gpu>,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        path: PathBuf,
        shader_hash: String,
        replay: Replay,
        direct_groups: u32,
        indirect_header: Option<(vk::Buffer, u64)>,
        push: [u32; 32],
        sources: &[(CapturedBufferKind, u32, Arc<Buffer>, u64, u64, u32)],
    ) -> Result<Self> {
        let mut cursor = if indirect_header.is_some() { 16u64 } else { 0u64 };
        let mut entries = Vec::new();
        let mut copies: Vec<(vk::Buffer, vk::BufferCopy)> = Vec::new();
        for (kind, slot, buf, off, size, stride) in sources.iter().take(MAX_CAPTURE_BUFFERS) {
            let len = (*size).min(MAX_CAPTURE_BUFFER_BYTES);
            if len == 0 || *off + len > buf.size || cursor + len > MAX_CAPTURE_TOTAL_BYTES {
                continue;
            }
            let staging_offset = cursor.next_multiple_of(16);
            cursor = staging_offset + len;
            entries.push(StagedBufferMeta {
                kind: *kind,
                slot: *slot,
                original_va: buf.address + *off,
                stride: *stride,
                staging_offset,
                size: len,
            });
            copies.push((
                buf.handle,
                vk::BufferCopy::default()
                    .src_offset(*off)
                    .dst_offset(staging_offset)
                    .size(len),
            ));
        }
        let total = cursor.max(16);
        let staging = Buffer::new(gpu, total, Placement::Mapped)?;
        let groups_staging_offset = indirect_header.map(|_| 0u64);
        unsafe {
            if let Some((hbuf, hoff)) = indirect_header {
                let region = [vk::BufferCopy::default()
                    .src_offset(hoff)
                    .dst_offset(0)
                    .size(4)];
                d.cmd_copy_buffer(cmd, hbuf, staging.handle, &region);
            }
            for (src_handle, region) in copies {
                d.cmd_copy_buffer(cmd, src_handle, staging.handle, &[region]);
            }
            let mem = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mem));
        }
        Ok(Self {
            path,
            shader_hash,
            replay,
            direct_groups,
            groups_staging_offset,
            push,
            staging,
            entries,
            saved: Mutex::new(false),
        })
    }

    pub(in crate::direct) fn complete(&self) {
        let mut guard = self.saved.lock().unwrap_or_else(|e| e.into_inner());
        if *guard {
            return;
        }
        *guard = true;
        let Some(base) = self.staging.coherent_address() else {
            return;
        };
        let ptr = base.as_ptr().cast::<u8>();
        let groups = if let Some(off) = self.groups_staging_offset {
            unsafe { ptr.add(off as usize).cast::<u32>().read_unaligned() }
        } else {
            self.direct_groups
        };
        if groups == 0 {
            // Release claim so a later non-empty draw of the same hash can capture.
            captured_set()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.shader_hash);
            return;
        }
        let mut buffers = Vec::with_capacity(self.entries.len());
        for e in &self.entries {
            let slice = unsafe {
                std::slice::from_raw_parts(ptr.add(e.staging_offset as usize), e.size as usize)
            };
            buffers.push(CapturedBuffer {
                kind: e.kind,
                slot: e.slot,
                original_va: e.original_va,
                stride: e.stride,
                data: slice.to_vec(),
            });
        }
        let capture = MeshInputCapture {
            shader_hash: self.shader_hash.clone(),
            replay: self.replay,
            groups: groups.min(64),
            push: self.push,
            buffers,
        };
        match capture.save(&self.path) {
            Ok(()) => eprintln!(
                "oldwolf mesh input captured | hash={} groups={} buffers={} path={}",
                self.shader_hash,
                capture.groups,
                capture.buffers.len(),
                self.path.display(),
            ),
            Err(error) => eprintln!(
                "oldwolf mesh input capture save failed | hash={} | {error:#}",
                self.shader_hash,
            ),
        }
    }
}

// ---- Loaded mesh shader (.owc or synthetic self-test) ----

pub(crate) struct LoadedMeshShader {
    pub(crate) shader_hash: String,
    pub(crate) replay: Replay,
    pub(crate) compute_words: Vec<u32>,
    pub(crate) vertex_rows: u32,
}

impl LoadedMeshShader {
    /// Load a cached mesh `.owc` from disk (e.g. `shader-warm-ow3d-strict-copy\native\<hash>.owc`).
    pub(crate) fn from_owc(path: &Path) -> Result<Self> {
        let prepared = bindless::Prepared::load_cached_file(path)
            .with_context(|| format!("not a valid OWN4 cache file: {}", path.display()))?
            .map_err(|e| anyhow::anyhow!("cached shader error in {}: {e}", path.display()))?;
        let replay = prepared
            .mesh_replay
            .with_context(|| format!("{} is not a mesh replay shader", path.display()))?;
        let compute_words = prepared
            .load_words()
            .map_err(|e| anyhow::anyhow!("load SPIR-V words from {}: {e}", path.display()))?;
        let shader_hash = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "unknown".to_owned());
        let vertex_rows = (replay.vertex_bytes / 16).max(1);
        Ok(Self {
            shader_hash,
            replay,
            compute_words,
            vertex_rows,
        })
    }

    /// Build a self-contained deterministic SPIR-V 1.3 mesh replay compute shader
    /// for offline self-testing before any live `.owmc` capture exists.
    /// Emits 4 triangles (12 vertices, 3 vec4 rows = Position + attr0 + attr1 = 48 B/vertex)
    /// per workgroup using `push[0]` (scale f32) and `push[29]` (`GROUP_BASE`).
    pub(crate) fn synthetic_self_test() -> Self {
        const PHYSICAL: u32 = 5349;
        const PUSH_CONSTANT: u32 = 9;
        const INPUT: u32 = 1;
        const BUILT_IN: u32 = 11;
        const BLOCK: u32 = 2;
        const OFFSET: u32 = 35;
        const ARRAY_STRIDE: u32 = 6;
        const ALIGNED: u32 = 2;

        let replay = Replay {
            vertices: 12,
            primitives: 4,
            vertex_bytes: 48, // row 0 = Position, row 1 = attr0, row 2 = attr1
        };
        let mut m = Module::new();
        m.capability(1); // Shader
        m.capability(11); // Int64
        m.capability(5347); // PhysicalStorageBufferAddresses
        let u = m.u32();
        let u64t = m.u64();
        let f = m.f32();
        let u3 = m.vec(u, 3);
        let f4 = m.vec(f, 4);
        let c32 = m.const_u32(32);
        let arr32 = m.declare(op::TYPE_ARRAY, &[u, c32]);
        m.decorate(arr32, &[ARRAY_STRIDE, 4]);
        let push_block = m.declare(op::TYPE_STRUCT, &[arr32]);
        m.decorate(push_block, &[BLOCK]);
        m.member_decorate(push_block, 0, &[OFFSET, 0]);
        let push_ptr = m.ty(Type::Pointer(PUSH_CONSTANT, push_block));
        let push_var = m.variable(push_ptr, PUSH_CONSTANT);
        let push_u_ptr = m.ty(Type::Pointer(PUSH_CONSTANT, u));

        let wg_ptr = m.ty(Type::Pointer(INPUT, u3));
        let wg_var = m.variable(wg_ptr, INPUT);
        m.decorate(wg_var, &[BUILT_IN, 26]); // WorkgroupId
        let lid_var = m.variable(wg_ptr, INPUT);
        m.decorate(lid_var, &[BUILT_IN, 27]); // LocalInvocationId

        let psb_u32 = m.ty(Type::Pointer(PHYSICAL, u));
        let psb_u64 = m.ty(Type::Pointer(PHYSICAL, u64t));
        let psb_f4 = m.ty(Type::Pointer(PHYSICAL, f4));

        let void = m.ty(Type::Void);
        let fn_ty = m.ty(Type::Function(void));
        let func = m.id();
        m.emit(op::FUNCTION, &[void, func, 0, fn_ty]);
        let entry = m.id();
        m.label(entry);

        let zero = m.const_u32(0);
        let wg_vec = m.value(op::LOAD, u3, &[wg_var]);
        let wg_x = m.value(op::COMPOSITE_EXTRACT, u, &[wg_vec, 0]);
        let lid_vec = m.value(op::LOAD, u3, &[lid_var]);
        let lane = m.value(op::COMPOSITE_EXTRACT, u, &[lid_vec, 0]);

        // Load push constants: scale = bitcast<f32>(push[0]), header_addr = join64(push[30], push[31])
        let p0_ptr = m.value(op::ACCESS_CHAIN, push_u_ptr, &[push_var, zero, zero]);
        let p0 = m.value(op::LOAD, u, &[p0_ptr]);
        let scale = m.value(op::BITCAST, f, &[p0]);

        let c_hdr0 = m.const_u32(HEADER);
        let p30_ptr = m.value(op::ACCESS_CHAIN, push_u_ptr, &[push_var, zero, c_hdr0]);
        let h_lo = m.value(op::LOAD, u, &[p30_ptr]);
        let c_hdr1 = m.const_u32(HEADER + 1);
        let p31_ptr = m.value(op::ACCESS_CHAIN, push_u_ptr, &[push_var, zero, c_hdr1]);
        let h_hi = m.value(op::LOAD, u, &[p31_ptr]);
        let h_lo64 = m.value(op::U_CONVERT, u64t, &[h_lo]);
        let h_hi64 = m.value(op::U_CONVERT, u64t, &[h_hi]);
        let shift32 = m.constant(u64t, 32);
        let h_hi_s = m.value(op::SHIFT_LEFT_LOGICAL, u64t, &[h_hi64, shift32]);
        let hdr = m.value(op::BITWISE_OR, u64t, &[h_lo64, h_hi_s]);

        // Read ReplayHeader fields: first_index(+12), vertices(+16), indices(+24), draws(+32)
        let k12 = m.constant(u64t, 12);
        let fi_addr = m.value(op::I_ADD, u64t, &[hdr, k12]);
        let fi_ptr = m.value(op::CONVERT_U_TO_PTR, psb_u32, &[fi_addr]);
        let first_index_base = m.value(op::LOAD, u, &[fi_ptr, ALIGNED, 4]);

        let k16 = m.constant(u64t, 16);
        let vbase_addr = m.value(op::I_ADD, u64t, &[hdr, k16]);
        let vbase_ptr = m.value(op::CONVERT_U_TO_PTR, psb_u64, &[vbase_addr]);
        let vbase = m.value(op::LOAD, u64t, &[vbase_ptr, ALIGNED, 8]);

        let k24 = m.constant(u64t, 24);
        let ibase_addr = m.value(op::I_ADD, u64t, &[hdr, k24]);
        let ibase_ptr = m.value(op::CONVERT_U_TO_PTR, psb_u64, &[ibase_addr]);
        let ibase = m.value(op::LOAD, u64t, &[ibase_ptr, ALIGNED, 8]);

        let k32 = m.constant(u64t, 32);
        let dbase_addr = m.value(op::I_ADD, u64t, &[hdr, k32]);
        let dbase_ptr = m.value(op::CONVERT_U_TO_PTR, psb_u64, &[dbase_addr]);
        let dbase = m.value(op::LOAD, u64t, &[dbase_ptr, ALIGNED, 8]);

        // Lanes 0..12 write 12 vertices + 12 indices for this workgroup.
        let bt = m.bool();
        let c12 = m.const_u32(12);
        let is_vtx = m.value(op::U_LESS_THAN, bt, &[lane, c12]);
        let (lbl_vtx, lbl_after_vtx) = (m.id(), m.id());
        m.emit(op::SELECTION_MERGE, &[lbl_after_vtx, 0]);
        m.emit(op::BRANCH_CONDITIONAL, &[is_vtx, lbl_vtx, lbl_after_vtx]);
        m.label(lbl_vtx);

        // Global vertex index inside scratch pool: wg_x * (vertices + 1) + lane
        let c_vstride_cnt = m.const_u32(replay.vertices + 1);
        let v_slot = m.value(op::I_MUL, u, &[wg_x, c_vstride_cnt]);
        let v_idx = m.value(op::I_ADD, u, &[v_slot, lane]);
        let v_idx64 = m.value(op::U_CONVERT, u64t, &[v_idx]);
        let k_vbytes = m.constant(u64t, u64::from(replay.vertex_bytes));
        let v_off = m.value(op::I_MUL, u64t, &[v_idx64, k_vbytes]);
        let v_addr = m.value(op::I_ADD, u64t, &[vbase, v_off]);

        let lane_f = m.value(op::CONVERT_U_TO_F, f, &[lane]);
        let wg_f = m.value(op::CONVERT_U_TO_F, f, &[wg_x]);
        let c01 = m.const_f32(0.1);
        let c025 = m.const_f32(0.25);
        let c05 = m.const_f32(0.5);
        let c1 = m.const_f32(1.0);
        let x = m.value(op::F_MUL, f, &[lane_f, c01]);
        let x = m.value(op::F_MUL, f, &[x, scale]);
        let y = m.value(op::F_ADD, f, &[wg_f, c025]);
        let z = m.const_f32(0.5);
        let pos = m.value(op::COMPOSITE_CONSTRUCT, f4, &[x, y, z, c1]);
        let a0 = m.value(op::COMPOSITE_CONSTRUCT, f4, &[lane_f, wg_f, scale, c05]);
        let a1 = m.value(op::COMPOSITE_CONSTRUCT, f4, &[c1, x, y, lane_f]);

        let p_pos = m.value(op::CONVERT_U_TO_PTR, psb_f4, &[v_addr]);
        m.emit(op::STORE, &[p_pos, pos, ALIGNED, 16]);
        let p_a0_addr = m.value(op::I_ADD, u64t, &[v_addr, k16]);
        let p_a0 = m.value(op::CONVERT_U_TO_PTR, psb_f4, &[p_a0_addr]);
        m.emit(op::STORE, &[p_a0, a0, ALIGNED, 16]);
        let p_a1_addr = m.value(op::I_ADD, u64t, &[v_addr, k32]);
        let p_a1 = m.value(op::CONVERT_U_TO_PTR, psb_f4, &[p_a1_addr]);
        m.emit(op::STORE, &[p_a1, a1, ALIGNED, 16]);

        // Index slot: wg_x * 12 + lane -> stores global vertex index `v_idx`.
        let i_slot = m.value(op::I_MUL, u, &[wg_x, c12]);
        let i_idx = m.value(op::I_ADD, u, &[i_slot, lane]);
        let i_idx64 = m.value(op::U_CONVERT, u64t, &[i_idx]);
        let k4 = m.constant(u64t, 4);
        let i_off = m.value(op::I_MUL, u64t, &[i_idx64, k4]);
        let i_addr = m.value(op::I_ADD, u64t, &[ibase, i_off]);
        let i_ptr = m.value(op::CONVERT_U_TO_PTR, psb_u32, &[i_addr]);
        m.emit(op::STORE, &[i_ptr, v_idx, ALIGNED, 4]);

        m.emit(op::BRANCH, &[lbl_after_vtx]);
        m.label(lbl_after_vtx);

        // Lane 0 writes DrawIndexedIndirectCommand for this workgroup.
        let is_zero = m.value(op::I_EQUAL, bt, &[lane, zero]);
        let (lbl_draw, lbl_end) = (m.id(), m.id());
        m.emit(op::SELECTION_MERGE, &[lbl_end, 0]);
        m.emit(op::BRANCH_CONDITIONAL, &[is_zero, lbl_draw, lbl_end]);
        m.label(lbl_draw);

        let wg64 = m.value(op::U_CONVERT, u64t, &[wg_x]);
        let k_dbytes = m.constant(u64t, u64::from(DRAW_BYTES));
        let d_off = m.value(op::I_MUL, u64t, &[wg64, k_dbytes]);
        let d_addr = m.value(op::I_ADD, u64t, &[dbase, d_off]);
        let first_idx_local = m.value(op::I_MUL, u, &[wg_x, c12]);
        let first_idx = m.value(op::I_ADD, u, &[first_index_base, first_idx_local]);

        let c1_u = m.const_u32(1);
        let fields = [
            (0u64, c12),        // indexCount
            (4u64, c1_u),       // instanceCount
            (8u64, first_idx),  // firstIndex
            (12u64, zero),      // vertexOffset
            (16u64, zero),      // firstInstance
        ];
        for (byte_off, val) in fields {
            let a = if byte_off == 0 {
                d_addr
            } else {
                let kb = m.constant(u64t, byte_off);
                m.value(op::I_ADD, u64t, &[d_addr, kb])
            };
            let p = m.value(op::CONVERT_U_TO_PTR, psb_u32, &[a]);
            m.emit(op::STORE, &[p, val, ALIGNED, 4]);
        }

        m.emit(op::BRANCH, &[lbl_end]);
        m.label(lbl_end);
        m.emit(op::RETURN, &[]);
        m.emit(op::FUNCTION_END, &[]);
        m.entry_point(5, func, "main", &[wg_var, lid_var, push_var]); // GLCompute
        m.execution_mode(func, &[17, 64, 1, 1]); // LocalSize(64, 1, 1)
        let compute_words = m.finish(5348, 1);

        Self {
            shader_hash: "self_test_synth_0001".to_owned(),
            replay,
            compute_words,
            vertex_rows: 3,
        }
    }
}

// ---- Evaluated mesh output + bit-exact/ULP comparison ----

#[derive(Clone, Debug, Default)]
pub(crate) struct EvaluatedMesh {
    pub(crate) triangles: u32,
    pub(crate) vertex_rows: u32,
    /// Flat row array of length `triangles * 3 * vertex_rows`.
    /// Row 0 of each vertex is clip-space `gl_Position`; rows `1..vertex_rows` are attributes.
    pub(crate) data: Vec<[f32; 4]>,
    pub(crate) gpu_ms: f64,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct MismatchDetail {
    pub(crate) triangle: u32,
    pub(crate) vertex: u32,
    pub(crate) row: u32,
    pub(crate) component: u32,
    pub(crate) replay_val: f32,
    pub(crate) vs_val: f32,
    pub(crate) ulp: u32,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct CompareReport {
    pub(crate) bit_exact: bool,
    pub(crate) triangles_match: bool,
    pub(crate) rows_match: bool,
    pub(crate) total_floats: usize,
    pub(crate) mismatch_floats: usize,
    pub(crate) pos_max_ulp: u32,
    pub(crate) attr_max_ulp: u32,
    pub(crate) nan_mismatches: usize,
    pub(crate) first_mismatch: Option<MismatchDetail>,
}

/// Signed-magnitude IEEE-754 ULP distance between two `f32` values.
/// Treats `+0.0` and `-0.0` as distance `0`; returns `u32::MAX` if either side is NaN.
pub(crate) fn ulp_diff(a: f32, b: f32) -> u32 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }
    if a.is_nan() || b.is_nan() {
        return u32::MAX;
    }
    if a == b {
        return 0;
    }
    let to_ordered = |x: f32| -> i64 {
        let bits = x.to_bits() as i32;
        if bits < 0 {
            i64::from((0x8000_0000u32 as i32).wrapping_sub(bits))
        } else {
            i64::from(bits)
        }
    };
    let diff = (to_ordered(a) - to_ordered(b)).unsigned_abs();
    diff.min(u64::from(u32::MAX)) as u32
}

pub(crate) fn compare_meshes(replay: &EvaluatedMesh, vs: &EvaluatedMesh) -> CompareReport {
    let triangles_match = replay.triangles == vs.triangles;
    let rows_match = replay.vertex_rows == vs.vertex_rows;
    let common_tris = replay.triangles.min(vs.triangles);
    let common_rows = replay.vertex_rows.min(vs.vertex_rows);
    let mut total_floats = 0usize;
    let mut mismatch_floats = 0usize;
    let mut pos_max_ulp = 0u32;
    let mut attr_max_ulp = 0u32;
    let mut nan_mismatches = 0usize;
    let mut first_mismatch = None;

    for t in 0..common_tris {
        for v in 0..3u32 {
            for r in 0..common_rows {
                let r_idx = ((t * 3 + v) * replay.vertex_rows + r) as usize;
                let v_idx = ((t * 3 + v) * vs.vertex_rows + r) as usize;
                let ra = replay.data[r_idx];
                let va = vs.data[v_idx];
                for c in 0..4u32 {
                    total_floats += 1;
                    let x = ra[c as usize];
                    let y = va[c as usize];
                    if x.to_bits() != y.to_bits() {
                        let ulp = ulp_diff(x, y);
                        if x.is_nan() != y.is_nan() {
                            nan_mismatches += 1;
                        }
                        if ulp != 0 || x.to_bits() != y.to_bits() {
                            mismatch_floats += 1;
                            if r == 0 {
                                pos_max_ulp = pos_max_ulp.max(ulp);
                            } else {
                                attr_max_ulp = attr_max_ulp.max(ulp);
                            }
                            if first_mismatch.is_none() {
                                first_mismatch = Some(MismatchDetail {
                                    triangle: t,
                                    vertex: v,
                                    row: r,
                                    component: c,
                                    replay_val: x,
                                    vs_val: y,
                                    ulp,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    let bit_exact = triangles_match && rows_match && mismatch_floats == 0 && nan_mismatches == 0;
    CompareReport {
        bit_exact,
        triangles_match,
        rows_match,
        total_floats,
        mismatch_floats,
        pos_max_ulp,
        attr_max_ulp,
        nan_mismatches,
        first_mismatch,
    }
}

// ---- Path (a): RX 580 compute replay runner ----

#[allow(dead_code)]
pub(crate) struct ReplayEvalBundle {
    pub(crate) evaluated: EvaluatedMesh,
    /// Raw GPU artifacts retained for VS self-testing against `Replay::vertex_shader`.
    pub(crate) header_buf: Buffer,
    pub(crate) vertices_buf: Buffer,
    pub(crate) flat_indices: Vec<u32>,
}

/// Runs a mesh `.owc` (or synthetic) compute replay shader on RX 580 using the
/// captured push constants and bindless buffer inputs, returning all emitted
/// triangles (`gl_Position` + all `vec4` attribute rows) and GPU ms.
pub(crate) fn run_replay_on_gpu(
    gpu: &Arc<Gpu>,
    shader: &LoadedMeshShader,
    capture: &MeshInputCapture,
) -> Result<ReplayEvalBundle> {
    let d = &gpu.device;
    let groups = capture.groups.max(1);
    let replay = shader.replay;
    let vertex_rows = shader.vertex_rows.max(1);

    // Minimal bindless set-0 with null guard + captured bindless buffer slots.
    let (set_layout, layout, views, samplers, _) =
        bindless::create_layout(gpu, bindless::CANONICAL_VIEWS)?;
    let pool_sizes = [
        vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 2 },
        vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: views },
        vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: views },
        vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: samplers },
        vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER, descriptor_count: views },
        vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_TEXEL_BUFFER, descriptor_count: views },
    ];
    let desc_pool = unsafe {
        d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                .max_sets(1)
                .pool_sizes(&pool_sizes),
            None,
        )?
    };
    let set = unsafe {
        d.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(desc_pool)
                .set_layouts(std::slice::from_ref(&set_layout)),
        )?[0]
    };

    let null_buf = Buffer::new(gpu, 65536, Placement::Mapped)?;
    unsafe {
        std::ptr::write_bytes(null_buf.coherent_address().unwrap().as_ptr().cast::<u8>(), 0, 65536);
    }
    let rec_bytes = u64::from(views) * 32 + bindless::read_guard_bytes();
    let records = Buffer::new(gpu, rec_bytes, Placement::Mapped)?;
    let usage_bytes = (u64::from(views.div_ceil(32)) * 4).next_multiple_of(8);
    let usage_buf = Buffer::new(gpu, usage_bytes, Placement::Mapped)?;
    unsafe {
        let words = records.coherent_address().unwrap().as_ptr().cast::<u32>();
        let lo = null_buf.address as u32;
        let hi = (null_buf.address >> 32) as u32;
        for g in 0..views as usize {
            let at = words.add(g * 8);
            at.write(lo);
            at.add(1).write(hi);
            for k in 2..8 {
                at.add(k).write(0);
            }
        }
        std::ptr::write_bytes(
            usage_buf.coherent_address().unwrap().as_ptr().cast::<u8>(),
            0,
            usage_bytes as usize,
        );
    }

    // Upload captured buffers and populate bindless records for CapturedBufferKind::BindlessSlot.
    let mut uploaded = Vec::with_capacity(capture.buffers.len());
    for b in &capture.buffers {
        let alloc_size = (b.data.len() as u64).max(16).next_multiple_of(16);
        let gpu_buf = Buffer::new(gpu, alloc_size, Placement::Mapped)?;
        unsafe {
            let dst = gpu_buf.coherent_address().unwrap().as_ptr().cast::<u8>();
            std::ptr::write_bytes(dst, 0, alloc_size as usize);
            std::ptr::copy_nonoverlapping(b.data.as_ptr(), dst, b.data.len());
        }
        if b.kind == CapturedBufferKind::BindlessSlot && b.slot < views {
            unsafe {
                let words = records.coherent_address().unwrap().as_ptr().cast::<u32>();
                let at = words.add(b.slot as usize * 8);
                at.write(gpu_buf.address as u32);
                at.add(1).write((gpu_buf.address >> 32) as u32);
                at.add(2).write(b.data.len().min(u32::MAX as usize) as u32);
                at.add(3).write(b.stride);
            }
        }
        uploaded.push(gpu_buf);
    }

    let rec_info = [vk::DescriptorBufferInfo::default().buffer(records.handle).range(vk::WHOLE_SIZE)];
    let use_info = [vk::DescriptorBufferInfo::default().buffer(usage_buf.handle).range(usage_bytes)];
    unsafe {
        d.update_descriptor_sets(
            &[
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&rec_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(6)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&use_info),
            ],
            &[],
        );
    }

    // Allocate ReplayHeader + draws + vertices + indices in mapped buffers for direct readback.
    let v_per_group = u64::from(replay.vertices + 1) * u64::from(replay.vertex_bytes);
    let i_per_group = u64::from(replay.primitives) * 12;
    let v_bytes = (u64::from(groups) * v_per_group).max(64).next_multiple_of(16);
    let i_bytes = (u64::from(groups) * i_per_group).max(64).next_multiple_of(16);
    let d_bytes = (u64::from(groups) * u64::from(DRAW_BYTES)).max(64).next_multiple_of(16);

    let header_buf = Buffer::new(gpu, u64::from(HEADER_BYTES), Placement::Mapped)?;
    let vertices_buf = Buffer::new(gpu, v_bytes, Placement::Mapped)?;
    let indices_buf = Buffer::new(gpu, i_bytes, Placement::Mapped)?;
    let draws_buf = Buffer::new(gpu, d_bytes, Placement::Mapped)?;
    unsafe {
        std::ptr::write_bytes(vertices_buf.coherent_address().unwrap().as_ptr().cast::<u8>(), 0, v_bytes as usize);
        std::ptr::write_bytes(indices_buf.coherent_address().unwrap().as_ptr().cast::<u8>(), 0, i_bytes as usize);
        std::ptr::write_bytes(draws_buf.coherent_address().unwrap().as_ptr().cast::<u8>(), 0, d_bytes as usize);
        let hp = header_buf.coherent_address().unwrap().as_ptr().cast::<u8>();
        std::ptr::write_bytes(hp, 0, HEADER_BYTES as usize);
        std::ptr::copy_nonoverlapping(groups.to_le_bytes().as_ptr(), hp, 4);
        std::ptr::copy_nonoverlapping(1u32.to_le_bytes().as_ptr(), hp.add(4), 4);
        std::ptr::copy_nonoverlapping(1u32.to_le_bytes().as_ptr(), hp.add(8), 4);
        // first_index = 0 (indices live at offset 0 of indices_buf)
        std::ptr::copy_nonoverlapping(vertices_buf.address.to_le_bytes().as_ptr(), hp.add(16), 8);
        std::ptr::copy_nonoverlapping(indices_buf.address.to_le_bytes().as_ptr(), hp.add(24), 8);
        std::ptr::copy_nonoverlapping(draws_buf.address.to_le_bytes().as_ptr(), hp.add(32), 8);
    }

    let pipeline = super::replay::create_pipeline(
        gpu,
        layout,
        vk::PipelineCache::null(),
        &shader.compute_words,
        c"main",
        vk::PipelineCreateFlags::empty(),
    )?;

    let cmd_pool = unsafe {
        d.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
            None,
        )?
    };
    let cmd = unsafe {
        d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .command_buffer_count(1),
        )?[0]
    };
    let qpool = unsafe {
        d.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2),
            None,
        )?
    };
    let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };

    let mut push = capture.push;
    push[GROUP_BASE as usize] = 0;
    push[HEADER as usize] = header_buf.address as u32;
    push[HEADER as usize + 1] = (header_buf.address >> 32) as u32;
    let mut push_bytes = [0u8; 128];
    for (dst, w) in push_bytes.chunks_exact_mut(4).zip(push) {
        dst.copy_from_slice(&w.to_le_bytes());
    }

    let gpu_ms = unsafe {
        d.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        d.cmd_reset_query_pool(cmd, qpool, 0, 2);
        d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::TOP_OF_PIPE, qpool, 0);
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
        d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
        d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::ALL, 0, &push_bytes);
        d.cmd_dispatch(cmd, groups, 1, 1);
        d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::COMPUTE_SHADER, qpool, 1);
        let mem = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mem));
        d.end_command_buffer(cmd)?;
        let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        d.queue_submit2(
            gpu.queue,
            &[vk::SubmitInfo2::default().command_buffer_infos(&cmds)],
            fence,
        )?;
        d.wait_for_fences(&[fence], true, u64::MAX)?;
        let mut ts = [0u64; 2];
        let _ = d.get_query_pool_results(
            qpool,
            0,
            &mut ts,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        );
        ts[1].saturating_sub(ts[0]) as f64 * f64::from(gpu.timestamp_period) * 1e-6
    };

    // Read back draws, indices, and vertices into EvaluatedMesh.
    let draw_raw = unsafe {
        std::slice::from_raw_parts(
            draws_buf.coherent_address().unwrap().as_ptr().cast::<u8>(),
            d_bytes as usize,
        )
    };
    let idx_raw = unsafe {
        std::slice::from_raw_parts(
            indices_buf.coherent_address().unwrap().as_ptr().cast::<u32>(),
            (i_bytes / 4) as usize,
        )
    };
    let vtx_raw = unsafe {
        std::slice::from_raw_parts(
            vertices_buf.coherent_address().unwrap().as_ptr().cast::<u8>(),
            v_bytes as usize,
        )
    };

    let total_vtx_slots = (v_bytes / u64::from(replay.vertex_bytes)) as usize;
    let mut flat_indices = Vec::new();
    let mut data = Vec::new();
    let mut triangles = 0u32;

    for chunk in draw_raw.chunks_exact(DRAW_BYTES as usize).take(groups as usize) {
        let index_count = u32::from_le_bytes(chunk[0..4].try_into()?);
        let instance_count = u32::from_le_bytes(chunk[4..8].try_into()?);
        let first_index = u32::from_le_bytes(chunk[8..12].try_into()?);
        if index_count < 3 || instance_count == 0 {
            continue;
        }
        let tri_count = index_count / 3;
        for t in 0..tri_count {
            let base = first_index as usize + (t * 3) as usize;
            if base + 3 > idx_raw.len() {
                break;
            }
            let tri = [idx_raw[base], idx_raw[base + 1], idx_raw[base + 2]];
            flat_indices.extend_from_slice(&tri);
            for &vi in &tri {
                let slot = vi as usize;
                for r in 0..vertex_rows {
                    let mut row = [0.0f32; 4];
                    if slot < total_vtx_slots {
                        let byte_off = slot * replay.vertex_bytes as usize + (r as usize) * 16;
                        if byte_off + 16 <= vtx_raw.len() {
                            for c in 0..4 {
                                row[c] = f32::from_le_bytes(
                                    vtx_raw[byte_off + c * 4..byte_off + c * 4 + 4].try_into()?,
                                );
                            }
                        }
                    }
                    data.push(row);
                }
            }
            triangles += 1;
        }
    }

    unsafe {
        d.destroy_fence(fence, None);
        d.destroy_query_pool(qpool, None);
        d.destroy_command_pool(cmd_pool, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_descriptor_pool(desc_pool, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_set_layout(set_layout, None);
    }
    drop((uploaded, records, usage_buf, null_buf, indices_buf, draws_buf));

    Ok(ReplayEvalBundle {
        evaluated: EvaluatedMesh {
            triangles,
            vertex_rows,
            data,
            gpu_ms,
        },
        header_buf,
        vertices_buf,
        flat_indices,
    })
}

// ---- Path (b): Pluggable VS path + RX 580 GS-based vertex-output capture ----

/// Pluggable VS path entry point for `OW-MESH-VS`.
pub(crate) trait VsPathEvaluator {
    fn name(&self) -> &'static str;

    /// Return `Ok(Some(EvaluatedMesh))` if this shader ran on the VS path,
    /// or `Ok(None)` if it fell back to replay / stub is active.
    fn evaluate(
        &self,
        gpu: &Arc<Gpu>,
        shader: &LoadedMeshShader,
        capture: &MeshInputCapture,
        replay_bundle: &ReplayEvalBundle,
    ) -> Result<Option<EvaluatedMesh>>;
}

/// Default stub shipped by `OW-MESH-PREP`. The path replaces/implements a concrete
/// [`VsPathEvaluator`] calling [`evaluate_vs_via_gs_capture`] with the translated VS SPIR-V.
pub(crate) struct StubVsEvaluator;

impl VsPathEvaluator for StubVsEvaluator {
    fn name(&self) -> &'static str {
        "stub-vs-pending"
    }

    fn evaluate(
        &self,
        _gpu: &Arc<Gpu>,
        _shader: &LoadedMeshShader,
        _capture: &MeshInputCapture,
        _replay_bundle: &ReplayEvalBundle,
    ) -> Result<Option<EvaluatedMesh>> {
        // Plug in translated VS SPIR-V + cached index buffer via `evaluate_vs_via_gs_capture`.
        Ok(None)
    }
}

/// Generates a SPIR-V 1.3 geometry shader (`Triangles -> OutputPoints(1)`, never emits,
/// used with `rasterizerDiscardEnable = true`) that captures exact IEEE-754 `gl_Position`
/// and `location 0..attr_rows` for every triangle vertex into SSBO set 1 binding 0.
fn vertex_capture_gs_spirv(vertex_rows: u32) -> Vec<u32> {
    const INPUT: u32 = 1;
    const STORAGE_BUFFER: u32 = 12;
    const BUILT_IN: u32 = 11;
    const LOCATION: u32 = 30;
    const BLOCK: u32 = 2;
    const OFFSET: u32 = 35;
    const ARRAY_STRIDE: u32 = 6;
    const DESCRIPTOR_SET: u32 = 34;
    const BINDING: u32 = 33;

    let attr_rows = vertex_rows.saturating_sub(1);
    let mut m = Module::new();
    m.capability(1); // Shader
    m.capability(2); // Geometry
    let u = m.u32();
    let f = m.f32();
    let f4 = m.vec(f, 4);
    let c3 = m.const_u32(3);

    // Input gl_in[3] { BuiltIn Position }
    let per_vtx = m.declare(op::TYPE_STRUCT, &[f4]);
    m.decorate(per_vtx, &[BLOCK]);
    m.member_decorate(per_vtx, 0, &[BUILT_IN, 0]); // Position
    let gl_in_arr = m.declare(op::TYPE_ARRAY, &[per_vtx, c3]);
    let gl_in_ptr = m.ty(Type::Pointer(INPUT, gl_in_arr));
    let gl_in = m.variable(gl_in_ptr, INPUT);
    let in_f4_ptr = m.ty(Type::Pointer(INPUT, f4));

    let mut interface = vec![gl_in];
    let attr_arr = m.declare(op::TYPE_ARRAY, &[f4, c3]);
    let attr_arr_ptr = m.ty(Type::Pointer(INPUT, attr_arr));
    let mut attr_vars = Vec::with_capacity(attr_rows as usize);
    for r in 0..attr_rows {
        let v = m.variable(attr_arr_ptr, INPUT);
        m.decorate(v, &[LOCATION, r]);
        interface.push(v);
        attr_vars.push(v);
    }

    // Output SSBO at set 1, binding 0:
    //   struct Out { uint tri_count; vec4 rows[]; }; (rows at offset 16)
    let rta_f4 = m.declare(op::TYPE_RUNTIME_ARRAY, &[f4]);
    m.decorate(rta_f4, &[ARRAY_STRIDE, 16]);
    let out_struct = m.declare(op::TYPE_STRUCT, &[u, rta_f4]);
    m.decorate(out_struct, &[BLOCK]);
    m.member_decorate(out_struct, 0, &[OFFSET, 0]);
    m.member_decorate(out_struct, 1, &[OFFSET, 16]);
    let ssbo_ptr = m.ty(Type::Pointer(STORAGE_BUFFER, out_struct));
    let ssbo = m.variable(ssbo_ptr, STORAGE_BUFFER);
    m.decorate(ssbo, &[DESCRIPTOR_SET, 1]);
    m.decorate(ssbo, &[BINDING, 0]);
    let ssbo_u_ptr = m.ty(Type::Pointer(STORAGE_BUFFER, u));
    let ssbo_f4_ptr = m.ty(Type::Pointer(STORAGE_BUFFER, f4));

    let void = m.ty(Type::Void);
    let fn_ty = m.ty(Type::Function(void));
    let func = m.id();
    m.emit(op::FUNCTION, &[void, func, 0, fn_ty]);
    let entry = m.id();
    m.label(entry);

    let c0 = m.const_u32(0);
    let c1 = m.const_u32(1);
    let cnt_ptr = m.value(op::ACCESS_CHAIN, ssbo_u_ptr, &[ssbo, c0]);
    // Device scope (1), Relaxed semantics (0)
    let tri = m.value(op::ATOMIC_I_ADD, u, &[cnt_ptr, c1, c0, c1]);
    let c_tri_rows = m.const_u32(3 * vertex_rows);
    let tri_base = m.value(op::I_MUL, u, &[tri, c_tri_rows]);

    for v in 0..3u32 {
        let v_const = m.const_u32(v);
        let c_v_off = m.const_u32(v * vertex_rows);
        let v_base = m.value(op::I_ADD, u, &[tri_base, c_v_off]);
        // Row 0: gl_in[v].gl_Position
        let p_in = m.value(op::ACCESS_CHAIN, in_f4_ptr, &[gl_in, v_const, c0]);
        let pos = m.value(op::LOAD, f4, &[p_in]);
        let p_out = m.value(op::ACCESS_CHAIN, ssbo_f4_ptr, &[ssbo, c1, v_base]);
        m.emit(op::STORE, &[p_out, pos]);
        // Rows 1..vertex_rows: location r
        for (r, &avar) in attr_vars.iter().enumerate() {
            let a_in = m.value(op::ACCESS_CHAIN, in_f4_ptr, &[avar, v_const]);
            let val = m.value(op::LOAD, f4, &[a_in]);
            let c_r1 = m.const_u32((r as u32) + 1);
            let dst_idx = m.value(op::I_ADD, u, &[v_base, c_r1]);
            let a_out = m.value(op::ACCESS_CHAIN, ssbo_f4_ptr, &[ssbo, c1, dst_idx]);
            m.emit(op::STORE, &[a_out, val]);
        }
    }

    m.emit(op::RETURN, &[]);
    m.emit(op::FUNCTION_END, &[]);
    m.entry_point(3, func, "main", &interface); // Geometry
    m.execution_mode(func, &[1]); // Triangles
    m.execution_mode(func, &[0, 1]); // Invocations(1)
    m.execution_mode(func, &[26]); // OutputPoints
    m.execution_mode(func, &[22, 1]); // OutputVertices(1)
    m.finish(1, 1)
}

/// Evaluates any vertex shader SPIR-V + `u32` index list on RX 580 using a
/// rasterizer-discarding geometry shader to capture bit-exact `gl_Position` and
/// all `vertex_rows - 1` `vec4` attributes per emitted triangle vertex.
pub(crate) fn evaluate_vs_via_gs_capture(
    gpu: &Arc<Gpu>,
    vs_words: &[u32],
    indices: &[u32],
    push_bytes: &[u8; 128],
    vertex_rows: u32,
) -> Result<EvaluatedMesh> {
    let d = &gpu.device;
    let vertex_rows = vertex_rows.max(1);
    let max_tris = (indices.len() / 3) as u32;
    if max_tris == 0 {
        return Ok(EvaluatedMesh {
            triangles: 0,
            vertex_rows,
            data: Vec::new(),
            gpu_ms: 0.0,
        });
    }

    let (set0_layout, _, _, _, _) = bindless::create_layout(gpu, bindless::CANONICAL_VIEWS)?;
    let gs_binding = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::GEOMETRY)];
    let set1_layout = unsafe {
        d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&gs_binding),
            None,
        )?
    };
    let set_layouts = [set0_layout, set1_layout];
    let push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::ALL)
        .offset(0)
        .size(128)];
    let layout = unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(&push_range),
            None,
        )?
    };

    let out_bytes = 16u64 + u64::from(max_tris) * 3 * u64::from(vertex_rows) * 16;
    let out_buf = Buffer::new(gpu, out_bytes, Placement::Mapped)?;
    unsafe {
        std::ptr::write_bytes(
            out_buf.coherent_address().unwrap().as_ptr().cast::<u8>(),
            0,
            out_bytes as usize,
        );
    }
    let idx_bytes = (indices.len() * 4) as u64;
    let idx_buf = Buffer::with_usage(
        gpu,
        idx_bytes,
        Placement::Mapped,
        vk::BufferUsageFlags::INDEX_BUFFER,
    )?;
    unsafe {
        std::ptr::copy_nonoverlapping(
            indices.as_ptr(),
            idx_buf.coherent_address().unwrap().as_ptr().cast::<u32>(),
            indices.len(),
        );
    }

    let desc_pool = unsafe {
        d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&[vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                }]),
            None,
        )?
    };
    let set1 = unsafe {
        d.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(desc_pool)
                .set_layouts(std::slice::from_ref(&set1_layout)),
        )?[0]
    };
    let out_info = [vk::DescriptorBufferInfo::default()
        .buffer(out_buf.handle)
        .range(vk::WHOLE_SIZE)];
    unsafe {
        d.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(set1)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&out_info)],
            &[],
        );
    }

    let gs_words = vertex_capture_gs_spirv(vertex_rows);
    let vs_mod = unsafe {
        d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(vs_words), None)?
    };
    let gs_mod = unsafe {
        d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&gs_words), None)?
    };
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs_mod)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::GEOMETRY)
            .module(gs_mod)
            .name(c"main"),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp_arr = [vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let sc_arr = [vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: 1920,
            height: 1080,
        },
    }];
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewports(&vp_arr)
        .scissors(&sc_arr);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .rasterizer_discard_enable(true)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let mut rendering = vk::PipelineRenderingCreateInfo::default();
    let pipe_ci = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&raster)
        .multisample_state(&ms)
        .layout(layout)
        .push_next(&mut rendering);
    let pipeline = unsafe {
        let res = d.create_graphics_pipelines(vk::PipelineCache::null(), &[pipe_ci], None);
        d.destroy_shader_module(vs_mod, None);
        d.destroy_shader_module(gs_mod, None);
        res.map_err(|(_, e)| anyhow::Error::from(e))?[0]
    };

    let cmd_pool = unsafe {
        d.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
            None,
        )?
    };
    let cmd = unsafe {
        d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .command_buffer_count(1),
        )?[0]
    };
    let qpool = unsafe {
        d.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2),
            None,
        )?
    };
    let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };

    let gpu_ms = unsafe {
        d.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        d.cmd_reset_query_pool(cmd, qpool, 0, 2);
        d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::TOP_OF_PIPE, qpool, 0);
        let ri = vk::RenderingInfo::default()
            .render_area(sc_arr[0])
            .layer_count(1);
        d.cmd_begin_rendering(cmd, &ri);
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
        d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 1, &[set1], &[]);
        d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::ALL, 0, push_bytes);
        d.cmd_bind_index_buffer(cmd, idx_buf.handle, 0, vk::IndexType::UINT32);
        d.cmd_draw_indexed(cmd, max_tris * 3, 1, 0, 0, 0);
        d.cmd_end_rendering(cmd);
        d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, qpool, 1);
        let mem = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::GEOMETRY_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mem));
        d.end_command_buffer(cmd)?;
        let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        d.queue_submit2(
            gpu.queue,
            &[vk::SubmitInfo2::default().command_buffer_infos(&cmds)],
            fence,
        )?;
        d.wait_for_fences(&[fence], true, u64::MAX)?;
        let mut ts = [0u64; 2];
        let _ = d.get_query_pool_results(
            qpool,
            0,
            &mut ts,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        );
        ts[1].saturating_sub(ts[0]) as f64 * f64::from(gpu.timestamp_period) * 1e-6
    };

    let raw = unsafe {
        std::slice::from_raw_parts(
            out_buf.coherent_address().unwrap().as_ptr().cast::<u8>(),
            out_bytes as usize,
        )
    };
    let triangles = u32::from_le_bytes(raw[0..4].try_into()?).min(max_tris);
    let total_rows = (triangles * 3 * vertex_rows) as usize;
    let mut data = Vec::with_capacity(total_rows);
    for i in 0..total_rows {
        let off = 16 + i * 16;
        let mut row = [0.0f32; 4];
        for c in 0..4 {
            row[c] = f32::from_le_bytes(raw[off + c * 4..off + c * 4 + 4].try_into()?);
        }
        data.push(row);
    }

    unsafe {
        d.destroy_fence(fence, None);
        d.destroy_query_pool(qpool, None);
        d.destroy_command_pool(cmd_pool, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_descriptor_pool(desc_pool, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_set_layout(set1_layout, None);
        d.destroy_descriptor_set_layout(set0_layout, None);
    }

    Ok(EvaluatedMesh {
        triangles,
        vertex_rows,
        data,
        gpu_ms,
    })
}

// ---- Batch runner & CLI (`oldwolf mesh-compare`) ----

#[derive(Clone, Debug)]
pub(crate) struct BatchRow {
    pub(crate) shader_hash: String,
    pub(crate) groups: u32,
    pub(crate) replay_tris: u32,
    pub(crate) vs_tris: Option<u32>,
    pub(crate) status: String,
    pub(crate) pos_max_ulp: u32,
    pub(crate) attr_max_ulp: u32,
    pub(crate) replay_ms: f64,
    pub(crate) vs_ms: f64,
}

fn find_owc_for_hash(owc_dir: &Path, hash: &str) -> Option<PathBuf> {
    let direct = owc_dir.join(format!("{hash}.owc"));
    if direct.is_file() {
        return Some(direct);
    }
    let prefix = hash.to_ascii_lowercase();
    fs::read_dir(owc_dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| {
            p.extension().and_then(|s| s.to_str()) == Some("owc")
                && p.file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|stem| stem.to_ascii_lowercase().starts_with(&prefix))
        })
}

pub(crate) fn compare_one(
    gpu: &Arc<Gpu>,
    shader: &LoadedMeshShader,
    capture: &MeshInputCapture,
    evaluator: &dyn VsPathEvaluator,
) -> Result<BatchRow> {
    let replay_bundle = run_replay_on_gpu(gpu, shader, capture)?;
    let replay_tris = replay_bundle.evaluated.triangles;
    let replay_ms = replay_bundle.evaluated.gpu_ms;
    match evaluator.evaluate(gpu, shader, capture, &replay_bundle)? {
        Some(vs_eval) => {
            let cmp = compare_meshes(&replay_bundle.evaluated, &vs_eval);
            let status = if cmp.bit_exact {
                "EXACT".to_owned()
            } else if !cmp.triangles_match || !cmp.rows_match {
                "SHAPE_DIFF".to_owned()
            } else {
                format!("ULP_DIFF({})", cmp.mismatch_floats)
            };
            Ok(BatchRow {
                shader_hash: shader.shader_hash.clone(),
                groups: capture.groups,
                replay_tris,
                vs_tris: Some(vs_eval.triangles),
                status,
                pos_max_ulp: cmp.pos_max_ulp,
                attr_max_ulp: cmp.attr_max_ulp,
                replay_ms,
                vs_ms: vs_eval.gpu_ms,
            })
        }
        None => Ok(BatchRow {
            shader_hash: shader.shader_hash.clone(),
            groups: capture.groups,
            replay_tris,
            vs_tris: None,
            status: format!("STUB({})", evaluator.name()),
            pos_max_ulp: 0,
            attr_max_ulp: 0,
            replay_ms,
            vs_ms: 0.0,
        }),
    }
}

pub(crate) fn print_summary_table(rows: &[BatchRow]) {
    println!(
        "{:<20} {:>6} {:>11} {:>8} {:<18} {:>7} {:>8} {:>9} {:>9}",
        "shader", "groups", "replay_tris", "vs_tris", "status", "pos_ulp", "attr_ulp", "replay_ms", "vs_ms"
    );
    println!("{}", "-".repeat(104));
    for r in rows {
        let short = if r.shader_hash.len() > 20 {
            &r.shader_hash[..20]
        } else {
            &r.shader_hash
        };
        let vs_t = r.vs_tris.map_or_else(|| "-".to_owned(), |n| n.to_string());
        println!(
            "{:<20} {:>6} {:>11} {:>8} {:<18} {:>7} {:>8} {:>9.3} {:>9.3}",
            short,
            r.groups,
            r.replay_tris,
            vs_t,
            r.status,
            r.pos_max_ulp,
            r.attr_max_ulp,
            r.replay_ms,
            r.vs_ms,
        );
    }
}

pub(crate) fn run_batch(
    gpu: &Arc<Gpu>,
    owc_dir: &Path,
    capture_path: &Path,
    evaluator: &dyn VsPathEvaluator,
) -> Result<Vec<BatchRow>> {
    let mut files = Vec::new();
    if capture_path.is_file() {
        files.push(capture_path.to_path_buf());
    } else if capture_path.is_dir() {
        for entry in fs::read_dir(capture_path)? {
            let p = entry?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("owmc") {
                files.push(p);
            }
        }
        files.sort();
    } else {
        bail!("capture path not found: {}", capture_path.display());
    }
    let mut rows = Vec::with_capacity(files.len());
    for file in files {
        let cap = MeshInputCapture::load(&file)?;
        let Some(owc) = find_owc_for_hash(owc_dir, &cap.shader_hash) else {
            rows.push(BatchRow {
                shader_hash: cap.shader_hash,
                groups: cap.groups,
                replay_tris: 0,
                vs_tris: None,
                status: "MISSING_OWC".to_owned(),
                pos_max_ulp: 0,
                attr_max_ulp: 0,
                replay_ms: 0.0,
                vs_ms: 0.0,
            });
            continue;
        };
        let shader = LoadedMeshShader::from_owc(&owc)?;
        rows.push(compare_one(gpu, &shader, &cap, evaluator)?);
    }
    print_summary_table(&rows);
    Ok(rows)
}

/// Evaluates `Replay::vertex_shader` via the GS capture path — used by `--self-test`
/// to validate the GPU VS capture + comparator end-to-end on RX 580.
struct ReplayVsSelfTestEvaluator;

impl VsPathEvaluator for ReplayVsSelfTestEvaluator {
    fn name(&self) -> &'static str {
        "replay-vs-selftest"
    }

    fn evaluate(
        &self,
        gpu: &Arc<Gpu>,
        shader: &LoadedMeshShader,
        _capture: &MeshInputCapture,
        replay_bundle: &ReplayEvalBundle,
    ) -> Result<Option<EvaluatedMesh>> {
        let rows_spec: Vec<(u32, bool, u32)> = (0..shader.vertex_rows.saturating_sub(1))
            .map(|r| (r, false, r))
            .collect();
        let vs_words = shader.replay.vertex_shader(&rows_spec);
        let mut push_bytes = [0u8; 128];
        push_bytes[0..8].copy_from_slice(&replay_bundle.header_buf.address.to_le_bytes());
        let eval = evaluate_vs_via_gs_capture(
            gpu,
            &vs_words,
            &replay_bundle.flat_indices,
            &push_bytes,
            shader.vertex_rows,
        )?;
        Ok(Some(eval))
    }
}

pub(crate) fn run_cli(args: &[String]) -> Result<()> {
    let gpu = Gpu::open()?;
    if args.first().map(String::as_str) == Some("--self-test") {
        let shader = LoadedMeshShader::synthetic_self_test();
        let cap = MeshInputCapture::fake_for_shader(&shader.shader_hash, shader.replay, 2);
        let row = compare_one(&gpu, &shader, &cap, &ReplayVsSelfTestEvaluator)?;
        print_summary_table(&[row.clone()]);
        ensure!(
            row.status == "EXACT" && row.replay_tris == 8 && row.vs_tris == Some(8),
            "self-test failed: {row:?}"
        );
        return Ok(());
    }
    ensure!(
        args.len() == 2,
        "usage: oldwolf mesh-compare --self-test | oldwolf mesh-compare <owc_dir> <capture.owmc|capture_dir>"
    );
    let _ = run_batch(&gpu, Path::new(&args[0]), Path::new(&args[1]), &StubVsEvaluator)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_mesh_harness_replay_vs_vs_self_test() -> Result<()> {
        let gpu = Gpu::open()?;
        let shader = LoadedMeshShader::synthetic_self_test();
        let capture = MeshInputCapture::fake_for_shader(&shader.shader_hash, shader.replay, 3);

        // 1. OWMC1 encode/decode + disk save/load roundtrip.
        let tmp = tempfile::tempdir()?;
        let cap_path = tmp.path().join("self_test.owmc");
        capture.save(&cap_path)?;
        let reloaded = MeshInputCapture::load(&cap_path)?;
        assert_eq!(reloaded.shader_hash, capture.shader_hash);
        assert_eq!(reloaded.groups, 3);
        assert_eq!(reloaded.push, capture.push);
        assert_eq!(reloaded.buffers.len(), 1);
        assert_eq!(reloaded.buffers[0].data, capture.buffers[0].data);

        // 2. Run (a) replay compute path and (b) VS path (GS capture on RX 580).
        let replay_bundle = run_replay_on_gpu(&gpu, &shader, &reloaded)?;
        assert_eq!(replay_bundle.evaluated.triangles, 12);
        assert_eq!(replay_bundle.evaluated.vertex_rows, 3);
        assert_eq!(replay_bundle.evaluated.data.len(), 12 * 3 * 3);

        let vs_eval = ReplayVsSelfTestEvaluator
            .evaluate(&gpu, &shader, &reloaded, &replay_bundle)?
            .expect("self-test VS evaluator returns output");
        let cmp = compare_meshes(&replay_bundle.evaluated, &vs_eval);
        assert!(cmp.bit_exact, "replay vs VS must be bit-exact: {cmp:?}");
        assert_eq!(cmp.pos_max_ulp, 0);
        assert_eq!(cmp.attr_max_ulp, 0);
        assert_eq!(cmp.mismatch_floats, 0);

        // 3. Verify ULP reporting on perturbed positions & attributes.
        let mut perturbed = vs_eval.clone();
        perturbed.data[0][0] = f32::from_bits(perturbed.data[0][0].to_bits() + 3); // pos row 0 (+3 ULP)
        perturbed.data[1][2] = f32::from_bits(perturbed.data[1][2].to_bits() + 7); // attr row 1 (+7 ULP)
        let pcmp = compare_meshes(&replay_bundle.evaluated, &perturbed);
        assert!(!pcmp.bit_exact);
        assert_eq!(pcmp.mismatch_floats, 2);
        assert_eq!(pcmp.pos_max_ulp, 3);
        assert_eq!(pcmp.attr_max_ulp, 7);

        // 4. Verify StubVsEvaluator returns Ok(None) -> STUB status.
        let row_exact = compare_one(&gpu, &shader, &reloaded, &ReplayVsSelfTestEvaluator)?;
        let row_stub = compare_one(&gpu, &shader, &reloaded, &StubVsEvaluator)?;
        assert_eq!(row_exact.status, "EXACT");
        assert!(row_stub.status.starts_with("STUB("));
        print_summary_table(&[row_exact.clone(), row_stub]);
        println!(
            "MESH_HARNESS SELFTEST | tris={} floats={} bit_exact={} replay_ms={:.3} vs_ms={:.3}",
            row_exact.replay_tris,
            cmp.total_floats,
            cmp.bit_exact,
            row_exact.replay_ms,
            row_exact.vs_ms,
        );
        Ok(())
    }

    #[test]
    fn gpu_mesh_harness_real_owc_fake_inputs() -> Result<()> {
        let owc_dir = PathBuf::from(
            r"C:\gold-wolf\oldwolf-special-gpt-target\shader-warm-ow3d-strict-copy\native",
        );
        if !owc_dir.is_dir() {
            return Ok(());
        }
        // Pick the first real mesh replay .owc found in the warm cache directory.
        let mut found = None;
        for entry in fs::read_dir(&owc_dir)? {
            let p = entry?.path();
            if p.extension().and_then(|s| s.to_str()) != Some("owc") {
                continue;
            }
            if let Ok(shader) = LoadedMeshShader::from_owc(&p) {
                found = Some(shader);
                break;
            }
        }
        let Some(shader) = found else {
            return Ok(());
        };
        let gpu = Gpu::open()?;
        let fake = MeshInputCapture::fake_for_shader(&shader.shader_hash, shader.replay, 1);
        let row = compare_one(&gpu, &shader, &fake, &StubVsEvaluator)?;
        assert!(row.status.starts_with("STUB("));
        println!(
            "MESH_HARNESS REAL_OWC | hash={} replay={}x{}x{} replay_tris={} replay_ms={:.3} status={}",
            shader.shader_hash,
            shader.replay.vertices,
            shader.replay.primitives,
            shader.replay.vertex_bytes,
            row.replay_tris,
            row.replay_ms,
            row.status,
        );
        Ok(())
    }
}

#[cfg(test)]
#[path = "tiny.rs"]
mod tiny;
