//! Pure-CPU wave64 SPIR-V interpreter for proving bit-exact functional
//! equivalence between live (V2 / V4 `.owc`) and `OLDWOLF_SPIRV_FAST` shaders.
//!
//! Zero GPU / Vulkan calls. Executes a 64-lane SIMT wave with structured
//! reconvergence (`OpSelectionMerge`, `OpLoopMerge`), shared `oldwolf` set-0
//! (`records`, `usage`, images/samplers, `PhysicalStorageBuffer`) and set-1
//! (`buffer_views`) memory models, and compares every observable output
//! (guest memory mutations, `BINDING_USAGE` bitset, storage image writes,
//! pixel MRT exports, FragDepth, and killed-lane mask) bit-for-bit.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use super::lower::{
    BINDING_RECORDS, BINDING_SAMPLERS, BINDING_USAGE, Compiled, PushWord,
};
use super::words::{glsl, op};
use victory_shader::native::RootType;

pub const LANES: usize = 64;
const NOWHERE: u32 = 0xFFFF_0000;
const SLOT_COUNT: u32 = 256;
const USAGE_WORDS: u32 = 16; // covers 512 slots

#[derive(Debug, Clone, PartialEq)]
enum SpvType {
    Void,
    Bool,
    Int { width: u32, signed: bool },
    Float(u32),
    Vector { elem: u32, count: u32 },
    Array { elem: u32, len: u32 },
    RuntimeArray { elem: u32, stride: u32 },
    Struct { fields: Vec<u32>, offsets: Vec<u32> },
    Pointer { sc: u32, pointee: u32 },
    Image { dim: u32, arrayed: u32, ms: u32, sampled: u32 },
    Sampler,
    SampledImage(u32),
    Other,
}

#[derive(Debug, Clone)]
struct SpvInst {
    op: u16,
    words: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
enum MergeKind {
    None,
    Selection(u32),
    Loop { merge: u32, cont: u32 },
}

#[derive(Debug, Clone)]
struct Block {
    phis: Vec<SpvInst>,
    body: Vec<SpvInst>,
    merge: MergeKind,
    term: SpvInst,
}

#[derive(Debug, Clone)]
struct GlobalVar {
    id: u32,
    sc: u32,
    pointee: u32,
    init: Option<u32>,
    set: Option<u32>,
    binding: Option<u32>,
    builtin: Option<u32>,
    location: Option<u32>,
    component: Option<u32>,
}

struct SpvModule {
    exec_model: u32,
    local_size: [u32; 3],
    types: HashMap<u32, SpvType>,
    consts: HashMap<u32, Val>,
    undefs: HashMap<u32, u32>,
    globals: HashMap<u32, GlobalVar>,
    array_strides: HashMap<u32, u32>,
    entry_block: u32,
    block_order: Vec<u32>,
    blocks: HashMap<u32, Block>,
    func_vars: Vec<(u32, u32)>, // (id, pointee_ty)
}

#[derive(Debug, Clone, PartialEq)]
enum Ptr {
    FuncVar { var: u32, elem_idx: Option<u32> },
    Input { var: u32, comp: Option<u32> },
    Output { var: u32, comp: Option<u32> },
    Push(u32), // dword index
    Records(u32), // dword index
    Usage(u32), // dword index
    Psb { addr: u64, elem_ty: u32 },
    Set1 { slot: u32, byte_off: u32, elem_ty: u32 },
    Image { binding: u32, slot: u32 },
    Sampler(u32),
    Workgroup { var: u32, idx: u32 },
    Private { var: u32, idx: u32 },
    Null,
}

#[derive(Debug, Clone, PartialEq)]
enum Val {
    Bool(bool),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    F32(f32),
    Vec(Vec<Val>),
    Struct(Vec<Val>),
    Ptr(Ptr),
    ImageRef { binding: u32, slot: u32 },
    SamplerRef(u32),
    SampledImage { img_binding: u32, img_slot: u32, sampler_slot: u32 },
}

impl Val {
    fn as_bool(&self) -> bool {
        match *self {
            Val::Bool(b) => b,
            Val::U32(x) => x != 0,
            _ => false,
        }
    }
    fn as_u32(&self) -> u32 {
        match *self {
            Val::U32(x) => x,
            Val::F32(f) => f.to_bits(),
            Val::U16(x) => u32::from(x),
            Val::U8(x) => u32::from(x),
            Val::U64(x) => x as u32,
            Val::Bool(b) => u32::from(b),
            _ => 0,
        }
    }
    fn as_u64(&self) -> u64 {
        match *self {
            Val::U64(x) => x,
            Val::U32(x) => u64::from(x),
            Val::U16(x) => u64::from(x),
            Val::U8(x) => u64::from(x),
            Val::F32(f) => u64::from(f.to_bits()),
            _ => 0,
        }
    }
    fn as_f32(&self) -> f32 {
        match *self {
            Val::F32(f) => f,
            Val::U32(x) => f32::from_bits(x),
            _ => 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BufDesc {
    pub base: u64,
    pub size: u32,
    pub stride: u32,
}

/// Opt-in for a single workgroup, one publication point and disjoint
/// producers. Keep pending stores invisible until all lanes rendezvous.
#[derive(Debug, Clone, Default)]
pub(super) struct GroupAudit {
    pub capture: Vec<u32>,
    pub values: BTreeMap<u32, [u32; LANES]>,
    pub lds_words: Option<u32>,
    pub barriers: usize,
    pub reads: usize,
    pub writes: Vec<(usize, u32, [u32; 4], [u32; 4])>,
    pub fetches: Vec<(u32, u32, u32)>,
}

#[derive(Debug, Clone)]
pub struct VmEnv {
    pub(super) audit: Option<GroupAudit>,
    /// Immutable CoW base pages (shared via Arc so cloning VmEnv is O(dirty pages)!).
    pub base_pages: Arc<BTreeMap<u64, [u8; 4096]>>,
    /// Dirty/overlay guest physical byte memory (4 KiB pages keyed by `addr >> 12`).
    pub pages: BTreeMap<u64, [u8; 4096]>,
    /// Descriptor table buffer records (`0..SLOT_COUNT`).
    pub slots: Vec<BufDesc>,
    /// Root descriptors (`slot -> (base, window_base, window_size)`).
    pub root_bufs: HashMap<u8, (u64, u64, u32)>,
    /// Root constants (`(slot, dword) -> u32`).
    pub root_consts: HashMap<(u8, u32), u32>,
    /// Root table base slot (`slot -> base_slot`).
    pub root_tables: HashMap<u8, u32>,
    /// Set 0 binding 6 `BINDING_USAGE` bitset.
    pub usage: Vec<u32>,
    /// Storage image writes `(slot, coord) -> texel`.
    pub img_writes: BTreeMap<(u32, [u32; 4]), [u32; 4]>,
    /// Per-lane stage inputs (`(location, comp)` -> `[u32; 64]`).
    pub inputs: HashMap<(u32, u32), [u32; LANES]>,
    /// Per-lane FragCoord.
    pub frag_coord: [[f32; 4]; LANES],
    /// Per-lane GlobalInvocationId.
    pub global_id: [[u32; 3]; LANES],
    /// Per-lane LocalInvocationId.
    pub local_id: [[u32; 3]; LANES],
    /// Helper lane mask for fragment shaders.
    pub helper_mask: u64,
    /// WorkgroupId.
    pub workgroup_id: [u32; 3],
    /// Extra records dwords (4..8 per slot, e.g. image/d16 metadata).
    pub record_extra: Vec<[u32; 4]>,
    /// Optional explicit push constant overrides (if testing raw PushWord layout).
    pub push_override: Option<Vec<u32>>,
    /// Per-image-slot texel overrides (raw u32 bits, applied identically to live and fast).
    pub img_overrides: BTreeMap<u32, [u32; 4]>,
    /// Optional per-lane image texel overrides (applied identically to live and fast).
    pub img_lane_overrides: BTreeMap<u32, [[u32; 4]; LANES]>,
    /// Salt mixed into deterministic image hashing.
    pub img_salt: u64,
    /// Image return mode: 0 = [0,1] floats, 1 = small ints (bit 6 clear), 2 = lane-divergent mix.
    pub img_mode: u8,
}

#[derive(Debug, Clone, Default)]
pub struct VmStats {
    pub blocks_run: u64,
    pub insts_run: u64,
    pub set1_loads: u64,
    pub set1_stores: u64,
    pub set1_atomics: u64,
    pub psb_loads: u64,
    pub psb_stores: u64,
    pub psb_atomics: u64,
    pub img_ops: u64,
    pub usage_atomics: u64,
    pub unique_blocks: usize,
    pub total_blocks: usize,
    pub all_block_ids: Vec<u32>,
    pub visited_blocks: BTreeSet<u32>,
    pub read_addrs: BTreeSet<u64>,
    pub read_img_slots: BTreeSet<u32>,
    /// `(ssa_bool_id, polarity)` pairs seen across active lanes — enables O(N)
    /// hill-climbing through multi-clause `A && B && C` branch conjunctions!
    pub bool_outcomes: HashSet<(u32, bool)>,
    pub hit_step_limit: bool,
}

impl VmStats {
    pub fn merge_from(&mut self, other: &VmStats) {
        self.blocks_run += other.blocks_run;
        self.insts_run += other.insts_run;
        self.set1_loads += other.set1_loads;
        self.set1_stores += other.set1_stores;
        self.set1_atomics += other.set1_atomics;
        self.psb_loads += other.psb_loads;
        self.psb_stores += other.psb_stores;
        self.psb_atomics += other.psb_atomics;
        self.img_ops += other.img_ops;
        self.usage_atomics += other.usage_atomics;
        if self.all_block_ids.is_empty() {
            self.all_block_ids = other.all_block_ids.clone();
            self.total_blocks = other.total_blocks;
        }
        self.visited_blocks.extend(&other.visited_blocks);
        self.unique_blocks = self.visited_blocks.len();
        self.hit_step_limit |= other.hit_step_limit;
    }

    pub fn unreached_blocks(&self) -> Vec<(usize, u32)> {
        self.all_block_ids
            .iter()
            .enumerate()
            .filter(|(_, id)| !self.visited_blocks.contains(id))
            .map(|(idx, &id)| (idx, id))
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmResult {
    pub modified_mem: BTreeMap<u64, u8>,
    pub usage: Vec<u32>,
    pub img_writes: BTreeMap<(u32, [u32; 4]), [u32; 4]>,
    pub outputs: BTreeMap<(Option<u32>, Option<u32>), [[u32; 4]; LANES]>,
    pub killed_mask: u64,
}

impl VmEnv {
    pub fn deterministic(seed: u64) -> Self {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || -> u32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 32) as u32
        };

        let mut env = Self {
            base_pages: Arc::new(BTreeMap::new()),
            pages: BTreeMap::new(),
            slots: Vec::with_capacity(SLOT_COUNT as usize),
            root_bufs: HashMap::new(),
            root_consts: HashMap::new(),
            root_tables: HashMap::new(),
            usage: vec![0u32; USAGE_WORDS as usize],
            img_writes: BTreeMap::new(),
            inputs: HashMap::new(),
            frag_coord: [[0.0; 4]; LANES],
            global_id: [[0; 3]; LANES],
            local_id: [[0; 3]; LANES],
            helper_mask: 0,
            workgroup_id: [1, 2, 0],
            record_extra: vec![[0; 4]; SLOT_COUNT as usize],
            push_override: None,
            img_overrides: BTreeMap::new(),
            img_lane_overrides: BTreeMap::new(),
            img_salt: 0,
            img_mode: 0,
            audit: None,
        };

        // Populate guest buffer slots with deterministic small-and-medium valid
        // buffers, plus occasional null/zero-sized slots for OOB testing.
        for i in 0..SLOT_COUNT {
            let (base, size, stride) = if i % 19 == 18 {
                (0u64, 0u32, 0u32) // null buffer
            } else if i % 13 == 12 {
                (0x1_0000_0000 + u64::from(i) * 0x1_0000, 16u32, 4u32) // tiny buffer
            } else {
                (0x1_0000_0000 + u64::from(i) * 0x1_0000, 0x2000u32, 16u32)
            };
            env.slots.push(BufDesc { base, size, stride });
            if base != 0 {
                // Fill first 8 KiB with deterministic floats/ints (including small bounded ints
                // so shaders don't loop millions of times on random trip counts).
                for off in (0..size.min(0x2000)).step_by(4) {
                    let v = match (i + off / 4 + (seed as u32)) % 7 {
                        0 => next() % 4, // small uint (loop counts / flags / indices)
                        1 => (0.25f32 + ((next() % 100) as f32) * 0.01).to_bits(),
                        2 => (-0.5f32 + ((next() % 100) as f32) * 0.02).to_bits(),
                        3 => 0.0f32.to_bits(),
                        4 => 1.0f32.to_bits(),
                        5 => 0x3C00_3800u32 ^ ((next() & 0x03FF) << 16), // valid f16x2
                        _ => next() & 0x0000_00FF,
                    };
                    env.write_u32(base + u64::from(off), v);
                }
            }
            env.record_extra[i as usize] = [0, 0, 0, 0];
        }

        // Root buffers 0..32: each sits at a 16-byte aligned address inside its window.
        for slot in 0..32u8 {
            let win_base = 0x2_0000_0000u64 + u64::from(slot) * 0x1_0000;
            let buf_base = win_base + 0x100; // 16-byte aligned inside window
            let win_size = 0x4000u32;
            env.root_bufs.insert(slot, (buf_base, win_base, win_size));
            for off in (0..0x2000u32).step_by(4) {
                let v = match (u32::from(slot) + off / 4 + (seed as u32)) % 6 {
                    0 => next() % 3,
                    1 => (0.5f32 + ((next() % 50) as f32) * 0.02).to_bits(),
                    2 => (-0.25f32 + ((next() % 50) as f32) * 0.01).to_bits(),
                    3 => 1.0f32.to_bits(),
                    4 => 0.0f32.to_bits(),
                    _ => next() & 0x3F,
                };
                env.write_u32(buf_base + u64::from(off), v);
            }
            env.root_tables.insert(slot, (u32::from(slot) * 4) % (SLOT_COUNT - 32));
            for dw in 0..32u32 {
                let v = if dw % 3 == 0 { next() % 4 } else { (0.5f32 + (dw as f32) * 0.1).to_bits() };
                env.root_consts.insert((slot, dw), v);
            }
        }

        for lane in 0..LANES {
            let lx = (lane % 8) as u32;
            let ly = (lane / 8) as u32;
            env.local_id[lane] = [lx, ly, 0];
            env.global_id[lane] = [env.workgroup_id[0] * 8 + lx, env.workgroup_id[1] * 8 + ly, 0];
            env.frag_coord[lane] = [
                (lx as f32) + 0.5 + (seed as u32 & 7) as f32,
                (ly as f32) + 0.5,
                0.5f32,
                1.0f32,
            ];
        }
        // Per-lane vertex/pixel attributes for locations 0..16
        for loc in 0..16u32 {
            for comp in 0..4u32 {
                let mut arr = [0u32; LANES];
                for (lane, dst) in arr.iter_mut().enumerate() {
                    let f = ((lane as f32) * 0.03125 - 0.5) + (loc as f32) * 0.1 + (comp as f32) * 0.05;
                    *dst = if seed & 1 != 0 && lane == 0 && comp == 0 {
                        (-0.0f32).to_bits()
                    } else if seed & 1 != 0 && lane == 1 && comp == 0 {
                        f32::NAN.to_bits()
                    } else {
                        f.to_bits()
                    };
                }
                env.inputs.insert((loc, comp), arr);
            }
        }
        env
    }

    /// Deterministic environment seeded with realistic screen-viewport floats
    /// (`1920.0`, `1080.0`) at common constant-buffer offsets (`0x44`, `0x48`)
    /// and optional small-integer image fetches (`img_int_mode`) so tiled
    /// lighting/shadow/material compute shaders enter their main loops.
    pub fn deterministic_viewport(seed: u64, img_int_mode: bool) -> Self {
        let mut env = Self::deterministic(seed);
        if seed % 2 == 0 {
            env.workgroup_id = [0, 0, 0];
            for lane in 0..LANES {
                let lx = (lane % 8) as u32;
                let ly = (lane / 8) as u32;
                env.global_id[lane] = [lx, ly, 0];
            }
        }
        if img_int_mode {
            env.helper_mask = 0xDEAD;
        }
        let vp = [
            1920.0f32.to_bits(),
            1080.0f32.to_bits(),
            (1.0f32 / 1920.0).to_bits(),
            (1.0f32 / 1080.0).to_bits(),
        ];
        let bases: Vec<u64> = env
            .slots
            .iter()
            .filter(|s| s.base != 0 && s.size >= 0x80)
            .map(|s| s.base)
            .chain(env.root_bufs.values().map(|&(b, _, _)| b))
            .collect();
        for base in bases {
            for (k, &bits) in vp.iter().enumerate() {
                env.write_u32(base + 0x44 + (k as u64) * 4, bits);
            }
        }
        env
    }

    /// Freeze current `pages` into the CoW `base_pages` Arc so subsequent
    /// clones & diffs only touch the tiny set of mutated/written pages.
    pub fn freeze_base(&mut self) {
        if self.pages.is_empty() {
            return;
        }
        let mut merged = (*self.base_pages).clone();
        for (k, v) in std::mem::take(&mut self.pages) {
            merged.insert(k, v);
        }
        self.base_pages = Arc::new(merged);
    }

    pub fn read_u8(&self, addr: u64) -> u8 {
        if addr == 0 {
            return 0;
        }
        let page_idx = addr >> 12;
        if let Some(p) = self.pages.get(&page_idx) {
            return p[(addr & 0xFFF) as usize];
        }
        self.base_pages
            .get(&page_idx)
            .map_or(0, |p| p[(addr & 0xFFF) as usize])
    }

    pub fn write_u8(&mut self, addr: u64, val: u8) {
        if addr == 0 {
            return;
        }
        let page_idx = addr >> 12;
        let page = self.pages.entry(page_idx).or_insert_with(|| {
            self.base_pages
                .get(&page_idx)
                .copied()
                .unwrap_or([0u8; 4096])
        });
        page[(addr & 0xFFF) as usize] = val;
    }

    pub fn read_u16(&self, addr: u64) -> u16 {
        u16::from_le_bytes([self.read_u8(addr), self.read_u8(addr + 1)])
    }

    pub fn write_u16(&mut self, addr: u64, val: u16) {
        for (i, b) in val.to_le_bytes().into_iter().enumerate() {
            self.write_u8(addr + i as u64, b);
        }
    }

    pub fn read_u32(&self, addr: u64) -> u32 {
        u32::from_le_bytes([
            self.read_u8(addr),
            self.read_u8(addr + 1),
            self.read_u8(addr + 2),
            self.read_u8(addr + 3),
        ])
    }

    pub fn write_u32(&mut self, addr: u64, val: u32) {
        for (i, b) in val.to_le_bytes().into_iter().enumerate() {
            self.write_u8(addr + i as u64, b);
        }
    }

    fn build_push(&self, push_words: &[PushWord], push_base: u32, push_dwords: u32) -> Vec<u32> {
        if let Some(ov) = &self.push_override {
            return ov.clone();
        }
        let mut out = vec![0u32; (push_base + push_dwords + 16) as usize];
        for pw in push_words {
            let idx = (push_base + pw.index) as usize;
            if idx >= out.len() {
                out.resize(idx + 1, 0);
            }
            let val = match pw.root {
                RootType::Constants => *self.root_consts.get(&(pw.slot, pw.dword)).unwrap_or(&0),
                RootType::Table => {
                    let base = *self.root_tables.get(&pw.slot).unwrap_or(&0);
                    // Matches host: descriptor table push word is global slot offset.
                    base.wrapping_add(pw.offset / 8)
                }
                RootType::Descriptor => {
                    let (buf_base, win_base, _win_size) =
                        self.root_bufs.get(&pw.slot).copied().unwrap_or((0, 0, 0));
                    match pw.dword {
                        0 => buf_base as u32,
                        1 => (buf_base >> 32) as u32,
                        2 => {
                            // Window index in set 1: SLOT_COUNT + 1 + slot (window 0 is null)
                            if buf_base == 0 { SLOT_COUNT } else { SLOT_COUNT + 1 + u32::from(pw.slot) }
                        }
                        3 => {
                            if buf_base == 0 { NOWHERE } else { (buf_base - win_base) as u32 }
                        }
                        _ => 0,
                    }
                }
                RootType::ResourceHeap | RootType::SamplerHeap => 0,
                RootType::ImmediateSampler | RootType::Other(_) => 0,
            };
            out[idx] = val;
        }
        out
    }

    fn set1_region(&self, slot: u32) -> (u64, u32) {
        if slot < SLOT_COUNT {
            let d = self.slots[slot as usize];
            (d.base, d.size)
        } else if slot == SLOT_COUNT {
            (0, 0) // NO_WINDOW -> reads 0, drops writes
        } else {
            let root_slot = (slot - SLOT_COUNT - 1) as u8;
            if let Some(&(_buf_base, win_base, win_size)) = self.root_bufs.get(&root_slot) {
                (win_base, win_size)
            } else {
                (0, 0)
            }
        }
    }

    fn read_record_dword(&self, dw: u32) -> u32 {
        let slot = dw / 8;
        let field = dw % 8;
        if slot >= SLOT_COUNT {
            return 0; // trailing read-guard zeros
        }
        let d = self.slots[slot as usize];
        match field {
            0 => d.base as u32,
            1 => (d.base >> 32) as u32,
            2 => d.size,
            3 => d.stride,
            k => self.record_extra[slot as usize][(k - 4) as usize],
        }
    }
}

fn parse_module(words: &[u32]) -> Result<SpvModule, String> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return Err("invalid SPIR-V header".into());
    }
    let mut exec_model = 5u32; // GLCompute
    let mut local_size = [0u32; 3];
    let mut entry_fn = 0u32;
    let mut types: HashMap<u32, SpvType> = HashMap::new();
    let mut raw_consts: Vec<SpvInst> = Vec::new();
    let mut undefs: HashMap<u32, u32> = HashMap::new();
    let mut globals: HashMap<u32, GlobalVar> = HashMap::new();
    let mut decs: HashMap<u32, Vec<(u32, Vec<u32>)>> = HashMap::new();
    let mut member_decs: HashMap<(u32, u32), Vec<(u32, Vec<u32>)>> = HashMap::new();
    let mut array_strides: HashMap<u32, u32> = HashMap::new();

    // First pass: collect types, decorations, globals, entry point, and functions
    let mut functions: HashMap<u32, Vec<SpvInst>> = HashMap::new();
    let mut cur_fn: Option<u32> = None;
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let opcode = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            return Err(format!("truncated SPIR-V at word {i}"));
        }
        let w = &words[i + 1..i + wc];
        match opcode {
            op::ENTRY_POINT => {
                exec_model = w[0];
                entry_fn = w[1];
            }
            op::EXECUTION_MODE => {
                if w.len() >= 5 && w[1] == 17 {
                    // LocalSize
                    local_size = [w[2], w[3], w[4]];
                }
            }
            op::DECORATE => {
                decs.entry(w[0]).or_default().push((w[1], w[2..].to_vec()));
                if w[1] == 6 && w.len() >= 3 {
                    array_strides.insert(w[0], w[2]);
                }
            }
            op::MEMBER_DECORATE => {
                member_decs.entry((w[0], w[1])).or_default().push((w[2], w[3..].to_vec()));
            }
            op::TYPE_VOID => { types.insert(w[0], SpvType::Void); }
            op::TYPE_BOOL => { types.insert(w[0], SpvType::Bool); }
            op::TYPE_INT => { types.insert(w[0], SpvType::Int { width: w[1], signed: w[2] != 0 }); }
            op::TYPE_FLOAT => { types.insert(w[0], SpvType::Float(w[1])); }
            op::TYPE_VECTOR => { types.insert(w[0], SpvType::Vector { elem: w[1], count: w[2] }); }
            op::TYPE_ARRAY => { types.insert(w[0], SpvType::Array { elem: w[1], len: w[2] }); }
            op::TYPE_RUNTIME_ARRAY => { types.insert(w[0], SpvType::RuntimeArray { elem: w[1], stride: 0 }); }
            op::TYPE_STRUCT => { types.insert(w[0], SpvType::Struct { fields: w[1..].to_vec(), offsets: Vec::new() }); }
            op::TYPE_POINTER => { types.insert(w[0], SpvType::Pointer { sc: w[1], pointee: w[2] }); }
            op::TYPE_IMAGE => {
                types.insert(w[0], SpvType::Image { dim: w[2], arrayed: w[4], ms: w[5], sampled: w[6] });
            }
            op::TYPE_SAMPLER => { types.insert(w[0], SpvType::Sampler); }
            op::TYPE_SAMPLED_IMAGE => { types.insert(w[0], SpvType::SampledImage(w[1])); }
            op::TYPE_FUNCTION => { types.insert(w[0], SpvType::Other); }
            op::CONSTANT_TRUE | op::CONSTANT_FALSE | op::CONSTANT | op::CONSTANT_COMPOSITE => {
                raw_consts.push(SpvInst { op: opcode, words: w.to_vec() });
            }
            op::UNDEF => {
                undefs.insert(w[1], w[0]);
            }
            op::VARIABLE if cur_fn.is_none() => {
                let ptr_ty = w[0];
                let id = w[1];
                let sc = w[2];
                let init = w.get(3).copied();
                let pointee = match types.get(&ptr_ty) {
                    Some(SpvType::Pointer { pointee, .. }) => *pointee,
                    _ => 0,
                };
                globals.insert(id, GlobalVar {
                    id, sc, pointee, init,
                    set: None, binding: None, builtin: None, location: None, component: None,
                });
            }
            op::FUNCTION => {
                cur_fn = Some(w[1]);
                functions.insert(w[1], Vec::new());
            }
            op::FUNCTION_END => {
                cur_fn = None;
            }
            _ => {
                if let Some(fid) = cur_fn {
                    functions.get_mut(&fid).unwrap().push(SpvInst { op: opcode, words: w.to_vec() });
                }
            }
        }
        i += wc;
    }

    // Apply decorations to RuntimeArray, Struct, and GlobalVar
    for (id, ty) in types.iter_mut() {
        match ty {
            SpvType::RuntimeArray { stride, .. } => {
                if let Some(&s) = array_strides.get(id) {
                    *stride = s;
                }
            }
            SpvType::Struct { fields, offsets } => {
                *offsets = (0..fields.len())
                    .map(|idx| {
                        member_decs
                            .get(&(*id, idx as u32))
                            .and_then(|v| v.iter().find(|(d, _)| *d == 35).and_then(|(_, a)| a.first().copied()))
                            .unwrap_or((idx as u32) * 4)
                    })
                    .collect();
            }
            _ => {}
        }
    }
    for (id, gv) in globals.iter_mut() {
        if let Some(ds) = decs.get(id) {
            for (d, args) in ds {
                match *d {
                    34 => gv.set = args.first().copied(),
                    33 => gv.binding = args.first().copied(),
                    11 => gv.builtin = args.first().copied(),
                    30 => gv.location = args.first().copied(),
                    31 => gv.component = args.first().copied(),
                    _ => {}
                }
            }
        }
    }

    // Evaluate constants
    let mut consts: HashMap<u32, Val> = HashMap::new();
    for inst in raw_consts {
        let w = &inst.words;
        match inst.op {
            op::CONSTANT_TRUE => { consts.insert(w[1], Val::Bool(true)); }
            op::CONSTANT_FALSE => { consts.insert(w[1], Val::Bool(false)); }
            op::CONSTANT => {
                let ty = types.get(&w[0]);
                let val = match ty {
                    Some(SpvType::Int { width: 8, .. }) => Val::U8(w[2] as u8),
                    Some(SpvType::Int { width: 16, .. }) => Val::U16(w[2] as u16),
                    Some(SpvType::Int { width: 32, .. }) => Val::U32(w[2]),
                    Some(SpvType::Int { width: 64, .. }) => {
                        let hi = w.get(3).copied().unwrap_or(0);
                        Val::U64(u64::from(w[2]) | (u64::from(hi) << 32))
                    }
                    Some(SpvType::Float(32)) => Val::F32(f32::from_bits(w[2])),
                    _ => Val::U32(w[2]),
                };
                consts.insert(w[1], val);
            }
            op::CONSTANT_COMPOSITE => {
                let elems: Vec<Val> = w[2..]
                    .iter()
                    .map(|id| consts.get(id).cloned().unwrap_or(Val::U32(0)))
                    .collect();
                match types.get(&w[0]) {
                    Some(SpvType::Vector { .. }) | Some(SpvType::Array { .. }) => {
                        consts.insert(w[1], Val::Vec(elems));
                    }
                    _ => {
                        consts.insert(w[1], Val::Struct(elems));
                    }
                }
            }
            _ => {}
        }
    }

    // Split entry function into basic blocks
    let fn_insts = functions.remove(&entry_fn).ok_or("entry function not found")?;
    let mut entry_block = 0u32;
    let mut block_order: Vec<u32> = Vec::new();
    let mut blocks: HashMap<u32, Block> = HashMap::new();
    let mut func_vars: Vec<(u32, u32)> = Vec::new();
    let mut cur_lbl: Option<u32> = None;
    let mut phis = Vec::new();
    let mut body = Vec::new();
    let mut merge = MergeKind::None;

    for inst in fn_insts {
        match inst.op {
            op::LABEL => {
                let lbl = inst.words[0];
                if entry_block == 0 {
                    entry_block = lbl;
                }
                block_order.push(lbl);
                cur_lbl = Some(lbl);
                phis.clear();
                body.clear();
                merge = MergeKind::None;
            }
            op::VARIABLE => {
                let ptr_ty = inst.words[0];
                let id = inst.words[1];
                let pointee = match types.get(&ptr_ty) {
                    Some(SpvType::Pointer { pointee, .. }) => *pointee,
                    _ => 0,
                };
                func_vars.push((id, pointee));
            }
            op::PHI => phis.push(inst),
            op::SELECTION_MERGE => merge = MergeKind::Selection(inst.words[0]),
            op::LOOP_MERGE => merge = MergeKind::Loop { merge: inst.words[0], cont: inst.words[1] },
            op::BRANCH | op::BRANCH_CONDITIONAL | op::SWITCH | op::RETURN | op::KILL | op::UNREACHABLE => {
                let lbl = cur_lbl.take().ok_or("terminator outside block")?;
                blocks.insert(lbl, Block {
                    phis: std::mem::take(&mut phis),
                    body: std::mem::take(&mut body),
                    merge,
                    term: inst,
                });
            }
            _ => body.push(inst),
        }
    }

    Ok(SpvModule {
        exec_model,
        local_size,
        types,
        consts,
        undefs,
        globals,
        array_strides,
        entry_block,
        block_order,
        blocks,
        func_vars,
    })
}

fn default_val(types: &HashMap<u32, SpvType>, ty_id: u32) -> Val {
    match types.get(&ty_id) {
        Some(SpvType::Bool) => Val::Bool(false),
        Some(SpvType::Int { width: 8, .. }) => Val::U8(0),
        Some(SpvType::Int { width: 16, .. }) => Val::U16(0),
        Some(SpvType::Int { width: 32, .. }) => Val::U32(0),
        Some(SpvType::Int { width: 64, .. }) => Val::U64(0),
        Some(SpvType::Float(32)) => Val::F32(0.0),
        Some(SpvType::Vector { elem, count }) => Val::Vec(vec![default_val(types, *elem); *count as usize]),
        Some(SpvType::Struct { fields, .. }) => {
            Val::Struct(fields.iter().map(|&f| default_val(types, f)).collect())
        }
        _ => Val::U32(0),
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x3FF);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_f16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16);
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x80_0000) >> (14 - e);
        return sign | (m as u16);
    }
    // Round to nearest even
    let round = mant + 0x0FFF + ((mant >> 13) & 1);
    if round >= 0x80_0000 {
        let e2 = e + 1;
        if e2 >= 31 { sign | 0x7C00 } else { sign | ((e2 as u16) << 10) }
    } else {
        sign | ((e as u16) << 10) | ((round >> 13) as u16)
    }
}

fn hash_texel(tag: u64, slot: u32, sampler: u32, coords: &[u32]) -> [f32; 4] {
    let mut h = tag
        ^ (u64::from(slot).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ (u64::from(sampler).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    for &c in coords {
        // Normalize -0.0 to +0.0 only? No: keep exact bits so any coord drift is caught!
        h = (h ^ u64::from(c)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
    }
    let mut out = [0.0f32; 4];
    for o in &mut out {
        h = h.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((h >> 40) & 0xFFFF) as f32 / 65535.0;
        *o = u;
    }
    out
}

enum Frame {
    Selection {
        merge: u32,
        pending: Vec<(u32, u64)>,
        converged: u64,
    },
    Loop {
        header: u32,
        merge: u32,
        cont: u32,
        break_mask: u64,
        cont_mask: u64,
        iters: u32,
    },
}

pub struct ParsedSpv {
    module: SpvModule,
}

impl ParsedSpv {
    pub fn parse(words: &[u32]) -> Result<Self, String> {
        Ok(Self { module: parse_module(words)? })
    }

    /// Extract shader-specific comparison/mask constants (`OpConstant` u32/f32
    /// plus +/-1 neighbors) for dictionary-guided fuzzing (zero hardcoding!).
    pub fn extract_const_dict(&self) -> Vec<u32> {
        let mut set: BTreeSet<u32> = BTreeSet::new();
        for blk in self.module.blocks.values() {
            for inst in &blk.body {
                let interesting_op = matches!(
                    inst.op,
                    op::I_EQUAL
                        | op::I_NOT_EQUAL
                        | op::U_LESS_THAN
                        | op::U_GREATER_THAN
                        | op::U_LESS_THAN_EQUAL
                        | op::U_GREATER_THAN_EQUAL
                        | op::S_LESS_THAN
                        | op::S_GREATER_THAN
                        | op::S_LESS_THAN_EQUAL
                        | op::S_GREATER_THAN_EQUAL
                        | op::F_ORD_EQUAL
                        | op::F_ORD_NOT_EQUAL
                        | op::F_ORD_LESS_THAN
                        | op::F_ORD_GREATER_THAN
                        | op::F_ORD_LESS_THAN_EQUAL
                        | op::F_ORD_GREATER_THAN_EQUAL
                        | op::BITWISE_AND
                        | op::BITWISE_OR
                        | op::BITWISE_XOR
                );
                if !interesting_op {
                    continue;
                }
                for &id in inst.words.iter().skip(2) {
                    if let Some(v) = self.module.consts.get(&id) {
                        let raw = v.as_u32();
                        set.insert(raw);
                        if matches!(v, Val::U32(_)) && raw > 0 && raw < 0x10_0000 {
                            set.insert(raw.wrapping_sub(1));
                            set.insert(raw.wrapping_add(1));
                        }
                    }
                }
            }
        }
        // Also include packed f16x2 values (0.0, 0.5, 1.0, 4.0, 100.0, -1.0) for UnpackHalf2x16 checks
        for f16_pair in [0x3800_3800u32, 0x3C00_3C00, 0x4400_4400, 0x5640_5640, 0xBC00_BC00] {
            set.insert(f16_pair);
        }
        set.into_iter().take(128).collect()
    }

    pub fn total_blocks(&self) -> usize {
        self.module.block_order.len()
    }

    pub fn block_order(&self) -> &[u32] {
        &self.module.block_order
    }

    /// Classify every unreached block ID by static CFG reachability and terminator/role.
    pub fn classify_unreached(&self, visited: &BTreeSet<u32>) -> Vec<(usize, u32, &'static str)> {
        let mut reachable: HashSet<u32> = HashSet::new();
        let mut stack = vec![self.module.entry_block];
        while let Some(b) = stack.pop() {
            if !reachable.insert(b) {
                continue;
            }
            if let Some(blk) = self.module.blocks.get(&b) {
                let w = &blk.term.words;
                match blk.term.op {
                    op::BRANCH if !w.is_empty() => stack.push(w[0]),
                    op::BRANCH_CONDITIONAL if w.len() >= 3 => {
                        stack.push(w[1]);
                        stack.push(w[2]);
                    }
                    op::SWITCH if w.len() >= 2 => {
                        stack.push(w[1]);
                        for chunk in w[2..].chunks(2) {
                            if chunk.len() == 2 {
                                stack.push(chunk[1]);
                            }
                        }
                    }
                    _ => {}
                }
                match blk.merge {
                    MergeKind::Selection(m) => stack.push(m),
                    MergeKind::Loop { merge, cont } => {
                        stack.push(merge);
                        stack.push(cont);
                    }
                    MergeKind::None => {}
                }
            }
        }
        self.module
            .block_order
            .iter()
            .enumerate()
            .filter(|(_, id)| !visited.contains(id))
            .map(|(idx, &id)| {
                let reason = if !reachable.contains(&id) {
                    "unreachable_from_entry"
                } else if let Some(blk) = self.module.blocks.get(&id) {
                    match blk.term.op {
                        op::UNREACHABLE => "op_unreachable",
                        op::KILL => "discard_kill",
                        _ if blk.body.is_empty() && blk.phis.is_empty() => "empty_merge_or_trampoline",
                        _ => "untriggered_branch",
                    }
                } else {
                    "missing"
                };
                (idx, id, reason)
            })
            .collect()
    }
}

pub fn run_spirv(
    words: &[u32],
    push_words: &[PushWord],
    push_base: u32,
    push_dwords: u32,
    env: &mut VmEnv,
    step_limit: u64,
) -> Result<(VmResult, VmStats), String> {
    let parsed = ParsedSpv::parse(words)?;
    run_parsed(&parsed, push_words, push_base, push_dwords, env, step_limit)
}

pub fn run_parsed(
    parsed: &ParsedSpv,
    push_words: &[PushWord],
    push_base: u32,
    push_dwords: u32,
    env: &mut VmEnv,
    step_limit: u64,
) -> Result<(VmResult, VmStats), String> {
    let module = &parsed.module;
    let initial_pages = env.pages.clone();
    let push_data = env.build_push(push_words, push_base, push_dwords);

    let mut ssa: HashMap<u32, [Val; LANES]> = HashMap::new();
    let mut fvars: HashMap<u32, [Val; LANES]> = HashMap::new();
    let mut fvar_ids: HashSet<u32> = HashSet::new();
    for &(id, pointee) in &module.func_vars {
        let d = default_val(&module.types, pointee);
        fvars.insert(id, std::array::from_fn(|_| d.clone()));
        fvar_ids.insert(id);
    }
    let mut workgroup: HashMap<(u32, u32), Val> = HashMap::new();
    let mut pending = HashMap::new();
    let mut privates: HashMap<(u32, u32), [Val; LANES]> = HashMap::new();
    // Initialize Private constant arrays if any
    for gv in module.globals.values() {
        if gv.sc == 6 {
            if let Some(init_id) = gv.init {
                if let Some(Val::Vec(elems)) = module.consts.get(&init_id) {
                    for (idx, v) in elems.iter().enumerate() {
                        privates.insert((gv.id, idx as u32), std::array::from_fn(|_| v.clone()));
                    }
                }
            }
        }
    }
    let mut outputs: BTreeMap<(Option<u32>, Option<u32>), [[u32; 4]; LANES]> = BTreeMap::new();

    let mut prev_block = [0u32; LANES];
    let mut killed_mask: u64 = 0;
    let mut helper_mask: u64 = if module.exec_model == 4 { env.helper_mask } else { 0 };
    let mut stats = VmStats::default();
    let mut visited: HashSet<u32> = HashSet::new();

    let get_lane = |id: u32, lane: usize, ssa: &HashMap<u32, [Val; LANES]>| -> Val {
        if let Some(v) = module.consts.get(&id) {
            return v.clone();
        }
        if let Some(&ty_id) = module.undefs.get(&id) {
            return default_val(&module.types, ty_id);
        }
        if let Some(arr) = ssa.get(&id) {
            return arr[lane].clone();
        }
        if let Some(gv) = module.globals.get(&id) {
            return Val::Ptr(match gv.sc {
                1 => Ptr::Input { var: gv.id, comp: None },
                3 => Ptr::Output { var: gv.id, comp: None },
                9 => Ptr::Push(0),
                12 if gv.set == Some(0) && gv.binding == Some(BINDING_RECORDS) => Ptr::Records(0),
                12 if gv.set == Some(0) && gv.binding == Some(BINDING_USAGE) => Ptr::Usage(0),
                12 if gv.set == Some(1) && gv.binding == Some(0) => {
                    Ptr::Set1 { slot: 0, byte_off: 0, elem_ty: gv.pointee }
                }
                0 => match gv.binding {
                    Some(BINDING_SAMPLERS) => Ptr::Sampler(0),
                    Some(b) => Ptr::Image { binding: b, slot: 0 },
                    None => Ptr::Null,
                },
                4 => Ptr::Workgroup { var: gv.id, idx: 0 },
                6 => Ptr::Private { var: gv.id, idx: 0 },
                _ => Ptr::Null,
            });
        }
        if fvar_ids.contains(&id) {
            return Val::Ptr(Ptr::FuncVar { var: id, elem_idx: None });
        }
        Val::U32(0)
    };

    let read_builtin = |builtin: u32, lane: usize, helper_mask: u64, env: &VmEnv| -> Val {
        let tx = module.local_size[0].max(1);
        let ty = module.local_size[1].max(1);
        let lx = (lane as u32) % tx;
        let ly = ((lane as u32) / tx) % ty;
        let lz = (lane as u32) / (tx * ty);
        match builtin {
            28 => {
                // GlobalInvocationId
                let w = env.workgroup_id;
                let tz = module.local_size[2].max(1);
                Val::Vec(vec![
                    Val::U32(w[0] * tx + lx),
                    Val::U32(w[1] * ty + ly),
                    Val::U32(w[2] * tz + lz),
                ])
            }
            27 => {
                // LocalInvocationId
                Val::Vec(vec![Val::U32(lx), Val::U32(ly), Val::U32(lz)])
            }
            26 => {
                // WorkgroupId
                let w = env.workgroup_id;
                Val::Vec(vec![Val::U32(w[0]), Val::U32(w[1]), Val::U32(w[2])])
            }
            29 => Val::U32(lane as u32), // LocalInvocationIndex
            15 => {
                // FragCoord
                let f = env.frag_coord[lane];
                Val::Vec(vec![Val::F32(f[0]), Val::F32(f[1]), Val::F32(f[2]), Val::F32(f[3])])
            }
            17 => Val::Bool(true), // FrontFacing
            23 => Val::Bool((helper_mask >> lane) & 1 != 0), // HelperInvocation
            18 => Val::U32(0), // SampleId
            36 => Val::U32(LANES as u32), // SubgroupSize
            41 => Val::U32(lane as u32), // SubgroupLocalInvocationId
            44 => {
                // SubgroupEqMask
                let m = 1u64 << lane;
                Val::Vec(vec![Val::U32(m as u32), Val::U32((m >> 32) as u32), Val::U32(0), Val::U32(0)])
            }
            45 => {
                // SubgroupGeMask
                let m = !0u64 << lane;
                Val::Vec(vec![Val::U32(m as u32), Val::U32((m >> 32) as u32), Val::U32(0), Val::U32(0)])
            }
            46 => {
                // SubgroupGtMask
                let m = if lane >= 63 { 0 } else { !0u64 << (lane + 1) };
                Val::Vec(vec![Val::U32(m as u32), Val::U32((m >> 32) as u32), Val::U32(0), Val::U32(0)])
            }
            47 => {
                // SubgroupLeMask
                let m = if lane >= 63 { !0u64 } else { (1u64 << (lane + 1)) - 1 };
                Val::Vec(vec![Val::U32(m as u32), Val::U32((m >> 32) as u32), Val::U32(0), Val::U32(0)])
            }
            48 => {
                // SubgroupLtMask
                let m = (1u64 << lane) - 1;
                Val::Vec(vec![Val::U32(m as u32), Val::U32((m >> 32) as u32), Val::U32(0), Val::U32(0)])
            }
            _ => Val::U32(0),
        }
    };

    let load_mem_val = |env: &VmEnv, base: u64, byte_off: u64, limit: Option<u64>, ty_id: u32| -> Val {
        let in_bounds = |off: u64, sz: u64| -> bool {
            base != 0 && limit.is_none_or(|lim| off.checked_add(sz).is_some_and(|e| e <= lim))
        };
        match module.types.get(&ty_id) {
            Some(SpvType::Int { width: 8, .. }) => {
                Val::U8(if in_bounds(byte_off, 1) { env.read_u8(base + byte_off) } else { 0 })
            }
            Some(SpvType::Int { width: 16, .. }) => {
                Val::U16(if in_bounds(byte_off, 2) { env.read_u16(base + byte_off) } else { 0 })
            }
            Some(SpvType::Int { width: 32, .. }) => {
                Val::U32(if in_bounds(byte_off, 4) { env.read_u32(base + byte_off) } else { 0 })
            }
            Some(SpvType::Float(32)) => {
                Val::F32(f32::from_bits(if in_bounds(byte_off, 4) { env.read_u32(base + byte_off) } else { 0 }))
            }
            Some(SpvType::Int { width: 64, .. }) => {
                let lo = if in_bounds(byte_off, 4) { env.read_u32(base + byte_off) } else { 0 };
                let hi = if in_bounds(byte_off + 4, 4) { env.read_u32(base + byte_off + 4) } else { 0 };
                Val::U64(u64::from(lo) | (u64::from(hi) << 32))
            }
            Some(SpvType::Vector { elem, count }) => {
                // Per-dword bounds check matches AMD Polaris buffer_load / s_buffer_load!
                let mut vs = Vec::with_capacity(*count as usize);
                let step = match module.types.get(elem) {
                    Some(SpvType::Int { width, .. }) | Some(SpvType::Float(width)) => u64::from(*width / 8),
                    _ => 4,
                };
                for k in 0..*count {
                    let off = byte_off + u64::from(k) * step;
                    let w = if in_bounds(off, step) {
                        match step {
                            1 => Val::U8(env.read_u8(base + off)),
                            2 => Val::U16(env.read_u16(base + off)),
                            _ => match module.types.get(elem) {
                                Some(SpvType::Float(32)) => Val::F32(f32::from_bits(env.read_u32(base + off))),
                                _ => Val::U32(env.read_u32(base + off)),
                            },
                        }
                    } else {
                        default_val(&module.types, *elem)
                    };
                    vs.push(w);
                }
                Val::Vec(vs)
            }
            _ => Val::U32(if in_bounds(byte_off, 4) { env.read_u32(base + byte_off) } else { 0 }),
        }
    };

    let store_mem_val = |env: &mut VmEnv, base: u64, byte_off: u64, limit: Option<u64>, val: &Val| {
        let in_bounds = |off: u64, sz: u64| -> bool {
            base != 0 && limit.is_none_or(|lim| off.checked_add(sz).is_some_and(|e| e <= lim))
        };
        match val {
            Val::U8(v) => if in_bounds(byte_off, 1) { env.write_u8(base + byte_off, *v); }
            Val::U16(v) => if in_bounds(byte_off, 2) { env.write_u16(base + byte_off, *v); }
            Val::U32(v) => if in_bounds(byte_off, 4) { env.write_u32(base + byte_off, *v); }
            Val::F32(f) => if in_bounds(byte_off, 4) { env.write_u32(base + byte_off, f.to_bits()); }
            Val::U64(v) => {
                if in_bounds(byte_off, 4) { env.write_u32(base + byte_off, *v as u32); }
                if in_bounds(byte_off + 4, 4) { env.write_u32(base + byte_off + 4, (*v >> 32) as u32); }
            }
            Val::Vec(vs) => {
                for (k, v) in vs.iter().enumerate() {
                    let off = byte_off + (k as u64) * 4;
                    if in_bounds(off, 4) {
                        env.write_u32(base + off, v.as_u32());
                    }
                }
            }
            _ => {}
        }
    };

    let mut stack: Vec<Frame> = Vec::new();
    let active_init = if module.exec_model == 5 {
        let threads = module.local_size[0]
            .saturating_mul(module.local_size[1])
            .saturating_mul(module.local_size[2]);
        if threads > 0 && threads < 64 {
            (1u64 << threads) - 1
        } else {
            !0u64
        }
    } else {
        !0u64
    };
    let mut cur_opt: Option<(u32, u64)> = Some((module.entry_block, active_init));

    'main: while let Some((blk_id, active)) = cur_opt {
        if active == 0 {
            cur_opt = None;
            continue;
        }
        stats.blocks_run += 1;
        if stats.blocks_run > step_limit {
            stats.hit_step_limit = true;
            break;
        }
        visited.insert(blk_id);
        let blk = module.blocks.get(&blk_id).ok_or_else(|| format!("missing block {blk_id}"))?;

        // 1. Evaluate OpPhi simultaneously before writing results
        if !blk.phis.is_empty() {
            let mut phi_updates: Vec<(u32, [Val; LANES])> = Vec::with_capacity(blk.phis.len());
            for phi in &blk.phis {
                let res_ty = phi.words[0];
                let res_id = phi.words[1];
                let mut arr = ssa
                    .get(&res_id)
                    .cloned()
                    .unwrap_or_else(|| std::array::from_fn(|_| default_val(&module.types, res_ty)));
                for lane in 0..LANES {
                    if (active >> lane) & 1 == 0 {
                        continue;
                    }
                    let pb = prev_block[lane];
                    for pair in phi.words[2..].chunks_exact(2) {
                        if pair[1] == pb {
                            arr[lane] = get_lane(pair[0], lane, &ssa);
                            break;
                        }
                    }
                }
                phi_updates.push((res_id, arr));
            }
            for (id, arr) in phi_updates {
                ssa.insert(id, arr);
            }
        }

        // 2. Execute body instructions
        for inst in &blk.body {
            stats.insts_run += 1;
            let w = &inst.words;
            match inst.op {
                op::DEMOTE_TO_HELPER => {
                    helper_mask |= active;
                }
                op::CONTROL_BARRIER if env.audit.is_some() => {
                    let audit = env.audit.as_mut().unwrap();
                    let params: Vec<_> = w.iter().map(|&k| get_lane(k, 0, &ssa).as_u32()).collect();
                    if active != u64::MAX || params != [2, 2, 0x108] || audit.barriers != 0
                        || Some(pending.len() as u32) != audit.lds_words
                    {
                        return Err(format!("invalid group publication {active:x} {params:?} words={}", pending.len()));
                    }
                    workgroup.extend(pending.drain());
                    audit.barriers += 1;
                }
                op::CONTROL_BARRIER | op::MEMORY_BARRIER => {}
                op::STORE => {
                    let ptr_id = w[0];
                    let val_id = w[1];
                    for lane in 0..LANES {
                        if (active >> lane) & 1 == 0 {
                            continue;
                        }
                        let Val::Ptr(p) = get_lane(ptr_id, lane, &ssa) else { continue };
                        let val = get_lane(val_id, lane, &ssa);
                        let is_helper = (helper_mask >> lane) & 1 != 0;
                        match p {
                            Ptr::FuncVar { var, elem_idx } => {
                                if let Some(arr) = fvars.get_mut(&var) {
                                    if let Some(idx) = elem_idx {
                                        if let Val::Vec(ref mut v) = arr[lane] {
                                            if (idx as usize) < v.len() {
                                                v[idx as usize] = val;
                                            }
                                        }
                                    } else {
                                        arr[lane] = val;
                                    }
                                }
                            }
                            Ptr::Output { var, comp } => {
                                if is_helper { continue; }
                                if let Some(gv) = module.globals.get(&var) {
                                    let entry = outputs
                                        .entry((gv.location, gv.builtin))
                                        .or_insert([[0u32; 4]; LANES]);
                                    match val {
                                        Val::Vec(vs) => {
                                            for (k, v) in vs.iter().enumerate().take(4) {
                                                entry[lane][k] = v.as_u32();
                                            }
                                        }
                                        other => {
                                            let c = comp.or(gv.component).unwrap_or(0) as usize;
                                            if c < 4 {
                                                entry[lane][c] = other.as_u32();
                                            }
                                        }
                                    }
                                }
                            }
                            Ptr::Usage(idx) => {
                                if !is_helper && (idx as usize) < env.usage.len() {
                                    env.usage[idx as usize] = val.as_u32();
                                }
                            }
                            Ptr::Psb { addr, .. } => {
                                if !is_helper {
                                    stats.psb_stores += 1;
                                    store_mem_val(env, addr, 0, None, &val);
                                }
                            }
                            Ptr::Set1 { slot, byte_off, .. } => {
                                if !is_helper {
                                    stats.set1_stores += 1;
                                    let (base, size) = env.set1_region(slot);
                                    store_mem_val(env, base, u64::from(byte_off), Some(u64::from(size)), &val);
                                }
                            }
                            Ptr::Workgroup { var, idx } => {
                                if let Some(words) = env.audit.as_ref().and_then(|a| a.lds_words) {
                                    if idx >= words || workgroup.contains_key(&(var, idx))
                                        || pending.insert((var, idx), val).is_some()
                                    {
                                        return Err(format!("invalid or duplicate LDS store {var}[{idx}]"));
                                    }
                                } else {
                                    workgroup.insert((var, idx), val);
                                }
                            }
                            Ptr::Private { var, idx } => {
                                let arr = privates
                                    .entry((var, idx))
                                    .or_insert_with(|| std::array::from_fn(|_| Val::U32(0)));
                                arr[lane] = val;
                            }
                            _ => {}
                        }
                    }
                }
                op::IMAGE_WRITE => {
                    let img_id = w[0];
                    let coord_id = w[1];
                    let texel_id = w[2];
                    for lane in 0..LANES {
                        if (active >> lane) & 1 == 0 || (helper_mask >> lane) & 1 != 0 {
                            continue;
                        }
                        stats.img_ops += 1;
                        let Val::ImageRef { slot, .. } = get_lane(img_id, lane, &ssa) else { continue };
                        let coord = match get_lane(coord_id, lane, &ssa) {
                            Val::Vec(v) => [
                                v.first().map_or(0, Val::as_u32),
                                v.get(1).map_or(0, Val::as_u32),
                                v.get(2).map_or(0, Val::as_u32),
                                v.get(3).map_or(0, Val::as_u32),
                            ],
                            x => [x.as_u32(), 0, 0, 0],
                        };
                        let texel = match get_lane(texel_id, lane, &ssa) {
                            Val::Vec(v) => [
                                v.first().map_or(0, Val::as_u32),
                                v.get(1).map_or(0, Val::as_u32),
                                v.get(2).map_or(0, Val::as_u32),
                                v.get(3).map_or(0, Val::as_u32),
                            ],
                            x => [x.as_u32(), 0, 0, 0],
                        };
                        env.img_writes.insert((slot, coord), texel);
                        if let Some(a) = &mut env.audit {
                            a.writes.push((lane, slot, coord, texel));
                        }
                    }
                }
                _ => {
                    // Instruction with (res_ty, res_id)
                    if w.len() < 2 {
                        continue;
                    }
                    let res_ty = w[0];
                    let res_id = w[1];
                    let mut out_arr = ssa
                        .get(&res_id)
                        .cloned()
                        .unwrap_or_else(|| std::array::from_fn(|_| default_val(&module.types, res_ty)));
                    let is_bool_res = matches!(module.types.get(&res_ty), Some(SpvType::Bool));

                    // Handle subgroup / wave-wide ops first
                    match inst.op {
                        op::GROUP_NON_UNIFORM_ELECT => {
                            let first = active.trailing_zeros() as usize;
                            for lane in 0..LANES {
                                if (active >> lane) & 1 != 0 {
                                    out_arr[lane] = Val::Bool(lane == first);
                                }
                            }
                            if is_bool_res && stats.bool_outcomes.len() < 4096 {
                        let (mut t, mut f) = (false, false);
                        for lane in 0..LANES {
                            if (active >> lane) & 1 != 0 {
                                if out_arr[lane].as_bool() { t = true; } else { f = true; }
                                if t && f { break; }
                            }
                        }
                        if t { stats.bool_outcomes.insert((res_id, true)); }
                        if f { stats.bool_outcomes.insert((res_id, false)); }
                    }
                    ssa.insert(res_id, out_arr);
                            continue;
                        }
                        op::GROUP_NON_UNIFORM_ALL | op::GROUP_NON_UNIFORM_ANY => {
                            let mut all = true;
                            let mut any = false;
                            for lane in 0..LANES {
                                if (active >> lane) & 1 != 0 {
                                    let b = get_lane(w[3], lane, &ssa).as_bool();
                                    all &= b;
                                    any |= b;
                                }
                            }
                            let res = if inst.op == op::GROUP_NON_UNIFORM_ALL { all } else { any };
                            for lane in 0..LANES {
                                if (active >> lane) & 1 != 0 {
                                    out_arr[lane] = Val::Bool(res);
                                }
                            }
                            if is_bool_res && stats.bool_outcomes.len() < 4096 {
                        let (mut t, mut f) = (false, false);
                        for lane in 0..LANES {
                            if (active >> lane) & 1 != 0 {
                                if out_arr[lane].as_bool() { t = true; } else { f = true; }
                                if t && f { break; }
                            }
                        }
                        if t { stats.bool_outcomes.insert((res_id, true)); }
                        if f { stats.bool_outcomes.insert((res_id, false)); }
                    }
                    ssa.insert(res_id, out_arr);
                            continue;
                        }
                        op::GROUP_NON_UNIFORM_ALL_EQUAL => {
                            let first = active.trailing_zeros() as usize;
                            let ref_v = get_lane(w[3], first, &ssa);
                            let mut eq = true;
                            for lane in 0..LANES {
                                if (active >> lane) & 1 != 0 {
                                    if get_lane(w[3], lane, &ssa) != ref_v {
                                        eq = false;
                                        break;
                                    }
                                }
                            }
                            for lane in 0..LANES {
                                if (active >> lane) & 1 != 0 {
                                    out_arr[lane] = Val::Bool(eq);
                                }
                            }
                            if is_bool_res && stats.bool_outcomes.len() < 4096 {
                        let (mut t, mut f) = (false, false);
                        for lane in 0..LANES {
                            if (active >> lane) & 1 != 0 {
                                if out_arr[lane].as_bool() { t = true; } else { f = true; }
                                if t && f { break; }
                            }
                        }
                        if t { stats.bool_outcomes.insert((res_id, true)); }
                        if f { stats.bool_outcomes.insert((res_id, false)); }
                    }
                    ssa.insert(res_id, out_arr);
                            continue;
                        }
                        op::GROUP_NON_UNIFORM_BROADCAST => {
                            for lane in 0..LANES {
                                if (active >> lane) & 1 != 0 {
                                    let src_lane = (get_lane(w[4], lane, &ssa).as_u32() as usize) & 63;
                                    out_arr[lane] = get_lane(w[3], src_lane, &ssa);
                                }
                            }
                            if is_bool_res && stats.bool_outcomes.len() < 4096 {
                        let (mut t, mut f) = (false, false);
                        for lane in 0..LANES {
                            if (active >> lane) & 1 != 0 {
                                if out_arr[lane].as_bool() { t = true; } else { f = true; }
                                if t && f { break; }
                            }
                        }
                        if t { stats.bool_outcomes.insert((res_id, true)); }
                        if f { stats.bool_outcomes.insert((res_id, false)); }
                    }
                    ssa.insert(res_id, out_arr);
                            continue;
                        }
                        op::GROUP_NON_UNIFORM_BROADCAST_FIRST => {
                            let first = active.trailing_zeros() as usize;
                            let v = get_lane(w[3], first, &ssa);
                            for lane in 0..LANES {
                                if (active >> lane) & 1 != 0 {
                                    out_arr[lane] = v.clone();
                                }
                            }
                            if is_bool_res && stats.bool_outcomes.len() < 4096 {
                        let (mut t, mut f) = (false, false);
                        for lane in 0..LANES {
                            if (active >> lane) & 1 != 0 {
                                if out_arr[lane].as_bool() { t = true; } else { f = true; }
                                if t && f { break; }
                            }
                        }
                        if t { stats.bool_outcomes.insert((res_id, true)); }
                        if f { stats.bool_outcomes.insert((res_id, false)); }
                    }
                    ssa.insert(res_id, out_arr);
                            continue;
                        }
                        op::GROUP_NON_UNIFORM_BALLOT => {
                            let mut mask = 0u64;
                            for lane in 0..LANES {
                                if (active >> lane) & 1 != 0 && get_lane(w[3], lane, &ssa).as_bool() {
                                    mask |= 1u64 << lane;
                                }
                            }
                            let vec = Val::Vec(vec![
                                Val::U32(mask as u32),
                                Val::U32((mask >> 32) as u32),
                                Val::U32(0),
                                Val::U32(0),
                            ]);
                            for lane in 0..LANES {
                                if (active >> lane) & 1 != 0 {
                                    out_arr[lane] = vec.clone();
                                }
                            }
                            if is_bool_res && stats.bool_outcomes.len() < 4096 {
                        let (mut t, mut f) = (false, false);
                        for lane in 0..LANES {
                            if (active >> lane) & 1 != 0 {
                                if out_arr[lane].as_bool() { t = true; } else { f = true; }
                                if t && f { break; }
                            }
                        }
                        if t { stats.bool_outcomes.insert((res_id, true)); }
                        if f { stats.bool_outcomes.insert((res_id, false)); }
                    }
                    ssa.insert(res_id, out_arr);
                            continue;
                        }
                        343 => {
                            // OpGroupNonUniformBallotFindLSB
                            for lane in 0..LANES {
                                if (active >> lane) & 1 != 0 {
                                    let mask = match get_lane(w[3], lane, &ssa) {
                                        Val::Vec(vs) => {
                                            let lo = vs.first().map_or(0, Val::as_u32);
                                            let hi = vs.get(1).map_or(0, Val::as_u32);
                                            u64::from(lo) | (u64::from(hi) << 32)
                                        }
                                        v => v.as_u64(),
                                    };
                                    out_arr[lane] = Val::U32(if mask == 0 { 0 } else { mask.trailing_zeros() });
                                }
                            }
                            if is_bool_res && stats.bool_outcomes.len() < 4096 {
                        let (mut t, mut f) = (false, false);
                        for lane in 0..LANES {
                            if (active >> lane) & 1 != 0 {
                                if out_arr[lane].as_bool() { t = true; } else { f = true; }
                                if t && f { break; }
                            }
                        }
                        if t { stats.bool_outcomes.insert((res_id, true)); }
                        if f { stats.bool_outcomes.insert((res_id, false)); }
                    }
                    ssa.insert(res_id, out_arr);
                            continue;
                        }
                        op::GROUP_NON_UNIFORM_SHUFFLE => {
                            for lane in 0..LANES {
                                if (active >> lane) & 1 != 0 {
                                    let src = (get_lane(w[4], lane, &ssa).as_u32() as usize) & 63;
                                    out_arr[lane] = get_lane(w[3], src, &ssa);
                                }
                            }
                            if is_bool_res && stats.bool_outcomes.len() < 4096 {
                        let (mut t, mut f) = (false, false);
                        for lane in 0..LANES {
                            if (active >> lane) & 1 != 0 {
                                if out_arr[lane].as_bool() { t = true; } else { f = true; }
                                if t && f { break; }
                            }
                        }
                        if t { stats.bool_outcomes.insert((res_id, true)); }
                        if f { stats.bool_outcomes.insert((res_id, false)); }
                    }
                    ssa.insert(res_id, out_arr);
                            continue;
                        }
                        op::GROUP_NON_UNIFORM_SHUFFLE_XOR => {
                            for lane in 0..LANES {
                                if (active >> lane) & 1 != 0 {
                                    let mask = get_lane(w[4], lane, &ssa).as_u32() as usize;
                                    let src = (lane ^ mask) & 63;
                                    out_arr[lane] = get_lane(w[3], src, &ssa);
                                }
                            }
                            if is_bool_res && stats.bool_outcomes.len() < 4096 {
                        let (mut t, mut f) = (false, false);
                        for lane in 0..LANES {
                            if (active >> lane) & 1 != 0 {
                                if out_arr[lane].as_bool() { t = true; } else { f = true; }
                                if t && f { break; }
                            }
                        }
                        if t { stats.bool_outcomes.insert((res_id, true)); }
                        if f { stats.bool_outcomes.insert((res_id, false)); }
                    }
                    ssa.insert(res_id, out_arr);
                            continue;
                        }
                        op::GROUP_NON_UNIFORM_QUAD_BROADCAST => {
                            for lane in 0..LANES {
                                if (active >> lane) & 1 != 0 {
                                    let q = (get_lane(w[4], lane, &ssa).as_u32() as usize) & 3;
                                    let src = (lane & !3) | q;
                                    out_arr[lane] = get_lane(w[3], src, &ssa);
                                }
                            }
                            if is_bool_res && stats.bool_outcomes.len() < 4096 {
                        let (mut t, mut f) = (false, false);
                        for lane in 0..LANES {
                            if (active >> lane) & 1 != 0 {
                                if out_arr[lane].as_bool() { t = true; } else { f = true; }
                                if t && f { break; }
                            }
                        }
                        if t { stats.bool_outcomes.insert((res_id, true)); }
                        if f { stats.bool_outcomes.insert((res_id, false)); }
                    }
                    ssa.insert(res_id, out_arr);
                            continue;
                        }
                        op::GROUP_NON_UNIFORM_QUAD_SWAP => {
                            for lane in 0..LANES {
                                if (active >> lane) & 1 != 0 {
                                    let dir = get_lane(w[4], lane, &ssa).as_u32();
                                    let xor = match dir {
                                        0 => 1, // Horizontal
                                        1 => 2, // Vertical
                                        _ => 3, // Diagonal
                                    };
                                    let src = lane ^ xor;
                                    out_arr[lane] = get_lane(w[3], src, &ssa);
                                }
                            }
                            if is_bool_res && stats.bool_outcomes.len() < 4096 {
                        let (mut t, mut f) = (false, false);
                        for lane in 0..LANES {
                            if (active >> lane) & 1 != 0 {
                                if out_arr[lane].as_bool() { t = true; } else { f = true; }
                                if t && f { break; }
                            }
                        }
                        if t { stats.bool_outcomes.insert((res_id, true)); }
                        if f { stats.bool_outcomes.insert((res_id, false)); }
                    }
                    ssa.insert(res_id, out_arr);
                            continue;
                        }
                        349..=361 => {
                            // GroupNonUniform reductions/scans: [ty, id, scope, group_op, value]
                            let gop = w[3]; // 0=Reduce, 1=InclusiveScan, 2=ExclusiveScan
                            let val_id = w[4];
                            let is_float = matches!(inst.op, 350 | 355 | 358);
                            let ident_u = || -> u32 {
                                match inst.op {
                                    349 | 360 | 361 => 0,
                                    353 => i32::MAX as u32,
                                    354 | 359 => u32::MAX,
                                    356 => i32::MIN as u32,
                                    357 => 0,
                                    _ => 0,
                                }
                            };
                            let ident_f = || -> f32 {
                                match inst.op {
                                    350 => 0.0,
                                    355 => f32::INFINITY,
                                    358 => f32::NEG_INFINITY,
                                    _ => 0.0,
                                }
                            };
                            let combine_u = |a: u32, b: u32| -> u32 {
                                match inst.op {
                                    349 => a.wrapping_add(b),
                                    353 => (a as i32).min(b as i32) as u32,
                                    354 => a.min(b),
                                    356 => (a as i32).max(b as i32) as u32,
                                    357 => a.max(b),
                                    359 => a & b,
                                    360 => a | b,
                                    361 => a ^ b,
                                    _ => a,
                                }
                            };
                            let combine_f = |a: f32, b: f32| -> f32 {
                                match inst.op {
                                    350 => a + b,
                                    355 => a.min(b),
                                    358 => a.max(b),
                                    _ => a,
                                }
                            };
                            if gop == 0 || gop == 3 {
                                let cluster = if gop == 3 && w.len() > 5 {
                                    get_lane(w[5], 0, &ssa).as_u32().max(1) as usize
                                } else {
                                    LANES
                                };
                                for base in (0..LANES).step_by(cluster) {
                                    let end = (base + cluster).min(LANES);
                                    if is_float {
                                        let mut acc = ident_f();
                                        for lane in base..end {
                                            if (active >> lane) & 1 != 0 {
                                                acc = combine_f(acc, get_lane(val_id, lane, &ssa).as_f32());
                                            }
                                        }
                                        for lane in base..end {
                                            if (active >> lane) & 1 != 0 {
                                                out_arr[lane] = Val::F32(acc);
                                            }
                                        }
                                    } else {
                                        let mut acc = ident_u();
                                        for lane in base..end {
                                            if (active >> lane) & 1 != 0 {
                                                acc = combine_u(acc, get_lane(val_id, lane, &ssa).as_u32());
                                            }
                                        }
                                        for lane in base..end {
                                            if (active >> lane) & 1 != 0 {
                                                out_arr[lane] = Val::U32(acc);
                                            }
                                        }
                                    }
                                }
                            } else if is_float {
                                let mut acc = ident_f();
                                for lane in 0..LANES {
                                    if (active >> lane) & 1 != 0 {
                                        let v = get_lane(val_id, lane, &ssa).as_f32();
                                        let prev = acc;
                                        acc = combine_f(acc, v);
                                        out_arr[lane] = Val::F32(if gop == 1 { acc } else { prev });
                                    }
                                }
                            } else {
                                let mut acc = ident_u();
                                for lane in 0..LANES {
                                    if (active >> lane) & 1 != 0 {
                                        let v = get_lane(val_id, lane, &ssa).as_u32();
                                        let prev = acc;
                                        acc = combine_u(acc, v);
                                        out_arr[lane] = Val::U32(if gop == 1 { acc } else { prev });
                                    }
                                }
                            }
                            if is_bool_res && stats.bool_outcomes.len() < 4096 {
                        let (mut t, mut f) = (false, false);
                        for lane in 0..LANES {
                            if (active >> lane) & 1 != 0 {
                                if out_arr[lane].as_bool() { t = true; } else { f = true; }
                                if t && f { break; }
                            }
                        }
                        if t { stats.bool_outcomes.insert((res_id, true)); }
                        if f { stats.bool_outcomes.insert((res_id, false)); }
                    }
                    ssa.insert(res_id, out_arr);
                            continue;
                        }
                        op::DPDX | op::DPDY => {
                            let xor = if inst.op == op::DPDX { 1 } else { 2 };
                            for lane in 0..LANES {
                                if (active >> lane) & 1 != 0 {
                                    let hi = lane | xor;
                                    let lo = lane & !xor;
                                    let a = get_lane(w[2], hi, &ssa).as_f32();
                                    let b = get_lane(w[2], lo, &ssa).as_f32();
                                    out_arr[lane] = Val::F32(a - b);
                                }
                            }
                            if is_bool_res && stats.bool_outcomes.len() < 4096 {
                        let (mut t, mut f) = (false, false);
                        for lane in 0..LANES {
                            if (active >> lane) & 1 != 0 {
                                if out_arr[lane].as_bool() { t = true; } else { f = true; }
                                if t && f { break; }
                            }
                        }
                        if t { stats.bool_outcomes.insert((res_id, true)); }
                        if f { stats.bool_outcomes.insert((res_id, false)); }
                    }
                    ssa.insert(res_id, out_arr);
                            continue;
                        }
                        _ => {}
                    }

                    // Per-lane instructions
                    for lane in 0..LANES {
                        if (active >> lane) & 1 == 0 {
                            continue;
                        }
                        if let Some(a) = &mut env.audit {
                            if inst.op == op::LOAD && let Val::Ptr(Ptr::Workgroup { var, idx }) = get_lane(w[2], lane, &ssa) {
                                if !workgroup.contains_key(&(var, idx)) {
                                    return Err(format!("unpublished LDS read {var}[{idx}]"));
                                }
                                a.reads += 1;
                            }
                            if inst.op == op::IMAGE_FETCH
                                && let Val::ImageRef { slot, .. } = get_lane(w[2], lane, &ssa)
                                && let Val::Vec(c) = get_lane(w[3], lane, &ssa)
                            {
                                a.fetches.push((slot, c[0].as_u32(), c[1].as_u32()));
                            }
                        }
                        let v = eval_lane_inst(
                            &module, inst, res_ty, lane, helper_mask,
                            &ssa, &fvars, &push_data, &workgroup, &privates,
                            env, &mut stats, &get_lane, &read_builtin, &load_mem_val,
                        )?;
                        out_arr[lane] = v;
                    }
                    if is_bool_res && stats.bool_outcomes.len() < 4096 {
                        let (mut t, mut f) = (false, false);
                        for lane in 0..LANES {
                            if (active >> lane) & 1 != 0 {
                                if out_arr[lane].as_bool() { t = true; } else { f = true; }
                                if t && f { break; }
                            }
                        }
                        if t { stats.bool_outcomes.insert((res_id, true)); }
                        if f { stats.bool_outcomes.insert((res_id, false)); }
                    }
                    ssa.insert(res_id, out_arr);
                }
            }
        }

        // 3. Handle terminator & SIMT reconvergence
        match blk.merge {
            MergeKind::Selection(m) => {
                stack.push(Frame::Selection { merge: m, pending: Vec::new(), converged: 0 });
            }
            MergeKind::Loop { merge, cont } => {
                let already_top = matches!(stack.last(), Some(Frame::Loop { header, .. }) if *header == blk_id);
                if !already_top {
                    stack.push(Frame::Loop {
                        header: blk_id,
                        merge,
                        cont,
                        break_mask: 0,
                        cont_mask: 0,
                        iters: 0,
                    });
                }
            }
            MergeKind::None => {}
        }

        let mut edges: Vec<(u32, u64)> = Vec::new();
        match blk.term.op {
            op::BRANCH => {
                edges.push((blk.term.words[0], active));
            }
            op::BRANCH_CONDITIONAL => {
                let cond_id = blk.term.words[0];
                let t_blk = blk.term.words[1];
                let f_blk = blk.term.words[2];
                let mut t_mask = 0u64;
                let mut f_mask = 0u64;
                for lane in 0..LANES {
                    if (active >> lane) & 1 != 0 {
                        if get_lane(cond_id, lane, &ssa).as_bool() {
                            t_mask |= 1u64 << lane;
                        } else {
                            f_mask |= 1u64 << lane;
                        }
                    }
                }
                if f_mask != 0 { edges.push((f_blk, f_mask)); }
                if t_mask != 0 { edges.push((t_blk, t_mask)); }
            }
            op::SWITCH => {
                let sel_id = blk.term.words[0];
                let def_blk = blk.term.words[1];
                let mut by_target: BTreeMap<u32, u64> = BTreeMap::new();
                for lane in 0..LANES {
                    if (active >> lane) & 1 != 0 {
                        let s = get_lane(sel_id, lane, &ssa).as_u32();
                        let mut tgt = def_blk;
                        for pair in blk.term.words[2..].chunks_exact(2) {
                            if pair[0] == s {
                                tgt = pair[1];
                                break;
                            }
                        }
                        *by_target.entry(tgt).or_insert(0) |= 1u64 << lane;
                    }
                }
                for (t, m) in by_target {
                    edges.push((t, m));
                }
            }
            op::KILL => {
                killed_mask |= active;
            }
            op::RETURN | op::UNREACHABLE => {}
            _ => {}
        }

        // Record predecessor block for every lane taking an outgoing edge
        for &(_tgt, mask) in &edges {
            for lane in 0..LANES {
                if (mask >> lane) & 1 != 0 {
                    prev_block[lane] = blk_id;
                }
            }
        }

        // Route edges into enclosing frames or immediate continuation
        let mut immediate: Option<(u32, u64)> = None;
        for (tgt, mask) in edges {
            if mask == 0 { continue; }
            if route_edge(&mut stack, tgt, mask) {
                continue;
            }
            if immediate.is_none() {
                immediate = Some((tgt, mask));
            } else {
                // Push secondary target onto innermost selection if any
                if let Some(Frame::Selection { pending, .. }) = stack.last_mut() {
                    pending.push((tgt, mask));
                } else {
                    // Fallback synthetic frame
                    stack.push(Frame::Selection { merge: 0, pending: vec![(tgt, mask)], converged: 0 });
                }
            }
        }

        if let Some(next) = immediate {
            cur_opt = Some(next);
            continue;
        }

        // Unwind stack to find next reconvergence / pending arm / loop continue / loop break
        loop {
            match stack.last_mut() {
                None => break 'main,
                Some(Frame::Selection { pending, .. }) if !pending.is_empty() => {
                    cur_opt = pending.pop();
                    break;
                }
                Some(Frame::Selection { .. }) => {
                    let Some(Frame::Selection { merge, converged, .. }) = stack.pop() else { unreachable!() };
                    if converged != 0 && merge != 0 {
                        if !route_edge(&mut stack, merge, converged) {
                            cur_opt = Some((merge, converged));
                            break;
                        }
                    }
                }
                Some(Frame::Loop { cont, cont_mask, iters, .. }) if *cont_mask != 0 => {
                    let m = *cont_mask;
                    *cont_mask = 0;
                    *iters += 1;
                    if *iters > 256 {
                        // Safety bound against unbounded synthetic loop
                        stats.hit_step_limit = true;
                        continue;
                    }
                    cur_opt = Some((*cont, m));
                    break;
                }
                Some(Frame::Loop { .. }) => {
                    let Some(Frame::Loop { merge, break_mask, .. }) = stack.pop() else { unreachable!() };
                    if break_mask != 0 {
                        if !route_edge(&mut stack, merge, break_mask) {
                            cur_opt = Some((merge, break_mask));
                            break;
                        }
                    }
                }
            }
        }
    }

    if !pending.is_empty() {
        return Err("unpublished workgroup writes".into());
    }
    if let Some(a) = &mut env.audit {
        for &id in &a.capture {
            let values = ssa.get(&id).ok_or_else(|| format!("missing SSA %{id}"))?;
            a.values.insert(id, std::array::from_fn(|lane| values[lane].as_u32()));
        }
    }

    // Collect only modified memory bytes for clean, fast diffing (only scan dirty overlay pages!)
    let mut modified_mem = BTreeMap::new();
    for (&page_idx, page) in &env.pages {
        let orig = initial_pages
            .get(&page_idx)
            .or_else(|| env.base_pages.get(&page_idx));
        for off in 0..4096usize {
            let old_b = orig.map_or(0, |p| p[off]);
            if page[off] != old_b {
                modified_mem.insert((page_idx << 12) + off as u64, page[off]);
            }
        }
    }
    stats.total_blocks = module.block_order.len();
    stats.all_block_ids = module.block_order.clone();
    stats.visited_blocks = visited.into_iter().collect();
    stats.unique_blocks = stats.visited_blocks.len();

    Ok((
        VmResult {
            modified_mem,
            usage: env.usage.clone(),
            img_writes: env.img_writes.clone(),
            outputs,
            killed_mask,
        },
        stats,
    ))
}

fn route_edge(stack: &mut [Frame], tgt: u32, mask: u64) -> bool {
    for frame in stack.iter_mut().rev() {
        match frame {
            Frame::Selection { merge, converged, .. } => {
                if *merge == tgt {
                    *converged |= mask;
                    return true;
                }
            }
            Frame::Loop { merge, cont, break_mask, cont_mask, .. } => {
                if *merge == tgt {
                    *break_mask |= mask;
                    return true;
                }
                if *cont == tgt {
                    *cont_mask |= mask;
                    return true;
                }
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn eval_lane_inst(
    module: &SpvModule,
    inst: &SpvInst,
    res_ty: u32,
    lane: usize,
    helper_mask: u64,
    ssa: &HashMap<u32, [Val; LANES]>,
    fvars: &HashMap<u32, [Val; LANES]>,
    push_data: &[u32],
    workgroup: &HashMap<(u32, u32), Val>,
    privates: &HashMap<(u32, u32), [Val; LANES]>,
    env: &mut VmEnv,
    stats: &mut VmStats,
    get_lane: &impl Fn(u32, usize, &HashMap<u32, [Val; LANES]>) -> Val,
    read_builtin: &impl Fn(u32, usize, u64, &VmEnv) -> Val,
    load_mem_val: &impl Fn(&VmEnv, u64, u64, Option<u64>, u32) -> Val,
) -> Result<Val, String> {
    let w = &inst.words;
    let g = |idx: usize| get_lane(w[idx], lane, ssa);
    let is_helper = (helper_mask >> lane) & 1 != 0;

    let res = match inst.op {
        op::ACCESS_CHAIN => {
            let Val::Ptr(base) = g(2) else { return Ok(Val::Ptr(Ptr::Null)); };
            let idxs: Vec<u32> = w[3..].iter().map(|&id| get_lane(id, lane, ssa).as_u32()).collect();
            let pointee_ty = match module.types.get(&res_ty) {
                Some(SpvType::Pointer { pointee, .. }) => *pointee,
                _ => 0,
            };
            let ptr = match base {
                Ptr::FuncVar { var, .. } => Ptr::FuncVar { var, elem_idx: idxs.last().copied() },
                Ptr::Input { var, .. } => Ptr::Input { var, comp: idxs.last().copied() },
                Ptr::Output { var, .. } => Ptr::Output { var, comp: idxs.last().copied() },
                Ptr::Push(_) => Ptr::Push(*idxs.last().unwrap_or(&0)),
                Ptr::Records(_) => Ptr::Records(*idxs.last().unwrap_or(&0)),
                Ptr::Usage(_) => Ptr::Usage(*idxs.last().unwrap_or(&0)),
                Ptr::Psb { addr, elem_ty } => {
                    // Struct { RuntimeArray(elem) } -> indices [0, idx] or [field]
                    let mut cur_addr = addr;
                    let mut cur_ty = elem_ty;
                    for &idx in &idxs {
                        match module.types.get(&cur_ty) {
                            Some(SpvType::Struct { fields, offsets }) => {
                                cur_addr = cur_addr.wrapping_add(u64::from(*offsets.get(idx as usize).unwrap_or(&0)));
                                cur_ty = *fields.get(idx as usize).unwrap_or(&cur_ty);
                            }
                            Some(SpvType::RuntimeArray { elem, stride }) => {
                                let st = if *stride != 0 { *stride } else { 4 };
                                cur_addr = cur_addr.wrapping_add(u64::from(idx) * u64::from(st));
                                cur_ty = *elem;
                            }
                            _ => {}
                        }
                    }
                    Ptr::Psb { addr: cur_addr, elem_ty: pointee_ty }
                }
                Ptr::Set1 { elem_ty, .. } => {
                    // RuntimeArray(Block { RuntimeArray(elem) }) -> indices [slot, 0, elem_idx]
                    let slot = *idxs.first().unwrap_or(&0);
                    let elem_idx = *idxs.get(2).unwrap_or(&0);
                    // Determine exact ArrayStride from Block's RuntimeArray member!
                    let mut stride = 4u32;
                    if let Some(SpvType::RuntimeArray { elem: blk_ty, .. }) = module.types.get(&elem_ty) {
                        if let Some(SpvType::Struct { fields, .. }) = module.types.get(blk_ty) {
                            if let Some(&arr_ty) = fields.first() {
                                if let Some(&s) = module.array_strides.get(&arr_ty) {
                                    stride = s;
                                } else if let Some(SpvType::RuntimeArray { stride: s, .. }) = module.types.get(&arr_ty) {
                                    if *s != 0 { stride = *s; }
                                }
                            }
                        }
                    }
                    let byte_off = elem_idx.saturating_mul(stride);
                    Ptr::Set1 { slot, byte_off, elem_ty: pointee_ty }
                }
                Ptr::Image { binding, .. } => Ptr::Image { binding, slot: *idxs.first().unwrap_or(&0) },
                Ptr::Sampler(_) => Ptr::Sampler(*idxs.first().unwrap_or(&0)),
                Ptr::Workgroup { var, .. } => Ptr::Workgroup { var, idx: *idxs.last().unwrap_or(&0) },
                Ptr::Private { var, .. } => Ptr::Private { var, idx: *idxs.last().unwrap_or(&0) },
                Ptr::Null => Ptr::Null,
            };
            Val::Ptr(ptr)
        }
        op::ARRAY_LENGTH => {
            // Only used on BINDING_USAGE (or records)
            let Val::Ptr(p) = g(2) else { return Ok(Val::U32(0)); };
            match p {
                Ptr::Usage(_) => Val::U32(env.usage.len() as u32),
                Ptr::Records(_) => Val::U32(SLOT_COUNT * 8 + 1024),
                _ => Val::U32(0),
            }
        }
        op::CONVERT_U_TO_PTR => {
            let addr = g(2).as_u64();
            let pointee = match module.types.get(&res_ty) {
                Some(SpvType::Pointer { pointee, .. }) => *pointee,
                _ => 0,
            };
            Val::Ptr(Ptr::Psb { addr, elem_ty: pointee })
        }
        op::LOAD => {
            let Val::Ptr(p) = g(2) else { return Ok(default_val(&module.types, res_ty)); };
            match p {
                Ptr::FuncVar { var, elem_idx } => {
                    let base_v = fvars
                        .get(&var)
                        .map_or_else(|| default_val(&module.types, res_ty), |arr| arr[lane].clone());
                    if let Some(idx) = elem_idx {
                        match base_v {
                            Val::Vec(v) => v.get(idx as usize).cloned().unwrap_or_else(|| default_val(&module.types, res_ty)),
                            other => other,
                        }
                    } else {
                        base_v
                    }
                }
                Ptr::Input { var, comp } => {
                    if let Some(gv) = module.globals.get(&var) {
                        if let Some(bi) = gv.builtin {
                            let v = read_builtin(bi, lane, helper_mask, env);
                            if let Some(c) = comp {
                                match v {
                                    Val::Vec(vs) => vs.get(c as usize).cloned().unwrap_or(Val::U32(0)),
                                    other => other,
                                }
                            } else {
                                v
                            }
                        } else if let Some(loc) = gv.location {
                            match module.types.get(&res_ty) {
                                Some(SpvType::Vector { elem, count }) => {
                                    let mut vs = Vec::with_capacity(*count as usize);
                                    for c in 0..*count {
                                        let bits = env.inputs.get(&(loc, c)).map_or(0, |a| a[lane]);
                                        vs.push(match module.types.get(elem) {
                                            Some(SpvType::Float(32)) => Val::F32(f32::from_bits(bits)),
                                            _ => Val::U32(bits),
                                        });
                                    }
                                    Val::Vec(vs)
                                }
                                Some(SpvType::Float(32)) => {
                                    let c = comp.or(gv.component).unwrap_or(0);
                                    let bits = env.inputs.get(&(loc, c)).map_or(0, |a| a[lane]);
                                    Val::F32(f32::from_bits(bits))
                                }
                                _ => {
                                    let c = comp.or(gv.component).unwrap_or(0);
                                    let bits = env.inputs.get(&(loc, c)).map_or(0, |a| a[lane]);
                                    Val::U32(bits)
                                }
                            }
                        } else {
                            default_val(&module.types, res_ty)
                        }
                    } else {
                        default_val(&module.types, res_ty)
                    }
                }
                Ptr::Push(idx) => Val::U32(*push_data.get(idx as usize).unwrap_or(&0)),
                Ptr::Records(idx) => Val::U32(env.read_record_dword(idx)),
                Ptr::Usage(idx) => Val::U32(*env.usage.get(idx as usize).unwrap_or(&0)),
                Ptr::Psb { addr, elem_ty } => {
                    stats.psb_loads += 1;
                    let ty = if elem_ty != 0 { elem_ty } else { res_ty };
                    if addr != 0 && stats.read_addrs.len() < 512 {
                        let dwords = match module.types.get(&ty) {
                            Some(SpvType::Vector { count, .. }) => (*count).min(4),
                            _ => 1,
                        };
                        for k in 0..dwords {
                            stats.read_addrs.insert((addr & !3) + u64::from(k) * 4);
                        }
                    }
                    load_mem_val(env, addr, 0, None, ty)
                }
                Ptr::Set1 { slot, byte_off, elem_ty } => {
                    stats.set1_loads += 1;
                    let (base, size) = env.set1_region(slot);
                    let ty = if elem_ty != 0 { elem_ty } else { res_ty };
                    if base != 0 && u64::from(byte_off) < u64::from(size) && stats.read_addrs.len() < 512 {
                        let dwords = match module.types.get(&ty) {
                            Some(SpvType::Vector { count, .. }) => (*count).min(4),
                            _ => 1,
                        };
                        for k in 0..dwords {
                            let off = u64::from(byte_off) + u64::from(k) * 4;
                            if off < u64::from(size) {
                                stats.read_addrs.insert((base + off) & !3);
                            }
                        }
                    }
                    load_mem_val(env, base, u64::from(byte_off), Some(u64::from(size)), ty)
                }
                Ptr::Image { binding, slot } => Val::ImageRef { binding, slot },
                Ptr::Sampler(slot) => Val::SamplerRef(slot),
                Ptr::Workgroup { var, idx } => {
                    workgroup.get(&(var, idx)).cloned().unwrap_or_else(|| default_val(&module.types, res_ty))
                }
                Ptr::Private { var, idx } => {
                    privates
                        .get(&(var, idx))
                        .map_or_else(|| default_val(&module.types, res_ty), |a| a[lane].clone())
                }
                _ => default_val(&module.types, res_ty),
            }
        }
        op::COMPOSITE_CONSTRUCT => {
            let elems: Vec<Val> = w[2..].iter().map(|&id| get_lane(id, lane, ssa)).collect();
            match module.types.get(&res_ty) {
                Some(SpvType::Struct { .. }) => Val::Struct(elems),
                _ => Val::Vec(elems),
            }
        }
        op::COMPOSITE_EXTRACT => {
            let mut cur = g(2);
            for &idx in &w[3..] {
                cur = match cur {
                    Val::Vec(v) | Val::Struct(v) => v.get(idx as usize).cloned().unwrap_or(Val::U32(0)),
                    other => other,
                };
            }
            cur
        }
        op::SAMPLED_IMAGE => {
            let (img_binding, img_slot) = match g(2) {
                Val::ImageRef { binding, slot } => (binding, slot),
                _ => (0, 0),
            };
            let sampler_slot = match g(3) {
                Val::SamplerRef(s) => s,
                _ => 0,
            };
            Val::SampledImage { img_binding, img_slot, sampler_slot }
        }
        op::IMAGE => {
            match g(2) {
                Val::SampledImage { img_binding, img_slot, .. } => {
                    Val::ImageRef { binding: img_binding, slot: img_slot }
                }
                other => other,
            }
        }
        op::IMAGE_SAMPLE_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_EXPLICIT_LOD
        | op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        | op::IMAGE_FETCH
        | op::IMAGE_GATHER
        | op::IMAGE_DREF_GATHER
        | op::IMAGE_READ => {
            stats.img_ops += 1;
            let (slot, sampler) = match g(2) {
                Val::SampledImage { img_slot, sampler_slot, .. } => (img_slot, sampler_slot),
                Val::ImageRef { slot, .. } => (slot, 0),
                _ => (0, 0),
            };
            if stats.read_img_slots.len() < 128 {
                stats.read_img_slots.insert(slot);
            }
            let mut key_words = Vec::new();
            let push_val = |v: Val, out: &mut Vec<u32>| match v {
                Val::Vec(vs) => out.extend(vs.into_iter().map(|x| x.as_u32())),
                x => out.push(x.as_u32()),
            };
            // Coord is always w[3] (SSA ID)
            if w.len() > 3 {
                push_val(get_lane(w[3], lane, ssa), &mut key_words);
            }
            // Dref / Gather component is w[4] (SSA ID) for DREF/GATHER ops;
            // ImageOperands bitmask is a LITERAL (not SSA ID) at op_idx!
            let op_idx = match inst.op {
                op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD
                | op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                | op::IMAGE_GATHER
                | op::IMAGE_DREF_GATHER => {
                    if w.len() > 4 {
                        push_val(get_lane(w[4], lane, ssa), &mut key_words);
                    }
                    5
                }
                _ => 4,
            };
            if w.len() > op_idx {
                key_words.push(w[op_idx]); // literal ImageOperands mask
                for &arg_id in &w[op_idx + 1..] {
                    push_val(get_lane(arg_id, lane, ssa), &mut key_words);
                }
            }
            let raw_tex: [u32; 4] = if let Some(lane_arr) = env.img_lane_overrides.get(&slot) {
                lane_arr[lane]
            } else if let Some(&ov) = env.img_overrides.get(&slot) {
                if env.img_mode == 2 && (lane & 1) == 0 {
                    [0, 0, 0, 0]
                } else if env.img_mode == 2 {
                    [ov[0] ^ ((lane as u32) & 7), ov[1], ov[2], ov[3]]
                } else {
                    ov
                }
            } else {
                let tex = hash_texel(u64::from(inst.op) ^ env.img_salt, slot, sampler, &key_words);
                match env.img_mode {
                    1 => [
                        (tex[0].to_bits() & 0x0F) | 1,
                        (tex[1].to_bits() & 0x0F) | 1,
                        (tex[2].to_bits() & 0x0F) | 1,
                        (tex[3].to_bits() & 0x0F) | 1,
                    ],
                    2 => {
                        if (lane & 1) == 0 {
                            [0, 0, 0, 0]
                        } else {
                            [
                                (tex[0].to_bits() & 0x1F) | 1,
                                tex[1].to_bits(),
                                tex[2].to_bits(),
                                tex[3].to_bits(),
                            ]
                        }
                    }
                    _ => [
                        tex[0].to_bits(),
                        tex[1].to_bits(),
                        tex[2].to_bits(),
                        tex[3].to_bits(),
                    ],
                }
            };
            match module.types.get(&res_ty) {
                Some(SpvType::Float(32)) => Val::F32(f32::from_bits(raw_tex[0])),
                Some(SpvType::Int { width: 32, .. }) => {
                    let raw = raw_tex[0];
                    Val::U32(if env.helper_mask == 0xDEAD && env.img_mode == 0 && !env.img_overrides.contains_key(&slot) {
                        (raw & 0x07) | 1
                    } else {
                        raw
                    })
                }
                Some(SpvType::Vector { elem, count }) => {
                    let is_f = matches!(module.types.get(elem), Some(SpvType::Float(32)));
                    Val::Vec((0..*count as usize).map(|k| {
                        let raw = raw_tex[k.min(3)];
                        if is_f {
                            Val::F32(f32::from_bits(raw))
                        } else if env.helper_mask == 0xDEAD && env.img_mode == 0 && !env.img_overrides.contains_key(&slot) {
                            Val::U32((raw & 0x07) | 1)
                        } else {
                            Val::U32(raw)
                        }
                    }).collect())
                }
                _ => Val::Vec(raw_tex.into_iter().map(|b| Val::F32(f32::from_bits(b))).collect()),
            }
        }
        op::IMAGE_QUERY_SIZE_LOD | op::IMAGE_QUERY_SIZE => {
            let dim_v = 256u32;
            match module.types.get(&res_ty) {
                Some(SpvType::Vector { count, .. }) => Val::Vec(vec![Val::U32(dim_v); *count as usize]),
                _ => Val::U32(dim_v),
            }
        }
        op::IMAGE_QUERY_LEVELS => Val::U32(8),
        op::IMAGE_QUERY_LOD => Val::Vec(vec![Val::F32(1.0), Val::F32(1.0)]),
        op::CONVERT_F_TO_U => {
            let f = g(2).as_f32();
            // Polaris hardware v_cvt_u32_f32 saturates to [0, u32::MAX] and maps NaN -> 0
            let u = if f.is_nan() || f <= 0.0 {
                0u32
            } else if f >= 4_294_967_296.0 {
                u32::MAX
            } else {
                f as u32
            };
            Val::U32(u)
        }
        op::CONVERT_F_TO_S => {
            let f = g(2).as_f32();
            // Polaris hardware v_cvt_i32_f32 saturates to [i32::MIN, i32::MAX] and maps NaN -> 0
            let s = if f.is_nan() {
                0i32
            } else if f <= -2_147_483_648.0 {
                i32::MIN
            } else if f >= 2_147_483_648.0 {
                i32::MAX
            } else {
                f as i32
            };
            Val::U32(s as u32)
        }
        op::CONVERT_S_TO_F => Val::F32((g(2).as_u32() as i32) as f32),
        op::CONVERT_U_TO_F => Val::F32(g(2).as_u32() as f32),
        op::U_CONVERT => {
            let x = g(2).as_u64();
            match module.types.get(&res_ty) {
                Some(SpvType::Int { width: 8, .. }) => Val::U8(x as u8),
                Some(SpvType::Int { width: 16, .. }) => Val::U16(x as u16),
                Some(SpvType::Int { width: 32, .. }) => Val::U32(x as u32),
                Some(SpvType::Int { width: 64, .. }) => Val::U64(x),
                _ => Val::U32(x as u32),
            }
        }
        op::S_CONVERT => {
            let x = match g(2) {
                Val::U8(v) => i64::from(v as i8),
                Val::U16(v) => i64::from(v as i16),
                Val::U32(v) => i64::from(v as i32),
                Val::U64(v) => v as i64,
                o => i64::from(o.as_u32() as i32),
            };
            match module.types.get(&res_ty) {
                Some(SpvType::Int { width: 8, .. }) => Val::U8(x as u8),
                Some(SpvType::Int { width: 16, .. }) => Val::U16(x as u16),
                Some(SpvType::Int { width: 32, .. }) => Val::U32(x as u32),
                Some(SpvType::Int { width: 64, .. }) => Val::U64(x as u64),
                _ => Val::U32(x as u32),
            }
        }
        op::BITCAST => {
            let x = g(2);
            match module.types.get(&res_ty) {
                Some(SpvType::Float(32)) => Val::F32(f32::from_bits(x.as_u32())),
                Some(SpvType::Int { width: 32, .. }) => Val::U32(x.as_u32()),
                Some(SpvType::Int { width: 64, .. }) => match x {
                    Val::Vec(vs) if vs.len() >= 2 => {
                        Val::U64(u64::from(vs[0].as_u32()) | (u64::from(vs[1].as_u32()) << 32))
                    }
                    other => Val::U64(other.as_u64()),
                },
                Some(SpvType::Vector { elem, count: 2 }) => {
                    let v = x.as_u64();
                    let lo = v as u32;
                    let hi = (v >> 32) as u32;
                    if matches!(module.types.get(elem), Some(SpvType::Float(32))) {
                        Val::Vec(vec![Val::F32(f32::from_bits(lo)), Val::F32(f32::from_bits(hi))])
                    } else {
                        Val::Vec(vec![Val::U32(lo), Val::U32(hi)])
                    }
                }
                _ => x,
            }
        }
        op::S_NEGATE => Val::U32(0u32.wrapping_sub(g(2).as_u32())),
        op::F_NEGATE => Val::F32(f32::from_bits(g(2).as_f32().to_bits() ^ 0x8000_0000)),
        op::I_ADD => match module.types.get(&res_ty) {
            Some(SpvType::Int { width: 64, .. }) => Val::U64(g(2).as_u64().wrapping_add(g(3).as_u64())),
            _ => Val::U32(g(2).as_u32().wrapping_add(g(3).as_u32())),
        },
        op::I_SUB => match module.types.get(&res_ty) {
            Some(SpvType::Int { width: 64, .. }) => Val::U64(g(2).as_u64().wrapping_sub(g(3).as_u64())),
            _ => Val::U32(g(2).as_u32().wrapping_sub(g(3).as_u32())),
        },
        op::I_MUL => match module.types.get(&res_ty) {
            Some(SpvType::Int { width: 64, .. }) => Val::U64(g(2).as_u64().wrapping_mul(g(3).as_u64())),
            _ => Val::U32(g(2).as_u32().wrapping_mul(g(3).as_u32())),
        },
        op::U_DIV => {
            let (a, b) = (g(2).as_u32(), g(3).as_u32());
            Val::U32(if b == 0 { u32::MAX } else { a / b })
        }
        op::S_DIV => {
            let (a, b) = (g(2).as_u32() as i32, g(3).as_u32() as i32);
            Val::U32(if b == 0 { -1 } else { a.wrapping_div(b) } as u32)
        }
        op::U_MOD => {
            let (a, b) = (g(2).as_u32(), g(3).as_u32());
            Val::U32(if b == 0 { 0 } else { a % b })
        }
        op::F_ADD => Val::F32(g(2).as_f32() + g(3).as_f32()),
        op::F_SUB => Val::F32(g(2).as_f32() - g(3).as_f32()),
        op::F_MUL => Val::F32(g(2).as_f32() * g(3).as_f32()),
        op::F_DIV => Val::F32(g(2).as_f32() / g(3).as_f32()),
        op::I_ADD_CARRY => {
            let (sum, carry) = g(2).as_u32().overflowing_add(g(3).as_u32());
            Val::Struct(vec![Val::U32(sum), Val::U32(u32::from(carry))])
        }
        op::I_SUB_BORROW => {
            let (diff, borrow) = g(2).as_u32().overflowing_sub(g(3).as_u32());
            Val::Struct(vec![Val::U32(diff), Val::U32(u32::from(borrow))])
        }
        op::U_MUL_EXTENDED => {
            let p = u64::from(g(2).as_u32()) * u64::from(g(3).as_u32());
            Val::Struct(vec![Val::U32(p as u32), Val::U32((p >> 32) as u32)])
        }
        op::S_MUL_EXTENDED => {
            let p = i64::from(g(2).as_u32() as i32) * i64::from(g(3).as_u32() as i32);
            Val::Struct(vec![Val::U32(p as u32), Val::U32(((p as u64) >> 32) as u32)])
        }
        op::IS_NAN => Val::Bool(g(2).as_f32().is_nan()),
        op::IS_INF => Val::Bool(g(2).as_f32().is_infinite()),
        op::LOGICAL_EQUAL => Val::Bool(g(2).as_bool() == g(3).as_bool()),
        op::LOGICAL_NOT_EQUAL => Val::Bool(g(2).as_bool() != g(3).as_bool()),
        op::LOGICAL_OR => Val::Bool(g(2).as_bool() || g(3).as_bool()),
        op::LOGICAL_AND => Val::Bool(g(2).as_bool() && g(3).as_bool()),
        op::LOGICAL_NOT => Val::Bool(!g(2).as_bool()),
        op::SELECT => if g(2).as_bool() { g(3) } else { g(4) },
        op::I_EQUAL => Val::Bool(g(2).as_u64() == g(3).as_u64()),
        op::I_NOT_EQUAL => Val::Bool(g(2).as_u64() != g(3).as_u64()),
        op::U_GREATER_THAN => Val::Bool(g(2).as_u64() > g(3).as_u64()),
        op::U_GREATER_THAN_EQUAL => Val::Bool(g(2).as_u64() >= g(3).as_u64()),
        op::U_LESS_THAN => Val::Bool(g(2).as_u64() < g(3).as_u64()),
        op::U_LESS_THAN_EQUAL => Val::Bool(g(2).as_u64() <= g(3).as_u64()),
        op::S_GREATER_THAN => Val::Bool((g(2).as_u32() as i32) > (g(3).as_u32() as i32)),
        op::S_GREATER_THAN_EQUAL => Val::Bool((g(2).as_u32() as i32) >= (g(3).as_u32() as i32)),
        op::S_LESS_THAN => Val::Bool((g(2).as_u32() as i32) < (g(3).as_u32() as i32)),
        op::S_LESS_THAN_EQUAL => Val::Bool((g(2).as_u32() as i32) <= (g(3).as_u32() as i32)),
        op::F_ORD_EQUAL => { let (a, b) = (g(2).as_f32(), g(3).as_f32()); Val::Bool(a == b) }
        op::F_UNORD_EQUAL => { let (a, b) = (g(2).as_f32(), g(3).as_f32()); Val::Bool(a.is_nan() || b.is_nan() || a == b) }
        op::F_ORD_NOT_EQUAL => { let (a, b) = (g(2).as_f32(), g(3).as_f32()); Val::Bool(!a.is_nan() && !b.is_nan() && a != b) }
        op::F_UNORD_NOT_EQUAL => { let (a, b) = (g(2).as_f32(), g(3).as_f32()); Val::Bool(a != b) }
        op::F_ORD_LESS_THAN => { let (a, b) = (g(2).as_f32(), g(3).as_f32()); Val::Bool(a < b) }
        op::F_UNORD_LESS_THAN => { let (a, b) = (g(2).as_f32(), g(3).as_f32()); Val::Bool(!(a >= b)) }
        op::F_ORD_GREATER_THAN => { let (a, b) = (g(2).as_f32(), g(3).as_f32()); Val::Bool(a > b) }
        op::F_UNORD_GREATER_THAN => { let (a, b) = (g(2).as_f32(), g(3).as_f32()); Val::Bool(!(a <= b)) }
        op::F_ORD_LESS_THAN_EQUAL => { let (a, b) = (g(2).as_f32(), g(3).as_f32()); Val::Bool(a <= b) }
        op::F_UNORD_LESS_THAN_EQUAL => { let (a, b) = (g(2).as_f32(), g(3).as_f32()); Val::Bool(!(a > b)) }
        op::F_ORD_GREATER_THAN_EQUAL => { let (a, b) = (g(2).as_f32(), g(3).as_f32()); Val::Bool(a >= b) }
        op::F_UNORD_GREATER_THAN_EQUAL => { let (a, b) = (g(2).as_f32(), g(3).as_f32()); Val::Bool(!(a < b)) }
        op::SHIFT_RIGHT_LOGICAL => match module.types.get(&res_ty) {
            Some(SpvType::Int { width: 64, .. }) => Val::U64(g(2).as_u64() >> (g(3).as_u32() & 63)),
            _ => Val::U32(g(2).as_u32() >> (g(3).as_u32() & 31)),
        },
        op::SHIFT_RIGHT_ARITHMETIC => {
            Val::U32(((g(2).as_u32() as i32) >> (g(3).as_u32() & 31)) as u32)
        }
        op::SHIFT_LEFT_LOGICAL => match module.types.get(&res_ty) {
            Some(SpvType::Int { width: 64, .. }) => Val::U64(g(2).as_u64() << (g(3).as_u32() & 63)),
            _ => Val::U32(g(2).as_u32() << (g(3).as_u32() & 31)),
        },
        op::BITWISE_OR => match module.types.get(&res_ty) {
            Some(SpvType::Int { width: 64, .. }) => Val::U64(g(2).as_u64() | g(3).as_u64()),
            _ => Val::U32(g(2).as_u32() | g(3).as_u32()),
        },
        op::BITWISE_XOR => match module.types.get(&res_ty) {
            Some(SpvType::Int { width: 64, .. }) => Val::U64(g(2).as_u64() ^ g(3).as_u64()),
            _ => Val::U32(g(2).as_u32() ^ g(3).as_u32()),
        },
        op::BITWISE_AND => match module.types.get(&res_ty) {
            Some(SpvType::Int { width: 64, .. }) => Val::U64(g(2).as_u64() & g(3).as_u64()),
            _ => Val::U32(g(2).as_u32() & g(3).as_u32()),
        },
        op::NOT => Val::U32(!g(2).as_u32()),
        op::BIT_FIELD_INSERT => {
            let (base, ins, off, cnt) = (g(2).as_u32(), g(3).as_u32(), g(4).as_u32(), g(5).as_u32());
            if cnt == 0 || off >= 32 {
                Val::U32(base)
            } else if cnt >= 32 {
                Val::U32(ins)
            } else {
                let mask = ((1u32 << cnt) - 1) << off;
                Val::U32((base & !mask) | ((ins << off) & mask))
            }
        }
        op::BIT_FIELD_U_EXTRACT => {
            let (base, off, cnt) = (g(2).as_u32(), g(3).as_u32(), g(4).as_u32());
            if cnt == 0 || off >= 32 {
                Val::U32(0)
            } else if off + cnt >= 32 {
                Val::U32(base >> off)
            } else {
                Val::U32((base >> off) & ((1u32 << cnt) - 1))
            }
        }
        op::BIT_FIELD_S_EXTRACT => {
            let (base, off, cnt) = (g(2).as_u32(), g(3).as_u32(), g(4).as_u32());
            if cnt == 0 || off >= 32 {
                Val::U32(0)
            } else {
                let shift_l = 32u32.saturating_sub(off + cnt);
                let shift_r = 32u32.saturating_sub(cnt);
                Val::U32((((base << shift_l) as i32) >> shift_r) as u32)
            }
        }
        op::BIT_REVERSE => Val::U32(g(2).as_u32().reverse_bits()),
        op::BIT_COUNT => Val::U32(g(2).as_u32().count_ones()),
        op::ATOMIC_EXCHANGE
        | op::ATOMIC_COMPARE_EXCHANGE
        | op::ATOMIC_I_ADD
        | op::ATOMIC_I_SUB
        | op::ATOMIC_S_MIN
        | op::ATOMIC_U_MIN
        | op::ATOMIC_S_MAX
        | op::ATOMIC_U_MAX
        | op::ATOMIC_AND
        | op::ATOMIC_OR
        | op::ATOMIC_XOR => {
            let Val::Ptr(p) = g(2) else { return Ok(Val::U32(0)); };
            if is_helper {
                return Ok(Val::U32(0));
            }
            let val_arg = if inst.op == op::ATOMIC_COMPARE_EXCHANGE { g(6).as_u32() } else { g(5).as_u32() };
            let cmp_arg = if inst.op == op::ATOMIC_COMPARE_EXCHANGE { g(7).as_u32() } else { 0 };
            let apply = |old: u32| -> u32 {
                match inst.op {
                    op::ATOMIC_EXCHANGE => val_arg,
                    op::ATOMIC_COMPARE_EXCHANGE => if old == cmp_arg { val_arg } else { old },
                    op::ATOMIC_I_ADD => old.wrapping_add(val_arg),
                    op::ATOMIC_I_SUB => old.wrapping_sub(val_arg),
                    op::ATOMIC_S_MIN => (old as i32).min(val_arg as i32) as u32,
                    op::ATOMIC_U_MIN => old.min(val_arg),
                    op::ATOMIC_S_MAX => (old as i32).max(val_arg as i32) as u32,
                    op::ATOMIC_U_MAX => old.max(val_arg),
                    op::ATOMIC_AND => old & val_arg,
                    op::ATOMIC_OR => old | val_arg,
                    op::ATOMIC_XOR => old ^ val_arg,
                    _ => old,
                }
            };
            match p {
                Ptr::Usage(idx) => {
                    stats.usage_atomics += 1;
                    if let Some(slot) = env.usage.get_mut(idx as usize) {
                        let old = *slot;
                        *slot = apply(old);
                        Val::U32(old)
                    } else {
                        Val::U32(0)
                    }
                }
                Ptr::Psb { addr, .. } => {
                    stats.psb_atomics += 1;
                    if addr == 0 {
                        Val::U32(0)
                    } else {
                        let old = env.read_u32(addr);
                        env.write_u32(addr, apply(old));
                        Val::U32(old)
                    }
                }
                Ptr::Set1 { slot, byte_off, .. } => {
                    stats.set1_atomics += 1;
                    let (base, size) = env.set1_region(slot);
                    if base != 0 && u64::from(byte_off) + 4 <= u64::from(size) {
                        let addr = base + u64::from(byte_off);
                        let old = env.read_u32(addr);
                        env.write_u32(addr, apply(old));
                        Val::U32(old)
                    } else {
                        Val::U32(0)
                    }
                }
                _ => Val::U32(0),
            }
        }
        op::EXT_INST => {
            let ext_op = w[3];
            match ext_op {
                glsl::ROUND_EVEN => Val::F32(g(4).as_f32().round_ties_even()),
                glsl::TRUNC => Val::F32(g(4).as_f32().trunc()),
                glsl::FABS => Val::F32(f32::from_bits(g(4).as_f32().to_bits() & 0x7FFF_FFFF)),
                glsl::FLOOR => Val::F32(g(4).as_f32().floor()),
                glsl::CEIL => Val::F32(g(4).as_f32().ceil()),
                glsl::FRACT => {
                    let x = g(4).as_f32();
                    Val::F32(x - x.floor())
                }
                glsl::SIN => Val::F32(g(4).as_f32().sin()),
                glsl::COS => Val::F32(g(4).as_f32().cos()),
                glsl::EXP2 => Val::F32(g(4).as_f32().exp2()),
                glsl::LOG2 => Val::F32(g(4).as_f32().log2()),
                glsl::SQRT => Val::F32(g(4).as_f32().sqrt()),
                glsl::INVERSE_SQRT => Val::F32(1.0f32 / g(4).as_f32().sqrt()),
                glsl::FMIN | glsl::NMIN => {
                    let (a, b) = (g(4).as_f32(), g(5).as_f32());
                    Val::F32(if a.is_nan() { b } else if b.is_nan() { a } else if a < b { a } else if b < a { b } else if a.to_bits() == 0x8000_0000 { a } else { b })
                }
                glsl::FMAX | glsl::NMAX => {
                    let (a, b) = (g(4).as_f32(), g(5).as_f32());
                    Val::F32(if a.is_nan() { b } else if b.is_nan() { a } else if a > b { a } else if b > a { b } else if a.to_bits() == 0 { a } else { b })
                }
                glsl::UMIN => Val::U32(g(4).as_u32().min(g(5).as_u32())),
                glsl::SMIN => Val::U32((g(4).as_u32() as i32).min(g(5).as_u32() as i32) as u32),
                glsl::UMAX => Val::U32(g(4).as_u32().max(g(5).as_u32())),
                glsl::SMAX => Val::U32((g(4).as_u32() as i32).max(g(5).as_u32() as i32) as u32),
                glsl::FCLAMP => {
                    let (x, lo, hi) = (g(4).as_f32(), g(5).as_f32(), g(6).as_f32());
                    // IEEE min(max(x, lo), hi) with NaN -> non-NaN (Polaris v_max/v_min)
                    let m = if x.is_nan() { lo } else if x < lo { lo } else { x };
                    let r = if m > hi { hi } else { m };
                    Val::F32(r)
                }
                glsl::FMA => Val::F32(g(4).as_f32().mul_add(g(5).as_f32(), g(6).as_f32())),
                glsl::LDEXP => {
                    let x = g(4).as_f32();
                    let exp = g(5).as_u32() as i32;
                    Val::F32(x * (2.0f32).powi(exp))
                }
                glsl::PACK_HALF_2X16 => {
                    let Val::Vec(vs) = g(4) else { return Ok(Val::U32(0)); };
                    let lo = f32_to_f16(vs.first().map_or(0.0, Val::as_f32));
                    let hi = f32_to_f16(vs.get(1).map_or(0.0, Val::as_f32));
                    Val::U32(u32::from(lo) | (u32::from(hi) << 16))
                }
                glsl::UNPACK_HALF_2X16 => {
                    let raw = g(4).as_u32();
                    Val::Vec(vec![
                        Val::F32(f16_to_f32(raw as u16)),
                        Val::F32(f16_to_f32((raw >> 16) as u16)),
                    ])
                }
                glsl::FIND_I_LSB => {
                    let x = g(4).as_u32();
                    Val::U32(if x == 0 { u32::MAX } else { x.trailing_zeros() })
                }
                glsl::FIND_U_MSB => {
                    let x = g(4).as_u32();
                    Val::U32(if x == 0 { u32::MAX } else { 31 - x.leading_zeros() })
                }
                glsl::FIND_S_MSB => {
                    let x = g(4).as_u32() as i32;
                    let u = if x < 0 { !x as u32 } else { x as u32 };
                    Val::U32(if u == 0 { u32::MAX } else { 31 - u.leading_zeros() })
                }
                other => return Err(format!("unhandled GLSL.std.450 opcode {other}")),
            }
        }
        other => return Err(format!("unhandled SPIR-V opcode {other}")),
    };
    Ok(res)
}

pub fn assert_compiled_equiv(
    label: &str,
    a: &Compiled,
    b: &Compiled,
    seeds: &[u64],
) -> Result<(VmStats, VmStats), String> {
    let mut tot_a = VmStats::default();
    let mut tot_b = VmStats::default();
    for &seed in seeds {
        let mut env_a = VmEnv::deterministic(seed);
        let mut env_b = env_a.clone();
        let (ra, sa) = run_spirv(&a.words, &a.push, a.push_base, a.push_dwords, &mut env_a, 200_000)?;
        let (rb, sb) = run_spirv(&b.words, &b.push, b.push_base, b.push_dwords, &mut env_b, 200_000)?;
        compare_results(&format!("{label} seed={seed}"), &ra, &rb)?;
        tot_a.merge_from(&sa);
        tot_b.merge_from(&sb);
    }
    Ok((tot_a, tot_b))
}

pub fn compare_results(label: &str, a: &VmResult, b: &VmResult) -> Result<(), String> {
    if a.killed_mask != b.killed_mask {
        return Err(format!("{label}: killed_mask differs: live={:#x} fast={:#x}", a.killed_mask, b.killed_mask));
    }
    if a.usage != b.usage {
        return Err(format!("{label}: BINDING_USAGE differs:\n  live={:?}\n  fast={:?}", a.usage, b.usage));
    }
    if a.modified_mem != b.modified_mem {
        let mut diffs = Vec::new();
        for (&addr, &va) in &a.modified_mem {
            let vb = b.modified_mem.get(&addr).copied().unwrap_or(0);
            if va != vb {
                diffs.push(format!("{addr:#x}: live={va:#04x} fast={vb:#04x}"));
                if diffs.len() >= 8 { break; }
            }
        }
        for (&addr, &vb) in &b.modified_mem {
            if !a.modified_mem.contains_key(&addr) {
                diffs.push(format!("{addr:#x}: live=<unchanged> fast={vb:#04x}"));
                if diffs.len() >= 8 { break; }
            }
        }
        return Err(format!("{label}: modified_mem differs ({} vs {} bytes): {}", a.modified_mem.len(), b.modified_mem.len(), diffs.join(", ")));
    }
    if a.img_writes != b.img_writes {
        return Err(format!("{label}: img_writes differs ({} vs {})", a.img_writes.len(), b.img_writes.len()));
    }
    if a.outputs.len() != b.outputs.len() || a.outputs.keys().ne(b.outputs.keys()) {
        return Err(format!("{label}: output keys differ: {:?} vs {:?}", a.outputs.keys().collect::<Vec<_>>(), b.outputs.keys().collect::<Vec<_>>()));
    }
    for (k, oa) in &a.outputs {
        let ob = &b.outputs[k];
        for lane in 0..LANES {
            if (a.killed_mask >> lane) & 1 != 0 {
                continue;
            }
            if oa[lane] != ob[lane] {
                return Err(format!(
                    "{label}: output {k:?} lane {lane} differs: live={:08x?} fast={:08x?}",
                    oa[lane], ob[lane]
                ));
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct CoverageReport {
    pub iterations: usize,
    pub verified_corpus: usize,
    pub fast_reached: usize,
    pub fast_total: usize,
    pub live_reached: usize,
    pub live_total: usize,
    pub live_owc_verified: usize,
    pub fast_unreached: Vec<(usize, u32, &'static str)>,
    pub live_unreached: Vec<(usize, u32, &'static str)>,
    pub elapsed_ms: u128,
}

fn build_seed_bank(is_ps: bool) -> Vec<VmEnv> {
    let mut bank = Vec::new();
    for s in 1..=4u64 {
        bank.push(VmEnv::deterministic(s));
    }
    // Viewport + small-int image mode (bit 6 clear) & lane-divergent image mode
    let mut e5 = VmEnv::deterministic_viewport(10, !is_ps);
    e5.img_mode = if is_ps { 0 } else { 1 };
    bank.push(e5);

    let mut e6 = VmEnv::deterministic_viewport(11, !is_ps);
    e6.img_mode = 2;
    bank.push(e6);

    // No-null-slot, zero-start, count=64 culling seed (passes start/count early-outs!)
    let mut e7 = VmEnv::deterministic_viewport(12, !is_ps);
    e7.img_mode = if is_ps { 0 } else { 1 };
    for i in 0..e7.slots.len() {
        let base = 0x1_0000_0000 + (i as u64) * 0x1_0000;
        e7.slots[i] = BufDesc { base, size: 0x4000, stride: 16 };
        for off in (0..0x2000u64).step_by(8) {
            e7.write_u32(base + off, 0);
            e7.write_u32(base + off + 4, 64);
        }
        e7.write_u32(base + 0x44, 1920.0f32.to_bits());
        e7.write_u32(base + 0x48, 1080.0f32.to_bits());
    }
    for (_, (buf_base, _, _)) in e7.root_bufs.clone() {
        for off in (0..0x2000u64).step_by(8) {
            e7.write_u32(buf_base + off, 0);
            e7.write_u32(buf_base + off + 4, 64);
        }
        e7.write_u32(buf_base + 0x44, 1920.0f32.to_bits());
        e7.write_u32(buf_base + 0x48, 1080.0f32.to_bits());
    }
    bank.push(e7);

    // Feature-flag rich seed (all low 16 bits set, valid buffers)
    let mut e8 = VmEnv::deterministic_viewport(13, !is_ps);
    e8.img_mode = if is_ps { 2 } else { 1 };
    for i in 0..e8.slots.len() {
        let base = 0x1_0000_0000 + (i as u64) * 0x1_0000;
        e8.slots[i] = BufDesc { base, size: 0x4000, stride: 16 };
        for off in (0..0x1000u64).step_by(4) {
            let v = match (off / 4) % 4 {
                0 => 0x0000_FFFF,
                1 => 0.5f32.to_bits(),
                2 => 100.0f32.to_bits(),
                _ => 64,
            };
            e8.write_u32(base + off, v);
        }
        e8.write_u32(base + 0x44, 1920.0f32.to_bits());
        e8.write_u32(base + 0x48, 1080.0f32.to_bits());
    }
    bank.push(e8);

    // Zero-heavy seed (triggers == 0 branches)
    let mut e9 = VmEnv::deterministic_viewport(14, !is_ps);
    e9.img_mode = 2;
    for i in 0..e9.slots.len() {
        let base = 0x1_0000_0000 + (i as u64) * 0x1_0000;
        e9.slots[i] = BufDesc { base, size: 0x4000, stride: 16 };
        for off in (0..0x1000u64).step_by(4) {
            e9.write_u32(base + off, 0);
        }
        e9.write_u32(base + 0x44, 1920.0f32.to_bits());
        e9.write_u32(base + 0x48, 1080.0f32.to_bits());
    }
    bank.push(e9);

    // All-ones / large-positive / negative-float mix seed
    let mut e10 = VmEnv::deterministic_viewport(15, !is_ps);
    e10.img_mode = 0;
    for i in 0..e10.slots.len() {
        let base = 0x1_0000_0000 + (i as u64) * 0x1_0000;
        e10.slots[i] = BufDesc { base, size: 0x4000, stride: 16 };
        for off in (0..0x1000u64).step_by(4) {
            let v = match (off / 4) % 5 {
                0 => 0xFFFF_FFFF,
                1 => (-10.0f32).to_bits(),
                2 => 1000.0f32.to_bits(),
                3 => 1,
                _ => 0.25f32.to_bits(),
            };
            e10.write_u32(base + off, v);
        }
    }
    bank.push(e10);

    // Divergent PS/CS lane inputs seed
    let mut e11 = VmEnv::deterministic_viewport(16, !is_ps);
    e11.img_mode = 2;
    for ((_loc, _comp), arr) in e11.inputs.iter_mut() {
        for (lane, dst) in arr.iter_mut().enumerate() {
            let f = match lane % 6 {
                0 => 0.0f32,
                1 => 1.0f32,
                2 => -1.0f32,
                3 => 0.5f32,
                4 => 10.0f32,
                _ => -0.0f32,
            };
            *dst = f.to_bits();
        }
    }
    bank.push(e11);

    // e12: Cull-ready positive-float + count seed (0/64 in header, 1.0f..100.0f elsewhere so
    // `flag != 0 && fA > 0.0 && fB > 0.0` conjunctions pass immediately!)
    let mut e12 = VmEnv::deterministic_viewport(17, !is_ps);
    e12.img_mode = if is_ps { 0 } else { 1 };
    for i in 0..e12.slots.len() {
        let base = 0x1_0000_0000 + (i as u64) * 0x1_0000;
        e12.slots[i] = BufDesc { base, size: 0x4000, stride: 16 };
        for off in (0..0x2000u64).step_by(4) {
            let v = if off == 0 || off == 8 || off == 16 || off == 24 {
                0
            } else if off == 4 || off == 12 || off == 20 || off == 28 {
                64
            } else {
                match (off / 4) % 4 {
                    0 => 1.0f32.to_bits(),
                    1 => 10.0f32.to_bits(),
                    2 => 100.0f32.to_bits(),
                    _ => 0.5f32.to_bits(),
                }
            };
            e12.write_u32(base + off, v);
        }
        e12.write_u32(base + 0x44, 1920.0f32.to_bits());
        e12.write_u32(base + 0x48, 1080.0f32.to_bits());
    }
    bank.push(e12);

    // e13: Pre-marked usage bitset + divergent null/valid slots (covers both arms of mark_slot & OOB!)
    let mut e13 = VmEnv::deterministic_viewport(18, !is_ps);
    e13.img_mode = 2;
    e13.usage = vec![0x5555_5555u32; USAGE_WORDS as usize];
    bank.push(e13);

    // e14: Distinct-indices seed (dword k = k % 128 + 1, so every dynamic texture/buffer
    // descriptor index loaded from consecutive offsets is unique -> fires EVERY mark_slot!)
    let mut e14 = VmEnv::deterministic_viewport(19, !is_ps);
    e14.img_mode = if is_ps { 0 } else { 1 };
    for i in 0..e14.slots.len() {
        let base = 0x1_0000_0000 + (i as u64) * 0x1_0000;
        e14.slots[i] = BufDesc { base, size: 0x4000, stride: 16 };
        for off in (0..0x2000u64).step_by(4) {
            let dw = (off / 4) as u32;
            e14.write_u32(base + off, (dw % 120) + 1);
        }
        e14.write_u32(base + 0x44, 1920.0f32.to_bits());
        e14.write_u32(base + 0x48, 1080.0f32.to_bits());
    }
    for (_, (buf_base, _, _)) in e14.root_bufs.clone() {
        for off in (0..0x2000u64).step_by(4) {
            let dw = (off / 4) as u32;
            e14.write_u32(buf_base + off, (dw % 120) + 1);
        }
        e14.write_u32(buf_base + 0x44, 1920.0f32.to_bits());
        e14.write_u32(buf_base + 0x48, 1080.0f32.to_bits());
    }
    for slot in 0..32u8 {
        for dw in 0..32u32 {
            e14.root_consts.insert((slot, dw), ((u32::from(slot) * 3 + dw) % 120) + 1);
        }
    }
    bank.push(e14);

    // e15: Wide-geometry / packed-f16x2 seed (passes UnpackHalf2x16 LOD/alpha thresholds,
    // positive dot products, and large bounding radii)
    let mut e15 = VmEnv::deterministic_viewport(20, !is_ps);
    e15.img_mode = if is_ps { 2 } else { 1 };
    for fc in &mut e15.frag_coord {
        fc[2] = 0.25;
        fc[3] = -0.5;
    }
    for i in 0..e15.slots.len() {
        let base = 0x1_0000_0000 + (i as u64) * 0x1_0000;
        e15.slots[i] = BufDesc { base, size: 0x4000, stride: 16 };
        for off in (0..0x2000u64).step_by(4) {
            let v = match (off / 4) % 4 {
                0 => 0x4400_4400u32, // f16x2(4.0, 4.0)
                1 => 0x5640_5640u32, // f16x2(100.0, 100.0)
                2 => 10.0f32.to_bits(),
                _ => 512 | 258 | 1,  // common bit flags (512, 258, 1)
            };
            e15.write_u32(base + off, v);
        }
        e15.write_u32(base + 0x44, 1920.0f32.to_bits());
        e15.write_u32(base + 0x48, 1080.0f32.to_bits());
    }
    bank.push(e15);

    for e in &mut bank {
        e.freeze_base();
    }
    bank
}

fn interesting_u32(rng: &mut u64, dict: &[u32]) -> u32 {
    const VALS: &[u32] = &[
        0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 24, 31, 32, 63, 64, 127, 128, 255,
        0x0000_FFFF, 0xFFFF_FFFF, 0x7FFF_FFFF, 0x8000_0000,
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x3C23_D70A, // 0.01
        0x3E80_0000, // 0.25
        0x3F00_0000, // 0.5
        0x3F7D_70A4, // 0.99
        0x3F80_0000, // 1.0
        0x4000_0000, // 2.0
        0x4120_0000, // 10.0
        0x42C8_0000, // 100.0
        0x44F0_0000, // 1920.0
        0x4487_0000, // 1080.0
        0xBF00_0000, // -0.5
        0xBF80_0000, // -1.0
        0xC2C8_0000, // -100.0
        0x4974_2400, // 1e6
        0xC974_2400, // -1e6
        0x3C00_3C00, // f16x2(1.0, 1.0)
        0x4400_4400, // f16x2(4.0, 4.0)
        0x5640_5640, // f16x2(100.0, 100.0)
    ];
    *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    if !dict.is_empty() && ((*rng >> 24) & 1) == 0 {
        dict[((*rng >> 32) as usize) % dict.len()]
    } else {
        VALS[((*rng >> 32) as usize) % VALS.len()]
    }
}

fn next_rng(rng: &mut u64) -> u64 {
    *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *rng >> 16
}

fn mutate_env(
    parent: &VmEnv,
    read_addrs: &[u64],
    read_imgs: &[u32],
    dict: &[u32],
    is_ps: bool,
    rng: &mut u64,
) -> VmEnv {
    let mut env = parent.clone();
    let num_muts = if next_rng(rng) % 2 == 0 { 1 } else { 2 + (next_rng(rng) % 3) as usize };
    for _ in 0..num_muts {
        let kind = next_rng(rng) % 100;
        if kind < 52 && !read_addrs.is_empty() {
            // Mutate a guest memory dword that the shader ACTUALLY READ (or its vec4 neighbor!)
            let base_addr = read_addrs[(next_rng(rng) as usize) % read_addrs.len()];
            let delta = (next_rng(rng) % 4) * 4;
            let addr = base_addr.wrapping_add(delta);
            let old = env.read_u32(addr);
            let new_v = match next_rng(rng) % 5 {
                0 => old ^ (1u32 << (next_rng(rng) % 32)), // single bit flip (feature flags / bitmasks!)
                1 | 2 => interesting_u32(rng, dict),       // shader-extracted const dict or interesting float/int
                3 => old | interesting_u32(rng, dict),     // OR in flag bits (e.g. 512, 258!)
                _ => !old,
            };
            env.write_u32(addr, new_v);
        } else if kind < 74 && !read_imgs.is_empty() {
            // Mutate an image slot that the shader ACTUALLY FETCHED / SAMPLED
            let slot = read_imgs[(next_rng(rng) as usize) % read_imgs.len()];
            let choice = next_rng(rng) % 6;
            if choice == 0 {
                env.img_overrides.remove(&slot);
            } else if choice == 1 {
                let mut cur = env.img_overrides.get(&slot).copied().unwrap_or([0; 4]);
                let comp = (next_rng(rng) as usize) % 4;
                cur[comp] ^= 1u32 << (next_rng(rng) % 32);
                env.img_overrides.insert(slot, cur);
            } else {
                let v0 = interesting_u32(rng, dict);
                let v1 = interesting_u32(rng, dict);
                let v2 = interesting_u32(rng, dict);
                let v3 = interesting_u32(rng, dict);
                env.img_overrides.insert(slot, [v0, v1, v2, v3]);
            }
        } else if kind < 84 {
            // Mutate a root constant
            let slot = (next_rng(rng) % 8) as u8;
            let dw = (next_rng(rng) % 16) as u32;
            let old = env.root_consts.get(&(slot, dw)).copied().unwrap_or(0);
            let new_v = if next_rng(rng) % 2 == 0 {
                old ^ (1u32 << (next_rng(rng) % 32))
            } else {
                interesting_u32(rng, dict)
            };
            env.root_consts.insert((slot, dw), new_v);
        } else if kind < 90 {
            // Mutate image mode / salt / usage bitset (for mark_slot both-arm coverage)
            match next_rng(rng) % 3 {
                0 => {
                    env.img_mode = (next_rng(rng) % 3) as u8;
                    env.img_salt = next_rng(rng);
                }
                1 => {
                    let fill = if next_rng(rng) % 2 == 0 { 0 } else { 0xFFFF_FFFF };
                    env.usage.fill(fill);
                }
                _ => {
                    let w = (next_rng(rng) as usize) % env.usage.len();
                    env.usage[w] ^= 1u32 << (next_rng(rng) % 32);
                }
            }
        } else if is_ps {
            // Mutate PS stage inputs, FragCoord (z, w!), or helper_mask
            match next_rng(rng) % 3 {
                0 => {
                    let loc = (next_rng(rng) % 16) as u32;
                    let comp = (next_rng(rng) % 4) as u32;
                    let v_a = interesting_u32(rng, dict);
                    let v_b = interesting_u32(rng, dict);
                    let entry = env.inputs.entry((loc, comp)).or_insert([0; LANES]);
                    for (lane, dst) in entry.iter_mut().enumerate() {
                        *dst = if (lane & 1) == 0 { v_a } else { v_b };
                    }
                }
                1 => {
                    let z = f32::from_bits(interesting_u32(rng, &[]));
                    let w = match next_rng(rng) % 5 {
                        0 => -1.0f32,
                        1 => -0.5,
                        2 => 0.0,
                        3 => 0.5,
                        _ => 10.0,
                    };
                    for fc in &mut env.frag_coord {
                        fc[2] = z;
                        fc[3] = w;
                    }
                }
                _ => {
                    env.helper_mask = match next_rng(rng) % 3 {
                        0 => 0,
                        1 => 0xAAAA_AAAA_AAAA_AAAA,
                        _ => 0xFFFF_FFFF_0000_0000,
                    };
                }
            }
        } else {
            // Mutate workgroup_id or slot size (OOB / null check coverage)
            if next_rng(rng) % 2 == 0 {
                let w = (next_rng(rng) % 4) as u32;
                env.workgroup_id = [w, (next_rng(rng) % 4) as u32, 0];
            } else if !read_addrs.is_empty() {
                let slot = ((next_rng(rng) as usize) % env.slots.len()).min(SLOT_COUNT as usize - 1);
                env.slots[slot].size = match next_rng(rng) % 3 {
                    0 => 0,
                    1 => 16,
                    _ => 0x4000,
                };
            }
        }
    }
    env
}

/// Read-tracked coverage-guided CPU equivalence search:
/// explores inputs that reach new blocks in `fast`, and verifies EVERY
/// coverage-expanding input bit-for-bit against BOTH `live_v2` AND the
/// exact live `.owc` on disk (`live_owc`).
#[allow(clippy::too_many_arguments)]
pub fn coverage_guided_equiv(
    label: &str,
    live_v2: &Compiled,
    fast: &Compiled,
    live_owc: Option<(&[u32], &[PushWord], u32, u32)>,
    is_ps: bool,
    target_ratio: f64,
    time_budget_ms: u64,
    max_iters: usize,
) -> Result<CoverageReport, String> {
    coverage_guided_equiv_with_seeds(
        label,
        live_v2,
        fast,
        live_owc,
        is_ps,
        target_ratio,
        time_budget_ms,
        max_iters,
        Vec::new(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn coverage_guided_equiv_with_seeds(
    label: &str,
    live_v2: &Compiled,
    fast: &Compiled,
    live_owc: Option<(&[u32], &[PushWord], u32, u32)>,
    is_ps: bool,
    target_ratio: f64,
    time_budget_ms: u64,
    max_iters: usize,
    extra_seeds: Vec<VmEnv>,
) -> Result<CoverageReport, String> {
    let start = std::time::Instant::now();
    let live_mod = ParsedSpv::parse(&live_v2.words)?;
    let fast_mod = ParsedSpv::parse(&fast.words)?;
    let owc_mod = match live_owc {
        Some((w, _, _, _)) => Some(ParsedSpv::parse(w)?),
        None => None,
    };

    let fast_total = fast_mod.total_blocks();
    let live_total = live_mod.total_blocks();
    let const_dict = fast_mod.extract_const_dict();
    let mut union_fast: BTreeSet<u32> = BTreeSet::new();
    let mut union_live: BTreeSet<u32> = BTreeSet::new();
    let mut union_bools: HashSet<(u32, bool)> = HashSet::new();
    let mut corpus: Vec<(VmEnv, Vec<u64>, Vec<u32>)> = Vec::new();
    let mut verified_corpus = 0usize;
    let mut live_owc_verified = 0usize;
    let mut iterations = 0usize;

    let verify_and_record = |tag: &str,
                             env: &VmEnv,
                             union_fast: &mut BTreeSet<u32>,
                             union_live: &mut BTreeSet<u32>,
                             union_bools: &mut HashSet<(u32, bool)>,
                             corpus: &mut Vec<(VmEnv, Vec<u64>, Vec<u32>)>,
                             verified_corpus: &mut usize,
                             live_owc_verified: &mut usize|
     -> Result<bool, String> {
        let mut eb = env.clone();
        let (rb, sb) = run_parsed(&fast_mod, &fast.push, fast.push_base, fast.push_dwords, &mut eb, 80_000)?;
        let gained_fast = sb.visited_blocks.iter().any(|b| !union_fast.contains(b));
        let gained_bool = !gained_fast
            && corpus.len() < 128
            && sb.bool_outcomes.iter().any(|p| !union_bools.contains(p));
        let is_seed = tag.starts_with("seed#");
        if !gained_fast && !gained_bool && !is_seed {
            return Ok(false);
        }
        union_bools.extend(&sb.bool_outcomes);
        if gained_bool && !gained_fast && !is_seed {
            // Hill-climb intermediate: keep in corpus for next step without paying full live+.owc verify yet!
            let addrs: Vec<u64> = sb.read_addrs.into_iter().collect();
            let imgs: Vec<u32> = sb.read_img_slots.into_iter().collect();
            corpus.push((env.clone(), addrs, imgs));
            return Ok(true);
        }
        let mut ea = env.clone();
        let (ra, sa) = run_parsed(&live_mod, &live_v2.push, live_v2.push_base, live_v2.push_dwords, &mut ea, 80_000)?;
        compare_results(&format!("{label} {tag} (V2 vs FAST)"), &ra, &rb)?;
        let gained_live = sa.visited_blocks.iter().any(|b| !union_live.contains(b));
        union_fast.extend(&sb.visited_blocks);
        union_live.extend(&sa.visited_blocks);
        *verified_corpus += 1;

        if let (Some(om), Some((_, op, opb, opd))) = (&owc_mod, live_owc) {
            let mut eo = env.clone();
            let (ro, _) = run_parsed(om, op, opb, opd, &mut eo, 80_000)?;
            compare_results(&format!("{label} {tag} (LIVE .owc vs FAST)"), &ro, &rb)?;
            *live_owc_verified += 1;
        }
        if gained_fast || gained_live || is_seed || corpus.is_empty() {
            let addrs: Vec<u64> = sb.read_addrs.into_iter().collect();
            let imgs: Vec<u32> = sb.read_img_slots.into_iter().collect();
            corpus.push((env.clone(), addrs, imgs));
        }
        Ok(gained_fast || gained_live)
    };

    // Phase 1: run initial diverse seed bank + collect frontier sweep items
    let mut swept_addrs: HashSet<u64> = HashSet::new();
    let mut swept_imgs: HashSet<u32> = HashSet::new();
    let mut addr_queue: VecDeque<(usize, u64)> = VecDeque::new();
    let mut img_queue: VecDeque<(usize, u32)> = VecDeque::new();

    let enqueue_frontier = |c_idx: usize,
                            addrs: &[u64],
                            imgs: &[u32],
                            swept_addrs: &mut HashSet<u64>,
                            swept_imgs: &mut HashSet<u32>,
                            addr_queue: &mut VecDeque<(usize, u64)>,
                            img_queue: &mut VecDeque<(usize, u32)>| {
        // DFS push_front so newly unlocked deep-branch addresses are swept FIRST!
        for &a in addrs {
            if swept_addrs.len() < 400 && swept_addrs.insert(a) {
                addr_queue.push_front((c_idx, a));
            }
        }
        for &s in imgs {
            if swept_imgs.len() < 64 && swept_imgs.insert(s) {
                img_queue.push_front((c_idx, s));
            }
        }
    };

    let mut initial_seeds = extra_seeds;
    for e in &mut initial_seeds {
        e.freeze_base();
    }
    initial_seeds.extend(build_seed_bank(is_ps));
    for (idx, seed_env) in initial_seeds.into_iter().enumerate() {
        iterations += 1;
        let before_len = corpus.len();
        verify_and_record(
            &format!("seed#{idx}"),
            &seed_env,
            &mut union_fast,
            &mut union_live,
            &mut union_bools,
            &mut corpus,
            &mut verified_corpus,
            &mut live_owc_verified,
        )?;
        if corpus.len() > before_len {
            let ci = corpus.len() - 1;
            let (ref addrs, ref imgs) = (corpus[ci].1.clone(), corpus[ci].2.clone());
            enqueue_frontier(ci, addrs, imgs, &mut swept_addrs, &mut swept_imgs, &mut addr_queue, &mut img_queue);
        }
    }

    // Phase 2: systematic frontier sweep + read-tracked evolutionary search
    let mut rng: u64 = 0x517C_C1B7_2722_0A95 ^ (fast_total as u64);
    let target_fast = ((fast_total as f64) * target_ratio).ceil() as usize;
    let target_live = ((live_total as f64) * target_ratio).ceil() as usize;

    let mut sweep_vals: Vec<u32> = vec![
        0, 1, 64, 0xFFFF_FFFF,
        0x3F80_0000, // 1.0
        0xBF80_0000, // -1.0
        0x4400_4400, // f16x2(4.0, 4.0)
    ];
    for &c in const_dict.iter().take(6) {
        if !sweep_vals.contains(&c) {
            sweep_vals.push(c);
        }
    }

    let mut step = 0usize;
    while iterations < max_iters
        && (start.elapsed().as_millis() as u64) < time_budget_ms
        && (union_fast.len() < target_fast || union_live.len() < target_live)
    {
        step += 1;
        // Interleave frontier sweep (even steps) with evolutionary multi-point mutation (odd steps)!
        if step % 2 == 0 {
            if let Some((ci, slot)) = img_queue.pop_front() {
                let parent = corpus[ci].0.clone();
                let probes: &[[u32; 4]] = &[
                    [0, 0, 0, 0],
                    [1, 1, 1, 1],
                    [0x0F, 0x0F, 0x0F, 0x0F],
                    [0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF],
                    [0x3F80_0000, 0x3F80_0000, 0x3F80_0000, 0x3F80_0000],
                    [0xBF80_0000, 0xBF80_0000, 0xBF80_0000, 0xBF80_0000],
                ];
                for &ov in probes {
                    if iterations >= max_iters || (start.elapsed().as_millis() as u64) >= time_budget_ms {
                        break;
                    }
                    iterations += 1;
                    let mut cand = parent.clone();
                    cand.img_overrides.insert(slot, ov);
                    let before_len = corpus.len();
                    verify_and_record(
                        &format!("img_sweep#{iterations}"),
                        &cand,
                        &mut union_fast,
                        &mut union_live,
                        &mut union_bools,
                        &mut corpus,
                        &mut verified_corpus,
                        &mut live_owc_verified,
                    )?;
                    if corpus.len() > before_len {
                        let nci = corpus.len() - 1;
                        let (addrs, imgs) = (corpus[nci].1.clone(), corpus[nci].2.clone());
                        enqueue_frontier(nci, &addrs, &imgs, &mut swept_addrs, &mut swept_imgs, &mut addr_queue, &mut img_queue);
                    }
                }
                continue;
            }
            if let Some((ci, addr)) = addr_queue.pop_front() {
                let parent = corpus[ci].0.clone();
                let orig = parent.read_u32(addr);
                for &val in &sweep_vals {
                    if val == orig { continue; }
                    if iterations >= max_iters || (start.elapsed().as_millis() as u64) >= time_budget_ms {
                        break;
                    }
                    iterations += 1;
                    let mut cand = parent.clone();
                    cand.write_u32(addr, val);
                    let before_len = corpus.len();
                    verify_and_record(
                        &format!("addr_sweep#{iterations}"),
                        &cand,
                        &mut union_fast,
                        &mut union_live,
                        &mut union_bools,
                        &mut corpus,
                        &mut verified_corpus,
                        &mut live_owc_verified,
                    )?;
                    if corpus.len() > before_len {
                        let nci = corpus.len() - 1;
                        let (addrs, imgs) = (corpus[nci].1.clone(), corpus[nci].2.clone());
                        enqueue_frontier(nci, &addrs, &imgs, &mut swept_addrs, &mut swept_imgs, &mut addr_queue, &mut img_queue);
                    }
                }
                continue;
            }
        }

        // Evolutionary single- or multi-point mutation on read locations
        iterations += 1;
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let c_len = corpus.len();
        let pick = if c_len > 4 && ((rng >> 32) % 10) < 6 {
            c_len - 1 - (((rng >> 40) as usize) % c_len.min(8))
        } else {
            ((rng >> 32) as usize) % c_len
        };
        let (ref p_env, ref p_addrs, ref p_imgs) = corpus[pick];
        let cand = mutate_env(p_env, p_addrs, p_imgs, &const_dict, is_ps, &mut rng);
        let before_len = corpus.len();
        verify_and_record(
            &format!("iter#{iterations}"),
            &cand,
            &mut union_fast,
            &mut union_live,
            &mut union_bools,
            &mut corpus,
            &mut verified_corpus,
            &mut live_owc_verified,
        )?;
        if corpus.len() > before_len {
            let nci = corpus.len() - 1;
            let (addrs, imgs) = (corpus[nci].1.clone(), corpus[nci].2.clone());
            enqueue_frontier(nci, &addrs, &imgs, &mut swept_addrs, &mut swept_imgs, &mut addr_queue, &mut img_queue);
        }
    }

    let fast_unreached = fast_mod.classify_unreached(&union_fast);
    let live_unreached = live_mod.classify_unreached(&union_live);
    Ok(CoverageReport {
        iterations,
        verified_corpus,
        fast_reached: union_fast.len(),
        fast_total,
        live_reached: union_live.len(),
        live_total,
        live_owc_verified,
        fast_unreached,
        live_unreached,
        elapsed_ms: start.elapsed().as_millis(),
    })
}

/// Build realistic scene/camera/G-buffer/light/shadow-entry environments for
/// `5cf00dc3` (`CS_GenerateShadowMasks_Checkerboard_NoHair`) using the exact
/// camera projection, light attenuation/cone, shadow-entry, contact-shadow,
/// AABB occluder, and tile-compression formulas from the console shader.
pub fn shadow_masks_scene_seeds() -> Vec<VmEnv> {
    let pack_f16x2 = |a: f32, b: f32| -> u32 {
        u32::from(f32_to_f16(a)) | (u32::from(f32_to_f16(b)) << 16)
    };

    #[derive(Clone, Copy)]
    struct LightCfg {
        ltype: u32,       // 0=point, 1=spot, 2=capsule, 3=area
        shadow_id: u32,   // 0..15 or 0x1FF (none)
        tile_slot: u32,   // 0..15 or 0x1FF (skip)
        clip_planes: u32, // 0 or 1
        inv_clip: bool,
        contact: bool,
        aabb: bool,
        pos: [f32; 3],
        inv_r2: f32,
    }

    #[derive(Clone, Copy)]
    struct ShadowCfg {
        mode: u32,      // 3=2D spot, 0=2D_ARRAY cube
        fast_pcf: bool, // bit 5
        precheck: bool, // bit 4
        cube_sh: bool,  // bit 6
        tex_idx: u32,
        fwd_z: f32,        // +1.0 (in front: (pixel.z-10)*+1 < 0 -> enters dual shadow) or -1.0 (behind)
        cam_off: [f32; 3], // shadow cam offset
        fade_s28: f32,     // frustum edge fade param
        blocker_r: f32,    // +0x4C/+0x50
        min_r: f32,        // +0x70
    }

    #[derive(Clone, Copy)]
    struct SceneCfg {
        l0: LightCfg,
        l1: LightCfg,
        s0: ShadowCfg,
        s1: ShadowCfg,
        cached0: u32,     // cb_1640[+0x90]
        cached0_sec: u32, // cb_1640[+0x94]
        cached0_w: f32,   // cb_1640[+0x98]
        cached1: u32,     // cb_1640[+0xA0]
        cached1_sec: u32, // cb_1640[+0xA4]
        cached1_w: f32,   // cb_1640[+0xA8]
        global_flags: u32,
        fast_store_thresh: u32,
        tile_flag_thresh: u32,
        aabb_count: u32,
        var_thresh: f32,
        mat_bit7: bool,
        decal_valid: bool,
        uniform_shadow_tex: bool,
        wg_x: u32,
        wg_y: u32,
    }

    let write_light = |env: &mut VmEnv, base: u64, idx: u32, c: LightCfg| {
        let o = base + u64::from(idx) * 0x200;
        env.write_u32(o + 0x00, c.pos[0].to_bits());
        env.write_u32(o + 0x04, c.pos[1].to_bits());
        env.write_u32(o + 0x08, c.pos[2].to_bits());
        env.write_u32(o + 0x0C, pack_f16x2(c.inv_r2, 0.0));
        env.write_u32(o + 0x10, (c.shadow_id & 0x1FF) << 9);
        // +0x14 = dir_xy (f16x2), +0x18 = dir_z (lo16) | flags | (ltype << 30)
        // Pixel is at z~6, light at z~4 -> -L = (0,0,+2) -> dir=(0,0,1)
        env.write_u32(o + 0x14, pack_f16x2(0.0, 0.0));
        let mut w18 = u32::from(f32_to_f16(1.0));
        if c.contact {
            w18 |= 0x0001_0000;
        }
        if c.inv_clip {
            w18 |= 0x0800_0000;
        }
        if c.aabb {
            w18 |= 0x1000_0000;
        }
        w18 |= (c.ltype & 3) << 30;
        env.write_u32(o + 0x18, w18);
        // +0x1C = cone_scale, cone_offset (f16x2)
        env.write_u32(o + 0x1C, pack_f16x2(2.0, 0.5));
        // +0x2C = radius, capsule_len (f16x2)
        env.write_u32(o + 0x2C, pack_f16x2(0.5, 1.0));
        // +0x38 = falloff_offset (f32), +0x3C = falloff_scale (lo16) | (clip_planes << 24)
        env.write_u32(o + 0x38, 1.0f32.to_bits());
        let w3c = u32::from(f32_to_f16(0.01)) | ((c.clip_planes & 0xFF) << 24);
        env.write_u32(o + 0x3C, w3c);
        // +0x44 = spot inner/outer (f16x2)
        env.write_u32(o + 0x44, pack_f16x2(0.5, 0.1));
        // +0x54 = tile_slot (bits 8:0) | contact min dist (hi bits = 0.0)
        env.write_u32(o + 0x54, c.tile_slot & 0x1FF);
        // +0x5C = radial scale/offset (f16x2)
        env.write_u32(o + 0x5C, pack_f16x2(0.5, 0.1));
        // +0x60 = contact shadow fade byte3 = 0
        env.write_u32(o + 0x60, 0);
        // +0x88 = hi16 max_dist (10.0), +0x8C = bit0 (aabb) | bit2 (clip normal fade)
        env.write_u32(o + 0x88, pack_f16x2(1.0, 10.0));
        env.write_u32(o + 0x8C, (if c.aabb { 1 } else { 0 }) | (if c.clip_planes > 0 { 4 } else { 0 }));
        // +0x90..+0x9C = clip plane for second loop (dot(-pos, n) + d < 0 when pos=(0,0,4) -> n=(0,0,1), d=1.0 -> -4+1=-3 < 0!)
        env.write_u32(o + 0x90, 0.0f32.to_bits());
        env.write_u32(o + 0x94, 0.0f32.to_bits());
        env.write_u32(o + 0x98, 1.0f32.to_bits());
        env.write_u32(o + 0x9C, 1.0f32.to_bits());
        // +0xA0..+0xAC = clip plane for first loop (n=(0,0,0.05), d=0.5 -> v45 in (0,1))
        env.write_u32(o + 0xA0, 0.0f32.to_bits());
        env.write_u32(o + 0xA4, 0.0f32.to_bits());
        env.write_u32(o + 0xA8, 0.05f32.to_bits());
        env.write_u32(o + 0xAC, 0.5f32.to_bits());
        // +0x1FC = excluded AABB idx
        env.write_u32(o + 0x1FC, 0xFFFF);
    };

    let write_shadow = |env: &mut VmEnv, base: u64, sid: u32, s: ShadowCfg| {
        let o = base + u64::from(sid) * 0x88;
        let mut flags = (s.mode & 3) | (4 << 8) | (4 << 16); // 512x512
        if s.precheck {
            flags |= 1 << 4;
        }
        if s.fast_pcf {
            flags |= 1 << 5;
        }
        if s.cube_sh {
            flags |= 1 << 6;
        }
        env.write_u32(o + 0x00, flags);
        env.write_u32(o + 0x04, s.tex_idx);
        // Basis rows: +0x10..+0x24 = right (1,0,0), up (0,1,0)
        env.write_u32(o + 0x10, 1.0f32.to_bits());
        env.write_u32(o + 0x14, 0.0f32.to_bits());
        env.write_u32(o + 0x18, 0.0f32.to_bits());
        env.write_u32(o + 0x1C, 0.0f32.to_bits());
        env.write_u32(o + 0x20, 1.0f32.to_bits());
        env.write_u32(o + 0x24, 0.0f32.to_bits());
        // +0x28..+0x30 = forward (0, 0, fwd_z)
        env.write_u32(o + 0x28, 0.0f32.to_bits());
        env.write_u32(o + 0x2C, 0.0f32.to_bits());
        env.write_u32(o + 0x30, s.fwd_z.to_bits());
        // +0x34..+0x3C = shadow cam offset (default (0, 0, -10.0) so (pos.z - 10.0) * (+1.0) = -6.0..-3.2 < 0!)
        env.write_u32(o + 0x34, s.cam_off[0].to_bits());
        env.write_u32(o + 0x38, s.cam_off[1].to_bits());
        env.write_u32(o + 0x3C, s.cam_off[2].to_bits());
        // +0x40..+0x4B = light axis (0, 1, 0)
        env.write_u32(o + 0x40, 0.0f32.to_bits());
        env.write_u32(o + 0x44, 1.0f32.to_bits());
        env.write_u32(o + 0x48, 0.0f32.to_bits());
        // +0x4C, +0x50 = PCSS blocker search radii
        env.write_u32(o + 0x4C, s.blocker_r.to_bits());
        env.write_u32(o + 0x50, s.blocker_r.to_bits());
        // +0x5C = depth scale, +0x60 = PCF radius, +0x64 = depth bias
        env.write_u32(o + 0x5C, 0.1f32.to_bits());
        env.write_u32(o + 0x60, 0.005f32.to_bits());
        env.write_u32(o + 0x64, 0.0f32.to_bits());
        // +0x70 = min filter radius
        env.write_u32(o + 0x70, s.min_r.to_bits());
        // +0x74..+0x80 = cached frustum fade
        env.write_u32(o + 0x74, s.fade_s28.to_bits());
        env.write_u32(o + 0x78, 0.0f32.to_bits());
        env.write_u32(o + 0x7C, 0.0f32.to_bits());
        // +0x80..+0x84 = distance fade (0, 0 -> v31 = 0 < 1)
        env.write_u32(o + 0x80, 0.0f32.to_bits());
        env.write_u32(o + 0x84, 0.0f32.to_bits());
    };

    let make_scene = |seed_id: u64, cfg: SceneCfg| -> VmEnv {
        let mut env = VmEnv::deterministic(5000 + seed_id);
        env.img_mode = 0;
        env.img_salt = seed_id.wrapping_mul(0x9E37_79B9);
        env.workgroup_id = [cfg.wg_x, cfg.wg_y, 0];
        // Collision-free descriptor tables: table 0 = slots 0..=178, table 1 = slots 185..=202.
        // In 5cf00dc3, lower::user() picks the first layout entry per table (offset 176 dwords = +22
        // for slot 0, offset 32 dwords = +4 for slot 1), which build_push() adds to root_tables[slot].
        env.root_tables.insert(0, 0u32.wrapping_sub(22));
        env.root_tables.insert(1, 185 - 4);
        for i in 0..SLOT_COUNT {
            let base = 0x1_0000_0000u64 + u64::from(i) * 0x2_0000;
            let size = if i == 27 { 0x10000 } else { 0x4000 };
            let stride = match i {
                0 => 0x88,   // ShadowEntry (136 bytes)
                7 => 32,     // Decal table B
                27 => 0x200, // Light (512 bytes)
                31 => 32,    // Detail tangents
                42 => 48,    // Decal table A
                186 => 24,   // AABB occluders
                188 => 8,    // Per-light tile offsets
                _ => 16,
            };
            env.slots[i as usize] = BufDesc { base, size, stride };
        }

        // Camera CB (table 1 + 4 = slot 189): z = s28 / (s29 - depth) = 3.0 / (1.0 - 0.25..0.56) = 4.0..6.8
        let cam = env.slots[189].base;
        env.write_u32(cam + 0x08, 3.0f32.to_bits());
        env.write_u32(cam + 0x0C, 1.0f32.to_bits());
        env.write_u32(cam + 0x10, 0.5f32.to_bits());
        env.write_u32(cam + 0x14, 0.0f32.to_bits());
        env.write_u32(cam + 0x18, 0.0f32.to_bits());
        env.write_u32(cam + 0x1C, 0.0f32.to_bits());
        env.write_u32(cam + 0x20, 0.5f32.to_bits());
        env.write_u32(cam + 0x24, 0.0f32.to_bits());
        env.write_u32(cam + 0x28, 0.0f32.to_bits());
        env.write_u32(cam + 0x2C, 0.0f32.to_bits());
        env.write_u32(cam + 0x30, 1.0f32.to_bits());
        env.write_u32(cam + 0x44, 1920.0f32.to_bits());
        env.write_u32(cam + 0x48, 1080.0f32.to_bits());
        env.write_u32(cam + 0x4C, (1.0f32 / 1920.0).to_bits());
        env.write_u32(cam + 0x50, (1.0f32 / 1080.0).to_bits());
        env.write_u32(cam + 0xF0, 0.5f32.to_bits());
        env.write_u32(cam + 0xF4, 2.0f32.to_bits());
        env.write_u32(cam + 0xFC, 0.1f32.to_bits());
        env.write_u32(cam + 0x100, 0.2f32.to_bits());
        env.write_u32(cam + 0x104, 0.05f32.to_bits());
        env.write_u32(cam + 0x110, 0.5f32.to_bits());
        env.write_u32(cam + 0x114, 0.5f32.to_bits());
        env.write_u32(cam + 0x118, 0.5f32.to_bits());

        // View-proj / AABB CB (table 1 + 17 = slot 202)
        let vp = env.slots[202].base;
        for k in 0..4u64 {
            env.write_u32(vp + 0xC0 + k * 4, 0.0f32.to_bits());
        }
        let mat: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 0.1, 1.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        for (k, &v) in mat.iter().enumerate() {
            env.write_u32(vp + 0x160 + (k as u64) * 4, v.to_bits());
        }

        // Shadow params CB (table 1 + 16 = slot 201)
        let sp = env.slots[201].base;
        env.write_u32(sp + 0x1A4, 0.01f32.to_bits());

        // Scene CB (table 0 + 22 = slot 22)
        let sc = env.slots[22].base;
        env.write_u32(sc + 0xDC, 0.0f32.to_bits());
        env.write_u32(sc + 0xE0, 0.0f32.to_bits());
        env.write_u32(sc + 0xE4, 0.0f32.to_bits());

        // Frame CB (table 0 + 24 = slot 24)
        let fr = env.slots[24].base;
        env.write_u32(fr + 0x134, 0.05f32.to_bits());
        env.write_u32(fr + 0x5F0, (seed_id as u32) & 7);

        // Detail CB (table 0 + 174 = slot 174)
        let dt = env.slots[174].base;
        env.write_u32(dt + 0x38, 0.25f32.to_bits());
        env.write_u32(dt + 0x3C, 2.0f32.to_bits());
        env.write_u32(dt + 0x50, 1.0f32.to_bits());
        env.write_u32(dt + 0x54, 0.5f32.to_bits());
        env.write_u32(dt + 0x58, 1.0f32.to_bits());

        // Hair bitmask (slot 13), detail tangents (slot 31), decal tables (slots 42, 7)
        let b13 = env.slots[13].base;
        for off in (0..0x2000u64).step_by(4) {
            env.write_u32(b13 + off, 0xAAAA_AAAA);
        }
        let b31 = env.slots[31].base;
        for idx in 0..64u64 {
            let o = b31 + idx * 32;
            env.write_u32(o + 0, 1.0f32.to_bits());
            env.write_u32(o + 4, 0.0f32.to_bits());
            env.write_u32(o + 8, 0.0f32.to_bits());
            env.write_u32(o + 12, 0.0f32.to_bits());
            env.write_u32(o + 16, 1.0f32.to_bits());
            env.write_u32(o + 20, 0.0f32.to_bits());
        }
        let b42 = env.slots[42].base;
        for idx in 0..64u64 {
            env.write_u32(b42 + idx * 48 + 12, 1 << 16);
        }
        let b7 = env.slots[7].base;
        for idx in 0..64u64 {
            env.write_u32(b7 + idx * 32 + 24, 0x4000_0000);
        }

        // ShadowSettings CB (table 0 + 178 = slot 178)
        let ss = env.slots[178].base;
        env.write_u32(ss + 0x50, cfg.fast_store_thresh);
        env.write_u32(ss + 0x54, 1024);
        env.write_u32(ss + 0x58, cfg.tile_flag_thresh);
        env.write_u32(ss + 0x60, cfg.aabb_count);
        env.write_u32(ss + 0x78, (-0.5f32).to_bits());
        env.write_u32(ss + 0x7C, 0.5f32.to_bits());
        env.write_u32(ss + 0x88, cfg.global_flags);
        env.write_u32(ss + 0x90, cfg.cached0);
        env.write_u32(ss + 0x94, cfg.cached0_sec);
        env.write_u32(ss + 0x98, cfg.cached0_w.to_bits());
        env.write_u32(ss + 0xA0, cfg.cached1);
        env.write_u32(ss + 0xA4, cfg.cached1_sec);
        env.write_u32(ss + 0xA8, cfg.cached1_w.to_bits());
        env.write_u32(ss + 0x218, 1);
        env.write_u32(ss + 0x21C, 2);

        // AABB occluders (table 1 + 1 = slot 186, stride 24; fill 40 boxes so aabb_count > 32 loops!)
        // Place boxes[0] strictly between pixel.z (~6.0..6.8) and light.pos.z (5.0) so 0 < t_min < t_max < 1!
        let aabb = env.slots[186].base;
        let boxes: [([f32; 3], [f32; 3]); 4] = [
            ([-10.0, -10.0, 5.2], [10.0, 10.0, 5.6]),
            ([100.0, 100.0, 100.0], [101.0, 101.0, 101.0]),
            ([-50.0, -50.0, -50.0], [50.0, 50.0, 50.0]),
            ([-10.0, -10.0, 4.3], [10.0, 10.0, 4.7]),
        ];
        for k in 0..40usize {
            let (mn, mx) = boxes[k % boxes.len()];
            let o = aabb + (k as u64) * 24;
            for j in 0..3u64 {
                env.write_u32(o + j * 4, mn[j as usize].to_bits());
                env.write_u32(o + 12 + j * 4, mx[j as usize].to_bits());
            }
        }

        // Per-light tile offsets (table 1 + 3 = slot 188)
        let toff = env.slots[188].base;
        for k in 0..32u64 {
            env.write_u32(toff + k * 8, 0);
            env.write_u32(toff + k * 8 + 4, 0);
        }

        // UAV counters (table 1 + 7 = slot 192)
        let uav = env.slots[192].base;
        for k in 0..16u64 {
            env.write_u32(uav + k * 4, 0);
        }
        env.write_u32(uav + 12, cfg.var_thresh.to_bits());

        // Lights 32 and 48 (triggered by 3D bitmask 0x0001_0001 in word 1!)
        let lbase = env.slots[27].base;
        write_light(&mut env, lbase, 32, cfg.l0);
        write_light(&mut env, lbase, 48, cfg.l1);

        // Shadow entries 0..=3 (distinct tex_idx so each shadow path exercises first-touch BINDING_USAGE!)
        let sbase = env.slots[0].base;
        write_shadow(&mut env, sbase, 0, cfg.s0);
        write_shadow(&mut env, sbase, 1, cfg.s1);
        write_shadow(&mut env, sbase, 2, ShadowCfg { tex_idx: cfg.s0.tex_idx + 2, ..cfg.s0 });
        write_shadow(&mut env, sbase, 3, ShadowCfg { tex_idx: cfg.s1.tex_idx + 3, ..cfg.s1 });

        // Image overrides:
        // Slot 190 (0x00A0): tile mask (bit 6 clear)
        env.img_overrides.insert(190, [0, 0, 0, 0]);
        // Slot 191 (0x00C0): 3D light tile bitmask (word 1..=1, lights 32 & 48)
        env.img_overrides.insert(191, [0x0001_0001, 0, 0, 0]);

        // Slot 73 (0x0920): per-lane material IDs 0..29 + optional bit 7
        let mut mat_lanes = [[0u32; 4]; LANES];
        for lane in 0..LANES {
            let mat_id = (lane as u32) % 30;
            let byte = mat_id | if cfg.mat_bit7 || (lane & 1) != 0 { 128 } else { 0 };
            let f = ((byte as f32) + 0.5) / 255.0;
            mat_lanes[lane] = [0, 0, 0, f.to_bits()];
        }
        env.img_lane_overrides.insert(73, mat_lanes);

        // Slot 54 (0x06C0): per-lane G-buffer flags (v20 & 7 hits 0..7)
        let mut f54 = [[0u32; 4]; LANES];
        for lane in 0..LANES {
            f54[lane] = [0, (lane as u32) & 7, 0, 0];
        }
        env.img_lane_overrides.insert(54, f54);

        // Slot 124 (0x0F80): depth buffer (diverse per-lane depths -> z = 4.0..6.8 around light z = 5.0!)
        let mut f124 = [[0u32; 4]; LANES];
        for lane in 0..LANES {
            let d = 0.25f32 + ((lane as f32) * 0.01);
            f124[lane] = [d.to_bits(), 0, 0, 0];
        }
        env.img_lane_overrides.insert(124, f124);

        // Slot 125 (0x0FA0): roughness + decal ID + bit 6 (0x40 -> 0.85*255=216=0xD8 sets bit 6 for %109!)
        let mut f125 = [[0u32; 4]; LANES];
        for lane in 0..LANES {
            let r = if (lane & 1) == 0 { 0.1f32 } else { 0.85f32 };
            let (b, a) = if cfg.decal_valid && (lane & 1) == 0 { (0.05f32, 0.05f32) } else { (1.0f32, 1.0f32) };
            f125[lane] = [r.to_bits(), 0.4f32.to_bits(), b.to_bits(), a.to_bits()];
        }
        env.img_lane_overrides.insert(125, f125);

        // Slot 146 (0x1240): G-buffer octahedral normal (packed 24-bit in g,b,a * 255).
        // Lanes with pixel.z < 5.0 (d < 0.4, lanes 0..15) need N=(0,0,+1) (oct=(0,0) -> 0x800800 -> r=0,g=0x08,b=0x80);
        // lanes with pixel.z >= 5.0 (lanes 16..31) need N=(0,0,-1) (oct=(1,1) -> 0xFFFFFF -> r=255,g=255,b=255)
        // so dot(N, L) > 0 on all lanes!
        let mut f146 = [[0u32; 4]; LANES];
        for lane in 0..LANES {
            if lane < 15 {
                f146[lane] = [
                    0.0f32.to_bits(),
                    0.0f32.to_bits(),
                    (8.0f32 / 255.0).to_bits(),
                    (128.0f32 / 255.0).to_bits(),
                ];
            } else {
                f146[lane] = [
                    0.0f32.to_bits(),
                    1.0f32.to_bits(),
                    1.0f32.to_bits(),
                    1.0f32.to_bits(),
                ];
            }
        }
        env.img_lane_overrides.insert(146, f146);

        // Slot 158 (0x13C0): foliage/detail params (r=0.1, g=0.1, b=0.5, a=0.5 -> v28 != 0x7FF, v30=0.5 < 1.0)
        let mut f158 = [[0u32; 4]; LANES];
        for lane in 0..LANES {
            let b = if lane % 3 == 0 { 0.5f32 } else { 1.0f32 };
            f158[lane] = [0.05f32.to_bits(), 0.05f32.to_bits(), b.to_bits(), 0.5f32.to_bits()];
        }
        env.img_lane_overrides.insert(158, f158);

        // Slot 94 (0x0BC0): G-buffer secondary normal/coat
        let mut f94 = [[0u32; 4]; LANES];
        for lane in 0..LANES {
            let v26 = if (lane & 1) == 0 { 0.5f32 } else { 0.0f32 };
            f94[lane] = [0, 0.25f32.to_bits(), 0.25f32.to_bits(), v26.to_bits()];
        }
        env.img_lane_overrides.insert(94, f94);

        // Optional uniform shadow map texel override (tests PCSS early-exit uniform path!)
        if cfg.uniform_shadow_tex {
            for t in 1..=8u32 {
                env.img_overrides.insert(t, [0.5f32.to_bits(); 4]);
            }
        }
        env
    };

    let base_l = LightCfg {
        ltype: 0,
        shadow_id: 0,
        tile_slot: 0,
        clip_planes: 0,
        inv_clip: false,
        contact: true,
        aabb: false,
        pos: [0.0, 0.0, 5.0],
        inv_r2: 0.02,
    };
    let base_s = ShadowCfg {
        mode: 3,
        fast_pcf: true,
        precheck: false,
        cube_sh: false,
        tex_idx: 1,
        fwd_z: 1.0,
        cam_off: [0.0, 0.0, -10.0],
        fade_s28: 0.5,
        blocker_r: 0.08,
        min_r: 0.02,
    };
    let base_scene = SceneCfg {
        l0: base_l,
        l1: LightCfg { shadow_id: 1, tile_slot: 1, ..base_l },
        s0: base_s,
        s1: base_s,
        cached0: 99,
        cached0_sec: 2,
        cached0_w: 0.5,
        cached1: 99,
        cached1_sec: 3,
        cached1_w: 0.5,
        global_flags: 0,
        fast_store_thresh: 0,
        tile_flag_thresh: 0,
        aabb_count: 0,
        var_thresh: 0.0,
        mat_bit7: false,
        decal_valid: true,
        uniform_shadow_tex: false,
        wg_x: 120, // center of 1920x1080 screen (pixel ~960, 540 -> ndc ~ (0,0)!)
        wg_y: 67,
    };

    let mut seeds = Vec::new();
    let mut push = |cfg: SceneCfg| {
        let id = seeds.len() as u64;
        seeds.push(make_scene(id, cfg));
    };

    // 1. Single shadow path (s20=0): 2D spot fast PCF + 2D spot PCSS + multi-batch AABB (>32)
    push(SceneCfg {
        l0: LightCfg { ltype: 1, shadow_id: 0, clip_planes: 1, aabb: true, ..base_l },
        l1: LightCfg { ltype: 0, shadow_id: 1, clip_planes: 1, inv_clip: true, ..base_l },
        s0: ShadowCfg { mode: 3, fast_pcf: true, ..base_s },
        s1: ShadowCfg { mode: 3, fast_pcf: false, ..base_s },
        global_flags: 1 | 4 | 8,
        aabb_count: 36,
        ..base_scene
    });

    // 2. Single shadow path: 2D_ARRAY cube fast PCF + cube PCSS (precheck=0, ltype=2 capsule + ltype=3 area)
    push(SceneCfg {
        l0: LightCfg { ltype: 2, shadow_id: 0, ..base_l },
        l1: LightCfg { ltype: 3, shadow_id: 1, ..base_l },
        s0: ShadowCfg { mode: 0, fast_pcf: true, cube_sh: true, ..base_s },
        s1: ShadowCfg { mode: 0, fast_pcf: false, precheck: false, ..base_s },
        fast_store_thresh: 100, // enters 8-step per-lane pack path!
        tile_flag_thresh: 100,
        ..base_scene
    });

    // 3. Single shadow path: 2D_ARRAY cube PCSS with precheck=1 (divergent -> enters label_81E0..8AD0!), ltype=2 & ltype=0
    push(SceneCfg {
        l0: LightCfg { ltype: 2, shadow_id: 0, ..base_l },
        l1: LightCfg { ltype: 0, shadow_id: 1, ..base_l },
        s0: ShadowCfg { mode: 0, fast_pcf: false, precheck: true, ..base_s },
        s1: ShadowCfg { mode: 0, fast_pcf: false, precheck: true, cube_sh: true, ..base_s },
        mat_bit7: true,
        ..base_scene
    });

    // 4. Single shadow path: 2D_ARRAY cube PCSS with precheck=1 UNIFORM (early exit!) + ltype=1,3
    push(SceneCfg {
        l0: LightCfg { ltype: 1, shadow_id: 0, ..base_l },
        l1: LightCfg { ltype: 3, shadow_id: 1, ..base_l },
        s0: ShadowCfg { mode: 0, fast_pcf: false, precheck: true, ..base_s },
        s1: ShadowCfg { mode: 0, fast_pcf: false, precheck: false, ..base_s },
        uniform_shadow_tex: true,
        var_thresh: 100.0, // skips tile worklist alloc
        ..base_scene
    });

    // 5. Dual/Cached shadow path (cached0 == s46, cached1 == s46): 2D spot fast PCF + 2D spot PCSS
    push(SceneCfg {
        l0: LightCfg { ltype: 1, shadow_id: 0, ..base_l },
        l1: LightCfg { ltype: 0, shadow_id: 1, ..base_l },
        s0: ShadowCfg { mode: 3, fast_pcf: true, ..base_s },
        s1: ShadowCfg { mode: 3, fast_pcf: false, ..base_s },
        cached0: 0,
        cached0_sec: 2,
        cached0_w: 0.5,
        cached1: 1,
        cached1_sec: 3,
        cached1_w: 0.5,
        ..base_scene
    });

    // 6. Dual/Cached shadow path: 2D_ARRAY cube fast PCF + cube PCSS (side face |dir.x|>|dir.z| -> %177/%232/%254!, precheck=0, ltype=2 & ltype=3)
    push(SceneCfg {
        l0: LightCfg { ltype: 2, shadow_id: 0, pos: [4.0, 0.0, 5.0], ..base_l },
        l1: LightCfg { ltype: 3, shadow_id: 1, pos: [0.0, 4.0, 5.0], ..base_l },
        s0: ShadowCfg { mode: 0, fast_pcf: true, cam_off: [12.0, 0.0, -6.5], ..base_s },
        s1: ShadowCfg { mode: 0, fast_pcf: false, precheck: false, cam_off: [0.0, 12.0, -6.5], ..base_s },
        cached0: 0,
        cached0_sec: 2,
        cached0_w: 0.5,
        cached1: 1,
        cached1_sec: 3,
        cached1_w: 0.5,
        ..base_scene
    });

    // 7. Dual/Cached shadow path: 2D_ARRAY cube PCSS with precheck=1 (divergent -> label_3C88..4568!), ltype=2 & ltype=0
    push(SceneCfg {
        l0: LightCfg { ltype: 2, shadow_id: 0, ..base_l },
        l1: LightCfg { ltype: 0, shadow_id: 1, ..base_l },
        s0: ShadowCfg { mode: 0, fast_pcf: false, precheck: true, ..base_s },
        s1: ShadowCfg { mode: 0, fast_pcf: false, precheck: true, cube_sh: true, ..base_s },
        cached0: 0,
        cached0_sec: 2,
        cached0_w: 0.5,
        cached1: 1,
        cached1_sec: 3,
        cached1_w: 0.5,
        ..base_scene
    });

    // 8. Dual/Cached shadow path: precheck=1 UNIFORM (label_4568) + ltype=1,3 + edge blend weights (w=0.0 -> label_21C0, w=2.0 -> label_4588)
    push(SceneCfg {
        l0: LightCfg { ltype: 1, shadow_id: 0, ..base_l },
        l1: LightCfg { ltype: 3, shadow_id: 1, ..base_l },
        s0: ShadowCfg { mode: 0, fast_pcf: false, precheck: true, ..base_s },
        s1: ShadowCfg { mode: 3, fast_pcf: false, ..base_s },
        cached0: 0,
        cached0_sec: 2,
        cached0_w: 0.0, // v43 == 1.0 -> label_21C0
        cached1: 1,
        cached1_sec: 3,
        cached1_w: 2.0, // v43 <= 0.0 -> label_4588
        uniform_shadow_tex: true,
        ..base_scene
    });

    // 9. Contact-shadow-only path (s46 == 0x1FF -> label_1B80 -> label_6660) for capsule (ltype=2) AND point (ltype=0)
    push(SceneCfg {
        l0: LightCfg { ltype: 2, shadow_id: 0x1FF, contact: true, ..base_l },
        l1: LightCfg { ltype: 0, shadow_id: 0x1FF, contact: true, ..base_l },
        decal_valid: false,
        ..base_scene
    });

    // 10. Dual/Cached with fwd_z < 0 (behind frustum -> skips 0x1C5C) + blocker_r = 0 (skips 0x3220/0x5A3C PCSS 8-tap)
    push(SceneCfg {
        l0: LightCfg { ltype: 0, shadow_id: 0, tile_slot: 0x1FF, ..base_l }, // skipped light!
        l1: LightCfg { ltype: 0, shadow_id: 1, contact: false, ..base_l },
        s0: ShadowCfg { mode: 3, fast_pcf: false, fwd_z: -1.0, blocker_r: 0.0, ..base_s },
        s1: ShadowCfg { mode: 0, fast_pcf: false, fwd_z: -1.0, blocker_r: 0.0, ..base_s },
        cached0: 0,
        cached0_sec: 2,
        cached0_w: 0.5,
        cached1: 1,
        cached1_sec: 3,
        cached1_w: 0.5,
        ..base_scene
    });

    // 11. Off-center screen corner + side-face single-shadow cube (|dir.x|>|dir.z| -> %232/%254!) + AABB partial hit
    push(SceneCfg {
        l0: LightCfg { ltype: 0, shadow_id: 0, pos: [-4.0, -3.0, 6.0], aabb: true, ..base_l },
        l1: LightCfg { ltype: 0, shadow_id: 1, pos: [4.0, 3.0, 6.0], aabb: true, ..base_l },
        s0: ShadowCfg { mode: 0, fast_pcf: true, cam_off: [12.0, 0.0, -6.5], ..base_s },
        s1: ShadowCfg { mode: 0, fast_pcf: false, precheck: false, cam_off: [0.0, 12.0, -6.5], ..base_s },
        cached0: 0,
        cached0_sec: 2,
        cached0_w: 0.5,
        aabb_count: 4,
        wg_x: 10,
        wg_y: 10,
        ..base_scene
    });

    // 13. Dual/Cached cube PCSS uniform precheck with w=0.5 (hits precheck uniform early exit in dual cube PCSS!)
    push(SceneCfg {
        l0: LightCfg { ltype: 0, shadow_id: 0, ..base_l },
        l1: LightCfg { ltype: 2, shadow_id: 1, ..base_l },
        s0: ShadowCfg { mode: 0, fast_pcf: false, precheck: true, tex_idx: 1, ..base_s },
        s1: ShadowCfg { mode: 0, fast_pcf: false, precheck: true, tex_idx: 2, cam_off: [12.0, 0.0, -6.5], ..base_s },
        cached0: 0,
        cached0_sec: 2,
        cached0_w: 0.5,
        cached1: 1,
        cached1_sec: 3,
        cached1_w: 0.5,
        uniform_shadow_tex: true,
        ..base_scene
    });

    // 14. Dual/Cached cube: centered fast_pcf=true (hits %199..%201) + centered PCSS precheck=false (hits %182..%187)
    push(SceneCfg {
        l0: LightCfg { ltype: 0, shadow_id: 0, ..base_l },
        l1: LightCfg { ltype: 0, shadow_id: 1, ..base_l },
        s0: ShadowCfg { mode: 0, fast_pcf: true, tex_idx: 1, ..base_s },
        s1: ShadowCfg { mode: 0, fast_pcf: false, precheck: false, tex_idx: 2, ..base_s },
        cached0: 0,
        cached0_sec: 2,
        cached0_w: 0.5,
        cached1: 1,
        cached1_sec: 3,
        cached1_w: 0.5,
        ..base_scene
    });

    // 15. Single shadow cube: centered ltype=2 capsule with mode=0 fast_pcf=false (hits %239) + distinct tex_idx
    push(SceneCfg {
        l0: LightCfg { ltype: 2, shadow_id: 0, ..base_l },
        l1: LightCfg { ltype: 0, shadow_id: 1, ..base_l },
        s0: ShadowCfg { mode: 0, fast_pcf: false, precheck: false, tex_idx: 2, ..base_s },
        s1: ShadowCfg { mode: 3, fast_pcf: false, precheck: false, tex_idx: 3, ..base_s },
        ..base_scene
    });

    // 12. Off-center opposite corner (hits remaining cube face directions + clip plane loop with s94 bit3=0)
    push(SceneCfg {
        l0: LightCfg { ltype: 1, shadow_id: 0, pos: [0.0, 6.0, 6.0], clip_planes: 1, ..base_l },
        l1: LightCfg { ltype: 2, shadow_id: 1, pos: [6.0, 0.0, 6.0], clip_planes: 1, ..base_l },
        s0: ShadowCfg { mode: 0, fast_pcf: true, ..base_s },
        s1: ShadowCfg { mode: 0, fast_pcf: false, precheck: true, ..base_s },
        global_flags: 0, // bit 3 = 0 -> s67 = !0 -> clip plane dot <= 0 branch!
        wg_x: 230,
        wg_y: 130,
        ..base_scene
    });

    seeds
}
