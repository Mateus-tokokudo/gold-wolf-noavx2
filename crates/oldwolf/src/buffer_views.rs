//! Buffers as storage buffer descriptors: set 1 of the second translation.
//!
//! What the driver only has an address of it reads lane by lane, however
//! uniform the address. Of a descriptor it makes scalar loads, loads of four
//! dwords and loads with the offset in the instruction, and the hardware
//! checks the range, which the translation then need not.
//!
//! Binding 0 is one array. First a descriptor for every global view slot of
//! `direct::bindless`: the memory of the buffer record at that slot, or one
//! that reads 0. Behind them the windows, for buffers bound at the root by
//! address alone: a window is 4 GiB of a Vulkan buffer from a multiple of
//! 2 GiB on, so a buffer needs few of them and a draw none of its own. The
//! push constants name the window and the byte in it (dwords 2 and 3 of the
//! root, `spirv::lower::PushWord`). A window starts 0, 4, 8 or 12 bytes in, so
//! that a root buffer in it is at a multiple of 16.
//!
//! The first set and its layout stay as they were, and so do the pipelines of
//! programs that have no set 1.

use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        Mutex, MutexGuard, OnceLock,
        atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}},
    },
};

use anyhow::{Context, Result};
use ash::vk::{self, Handle};

use crate::{direct::bindless::CANONICAL_VIEWS, gpu::Gpu, memory::Buffer, spirv::words::op};

/// An offset past the end of every window.
pub(crate) const NOWHERE: u32 = 0xFFFF_0000;

const WINDOWS: u32 = 65_536;
/// Window 0 reads 0.
const NO_WINDOW: u32 = 0;
/// Reserved null guard slots at the top of each dynamically indexed descriptor
/// table (views, set-1 windows, and heap samplers). Never allocated, so
/// `UMin(base, LIMIT - K_max) + K` (`0 <= K <= K_max < GUARD_SLOTS`) lands
/// strictly on a null descriptor for any out-of-bounds/garbage base while
/// preserving every live slot index bit-for-bit.
pub(crate) const GUARD_SLOTS: u32 = 512;
/// Exclusive upper bound on live root-buffer window indices (`1..MAX_LIVE_WINDOWS`).
pub(crate) const MAX_LIVE_WINDOWS: u32 = WINDOWS - GUARD_SLOTS;
const CHUNK_BITS: u32 = 31;
/// Of the offsets in a window's first row.
const PHASES: usize = 4;

/// Of one `Gpu`.
pub(crate) struct BufferViews {
    /// The global view slots, in front of the windows.
    slots: OnceLock<u32>,
    /// Reads 0 and takes no write. Only where a run uses the second translation.
    null: Option<Null>,
    state: Mutex<State>,
}

/// The null descriptor, with neither, or a buffer of zeros.
#[derive(Default)]
struct Null {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

struct State {
    next: u32,
    free: Vec<u32>,
    live: BTreeMap<u32, vk::DescriptorBufferInfo>,
    sets: Vec<vk::DescriptorSet>,
    /// By the layout with the first set alone.
    layouts: BTreeMap<u64, Layout>,
}

struct Layout {
    first: vk::DescriptorSetLayout,
    push_bytes: u32,
    /// The layout of set 1, and the one with both sets.
    both: Option<(vk::DescriptorSetLayout, vk::PipelineLayout)>,
    pool: vk::DescriptorPool,
}

/// The windows of a buffer, made when first asked for: window + 1 by chunk
/// and phase.
#[derive(Default)]
pub(crate) struct Windows(OnceLock<Box<[AtomicU32]>>);

impl BufferViews {
    /// `nulls`: the driver takes a null buffer for a descriptor.
    pub(crate) fn new(device: &ash::Device, memory: &vk::PhysicalDeviceMemoryProperties, nulls: bool) -> Result<Self> {
        let null = if !crate::direct::bindless::second_translation() {
            None
        } else if nulls {
            Some(Null::default())
        } else {
            // SAFETY: the memory is the buffer's own and mapped while it is written.
            Some(unsafe { Null::zeros(device, memory) }.context("null buffer")?)
        };
        Ok(Self {
            slots: OnceLock::new(),
            null,
            state: Mutex::new(State { next: NO_WINDOW + 1, free: Vec::new(), live: BTreeMap::new(), sets: Vec::new(), layouts: BTreeMap::new() }),
        })
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn slots(&self) -> u32 {
        *self.slots.get_or_init(|| CANONICAL_VIEWS)
    }
}

impl Null {
    /// What a program writes there others read, unlike with the null descriptor.
    unsafe fn zeros(device: &ash::Device, memory: &vk::PhysicalDeviceMemoryProperties) -> Result<Self> {
        let info = vk::BufferCreateInfo::default().size(16).usage(vk::BufferUsageFlags::STORAGE_BUFFER);
        // SAFETY: of the caller.
        unsafe {
            let buffer = device.create_buffer(&info, None)?;
            let needs = device.get_buffer_memory_requirements(buffer);
            let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let kind = (0..memory.memory_type_count)
                .find(|&i| needs.memory_type_bits >> i & 1 != 0 && memory.memory_types[i as usize].property_flags.contains(host))
                .context("no host memory")?;
            let allocated = device.allocate_memory(
                &vk::MemoryAllocateInfo::default().allocation_size(needs.size).memory_type_index(kind),
                None,
            )?;
            let mapped = device.map_memory(allocated, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?;
            mapped.cast::<u8>().write_bytes(0, needs.size as usize);
            device.unmap_memory(allocated);
            device.bind_buffer_memory(buffer, allocated, 0)?;
            Ok(Self { buffer, memory: allocated })
        }
    }

    fn info(&self) -> vk::DescriptorBufferInfo {
        let range = if self.buffer == vk::Buffer::null() { vk::WHOLE_SIZE } else { 4 };
        vk::DescriptorBufferInfo::default().buffer(self.buffer).range(range)
    }
}

/// `size` bytes at `offset` of `buffer`; None if they are none.
pub(crate) fn describe(buffer: &Buffer, offset: u64, size: u64) -> Option<vk::DescriptorBufferInfo> {
    let range = size.min(buffer.size.checked_sub(offset)?).min(u64::from(u32::MAX));
    (range != 0).then(|| vk::DescriptorBufferInfo::default().buffer(buffer.handle).offset(offset).range(range))
}

/// Dword `dword` of the root buffer at `address` in the push constants: the
/// halves of the address, the index of its window, and where it is in there.
pub(crate) fn root_word(gpu: &Gpu, buffer: Option<&Buffer>, address: u64, dword: u32) -> u32 {
    match dword {
        0 => address as u32,
        1 => (address >> 32) as u32,
        _ => {
            let (window, start) = buffer
                .and_then(|buffer| {
                    let offset = address.checked_sub(buffer.address).filter(|&offset| offset < buffer.size)?;
                    buffer.windows.find(gpu, buffer, offset)
                })
                .unwrap_or((NO_WINDOW, NOWHERE));
            if dword == 2 { gpu.buffer_views.slots() + window } else { start }
        }
    }
}

/// Which window has the byte `offset`: (chunk, phase, start of the window).
fn window_of(offset: u64) -> (usize, usize, u64) {
    let (chunk, phase) = (offset >> CHUNK_BITS, offset >> 2 & 3);
    (chunk as usize, phase as usize, (chunk << CHUNK_BITS) + phase * 4)
}

impl Windows {
    fn find(&self, gpu: &Gpu, buffer: &Buffer, offset: u64) -> Option<(u32, u32)> {
        let (chunk, phase, base) = window_of(offset);
        let all = self.0.get_or_init(|| {
            let chunks = buffer.size.div_ceil(1 << CHUNK_BITS) as usize;
            (0..chunks * PHASES).map(|_| AtomicU32::new(0)).collect()
        });
        let known = &all[chunk * PHASES + phase];
        let window = match known.load(Acquire) {
            0 => {
                let info = describe(buffer, base, u64::from(NOWHERE))?;
                gpu.buffer_views.take(gpu, known, info)?
            }
            window => window - 1,
        };
        Some((window, (offset - base) as u32))
    }

    /// Gives the windows of a buffer back that no work uses any more.
    pub(crate) fn release(&mut self, gpu: &Gpu) {
        let Some(all) = self.0.take() else { return };
        let nothing = gpu.buffer_views.nothing().unwrap_or_default();
        let mut state = gpu.buffer_views.state();
        for window in all.iter().map(|window| window.load(Relaxed)).filter(|&window| window != 0) {
            state.live.remove(&(window - 1));
            state.free.push(window - 1);
            // A read of a branch no lane takes can come here with any index.
            for &set in &state.sets {
                // SAFETY: no work uses this window.
                unsafe { write(&gpu.device, set, gpu.buffer_views.slots() + window - 1, &[nothing]) };
            }
        }
    }
}

impl BufferViews {
    /// A window with `info`, published in `known`.
    fn take(&self, gpu: &Gpu, known: &AtomicU32, info: vk::DescriptorBufferInfo) -> Option<u32> {
        let mut state = self.state();
        if let window @ 1.. = known.load(Relaxed) {
            return Some(window - 1);
        }
        let window = match state.free.pop() {
            Some(window) => window,
            None if state.next < MAX_LIVE_WINDOWS => {
                state.next += 1;
                state.next - 1
            }
            None => {
                static FULL: OnceLock<()> = OnceLock::new();
                FULL.get_or_init(|| eprintln!("oldwolf buffer windows full | {WINDOWS} in use, further root buffers read 0"));
                return None;
            }
        };
        state.live.insert(window, info);
        for &set in &state.sets {
            // SAFETY: no work uses this window.
            unsafe { write(&gpu.device, set, self.slots() + window, &[info]) };
        }
        known.store(window + 1, Release);
        Some(window)
    }
}

/// SAFETY: no work uses these descriptors, and nobody writes them now.
unsafe fn write(device: &ash::Device, set: vk::DescriptorSet, first: u32, infos: &[vk::DescriptorBufferInfo]) {
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_array_element(first)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(infos);
    // SAFETY: as above.
    unsafe { device.update_descriptor_sets(&[write], &[]) };
}

/// Set 1 and its layout beside a layout without, for who binds it. A program
/// is bound with the plain layout all over the recorder, so this takes no lock.
struct Entry {
    plain: AtomicU64,
    both: AtomicU64,
    set: AtomicU64,
}

static ENTRIES: [Entry; 64] =
    [const { Entry { plain: AtomicU64::new(0), both: AtomicU64::new(0), set: AtomicU64::new(0) } }; 64];

fn entry(plain: vk::PipelineLayout) -> Option<&'static Entry> {
    ENTRIES.iter().find(|entry| entry.plain.load(Acquire) == plain.as_raw())
}

/// Whether a module reads or writes set 1.
pub(crate) fn used_by(words: &[u32]) -> bool {
    let mut rest = words.get(5..).unwrap_or_default();
    while let Some(&header) = rest.first() {
        match (header as u16, &rest[1..]) {
            (op::DECORATE, [_, 34, 1, ..]) => return true,
            (op::FUNCTION, _) => return false,
            _ => {}
        }
        rest = rest.get((header >> 16).max(1) as usize..).unwrap_or_default();
    }
    false
}

/// `OLDWOLF_V4_BOUND=0`: the tables are indexed as the translation wrote it.
/// Otherwise no index of a program with a set 1 leaves its table.
///
/// The hardware's scalar loads take no notice of which lanes run. A branch no
/// lane takes still reads its descriptors, by an index that is whatever the
/// register held, and what it loads through a buffer descriptor from there is
/// read from any address. (By address alone a lane's load would not run.)
/// So the first lane's index goes to a scalar register and is bounded there.
/// (By that lane's number: what the driver makes of BroadcastFirst in a pixel
/// shader is a vector register again.)
/// The last descriptor of set 1 is never a window's.
pub(crate) fn bound_tables(words: &mut Vec<u32>, slots: u32, samplers: u32) -> usize {
    bound_impl(words, slots, samplers, false).0
}

pub(crate) fn bound_uniform_tables(words: &mut Vec<u32>, slots: u32, samplers: u32) -> usize {
    bound_impl(words, slots, samplers, true).1
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
enum BaseClampGroup {
    Set0Views,
    Set1Buffers,
    SharedViews,
    Samplers,
}

/// Compute-only table-base clamping (`BOUND_BASE_CLAMP`).
///
/// For each proven push-constant-uniform descriptor table base accessed at
/// `>= 2` distinct constant offsets `0 <= K <= K_max < GUARD_SLOTS` (including
/// untaken branches), emits a single `safe_base = UMin(base, LIMIT - K_max)` at
/// `base`'s definition and replaces each `base + K` with `safe_base + K`.
///
/// Rules:
/// - Skips modules containing `OpConvertUToPtr` (hybrid 64-bit PSB + Set 1
///   shaders whose SGPRs are already saturated, keeping zero new scratch).
/// - Shares one clamp against `slots - 1` when a base indexes both Set 0 views
///   and Set 1 buffers (valid because a Set 0 base is always a global view
///   table `< slots - GUARD_SLOTS`, never a root window `>= slots`, and
///   `[slots - GUARD_SLOTS .. slots)` is null in both sets).
/// - Dynamic samplers clamp against `samplers - constant_samplers - 1`, keeping
///   live constant samplers `[samplers - constant_samplers .. samplers)` and
///   live heap samplers `[0 .. samplers - constant_samplers - GUARD_SLOTS)`
///   strictly disjoint from the 512-slot null guard zone.
/// - Any site with `K >= GUARD_SLOTS`, non-constant offset, `NonUniform`
///   decoration, or unproven base is left on the exact `build-245` path.
///
/// Returns `(total_sites, saved_broadcasts, base_clamped_sites)`.
pub(crate) fn bound_base_clamp_tables(
    words: &mut Vec<u32>,
    slots: u32,
    samplers: u32,
    constant_samplers: u32,
    prove_uniform: bool,
) -> (usize, usize, usize) {
    const EXT_INST_IMPORT: u16 = 11;
    const BROADCAST: u32 = 337;
    const BALLOT: u32 = 339;
    const BALLOT_FIND_LSB: u32 = 343;
    const UMIN: u32 = 38;
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("OLDWOLF_V4_BOUND").is_none_or(|v| v != "0")) || !used_by(words) {
        return (0, 0, 0);
    }
    if slots <= GUARD_SLOTS || samplers <= constant_samplers + GUARD_SLOTS {
        let (sites, saved) = bound_impl(words, slots, samplers, prove_uniform);
        return (sites, saved, 0);
    }
    let all: Vec<&[u32]> = {
        let mut rest = &words[5..];
        std::iter::from_fn(|| {
            let len = (*rest.first()? >> 16).max(1) as usize;
            let (one, more) = rest.split_at_checked(len)?;
            rest = more;
            Some(one)
        })
        .collect()
    };
    let code = |one: &[u32]| one[0] as u16;
    // General structural rule: leave hybrid PhysicalStorageBuffer (OpConvertUToPtr)
    // shaders on the standard path to avoid SGPR/scratch pressure.
    if all.iter().any(|one| code(one) == op::CONVERT_U_TO_PTR) {
        let (sites, saved) = bound_impl(words, slots, samplers, prove_uniform);
        return (sites, saved, 0);
    }

    let (mut set, mut binding) = (BTreeMap::new(), BTreeMap::new());
    let mut apart = std::collections::HashSet::new();
    let mut fixed = std::collections::HashSet::new();
    let mut const_u: HashMap<u32, u32> = HashMap::new();
    let mut cval_u: HashMap<u32, u32> = HashMap::new();
    let mut defs: HashMap<u32, &[u32]> = HashMap::new();
    let (mut uint, mut glsl, mut boolean, mut yes, mut mask) = (None, None, None, None, None);
    let mut ballot = false;

    for &one in &all {
        match (code(one), &one[1..]) {
            (op::DECORATE, [id, 34, value]) => { set.insert(*id, *value); }
            (op::DECORATE, [id, 33, value]) => { binding.insert(*id, *value); }
            (op::DECORATE, [id, 5300]) => { apart.insert(*id); }
            (17, [64]) => ballot = true,
            (20, [id]) => boolean = Some(*id),
            (21, [id, 32, 0]) => uint = Some(*id),
            (23, [id, of, 4]) if Some(*of) == uint => mask = Some(*id),
            (41, [_, id]) => yes = Some(*id),
            (EXT_INST_IMPORT, [id, name @ ..]) if name.first() == Some(&u32::from_le_bytes(*b"GLSL")) => glsl = Some(*id),
            (43, [ty, id, value]) if Some(*ty) == uint => {
                fixed.insert(*id);
                const_u.insert(*id, *value);
                cval_u.insert(*id, *value);
            }
            (43 | 44, [_, id, ..]) => { fixed.insert(*id); }
            _ => {}
        }
        if let Some(u) = uint
            && let [ty, id, a, b] = &one[1..]
            && *ty == u
            && let (Some(&x), Some(&y)) = (cval_u.get(a), cval_u.get(b))
        {
            let folded = match code(one) {
                op::SHIFT_RIGHT_LOGICAL if y < 32 => Some(x >> y),
                op::SHIFT_LEFT_LOGICAL if y < 32 => Some(x << y),
                op::I_ADD => Some(x.wrapping_add(y)),
                op::I_SUB => Some(x.wrapping_sub(y)),
                _ => None,
            };
            if let Some(v) = folded {
                cval_u.insert(*id, v);
            }
        }
        if one.len() >= 3
            && !matches!(
                code(one),
                5 | 6 | 7 | 15 | 16 | 17 | 56 | 62 | 71 | 72 | 224 | 225 | 246 | 247 | 248 | 249 | 250 | 253
            )
        {
            defs.insert(one[2], one);
        }
    }
    let (Some(uint), Some(glsl)) = (uint, glsl) else { return (0, 0, 0) };

    let mut uniform = UniformIndices::default();
    for &one in &all {
        uniform.observe(one, uint, &fixed);
    }

    let table_kind = |variable: &u32| -> Option<(u8, u32)> {
        match (set.get(variable)?, binding.get(variable)?) {
            (1, 0) => Some((1, slots + WINDOWS - 1)),
            (0, 3) => Some((2, samplers - 1)),
            (0, 1 | 2 | 4 | 5) => Some((0, slots - 1)),
            _ => None,
        }
    };

    let split_base_k = |index: u32| -> Option<(u32, u32)> {
        if !uniform.values.contains(&index) || cval_u.contains_key(&index) {
            return None;
        }
        if let Some(&w) = defs.get(&index)
            && code(w) == op::I_ADD
            && let [_, _, a, b] = &w[1..]
        {
            if let Some(&k) = cval_u.get(b)
                && uniform.values.contains(a)
                && !cval_u.contains_key(a)
            {
                return Some((*a, k));
            }
            if let Some(&k) = cval_u.get(a)
                && uniform.values.contains(b)
                && !cval_u.contains_key(b)
            {
                return Some((*b, k));
            }
        }
        Some((index, 0))
    };

    // Pass 1: record which tables each uniform base touches across ALL blocks
    // (including branches that may not execute at run time).
    let mut base_tables: HashMap<u32, u8> = HashMap::new();
    let mut in_body = false;
    for &one in &all {
        in_body |= code(one) == op::FUNCTION;
        if !in_body { continue; }
        if let (op::ACCESS_CHAIN | 66, [_, chain, base, index, ..]) = (code(one), &one[1..])
            && let Some((tk, _)) = table_kind(base)
            && !fixed.contains(index)
            && !apart.contains(index)
            && !apart.contains(chain)
            && let Some((b_id, k_val)) = split_base_k(*index)
            && k_val < GUARD_SLOTS
        {
            *base_tables.entry(b_id).or_default() |= 1 << tk;
        }
    }

    let sampler_base_limit = samplers - constant_samplers - 1;
    let group_for = |b_id: u32, tk: u8| -> (BaseClampGroup, u32) {
        if tk == 2 {
            return (BaseClampGroup::Samplers, sampler_base_limit);
        }
        let mask_bits = base_tables.get(&b_id).copied().unwrap_or(0);
        if (mask_bits & 0b011) == 0b011 {
            (BaseClampGroup::SharedViews, slots - 1)
        } else if tk == 0 {
            (BaseClampGroup::Set0Views, slots - 1)
        } else {
            (BaseClampGroup::Set1Buffers, slots + WINDOWS - 1)
        }
    };

    // Pass 2: collect all distinct eligible constant offsets K (< GUARD_SLOTS)
    // and K_max per (base_id, group_kind, limit) over the entire function.
    let mut group_ks: BTreeMap<(u32, BaseClampGroup, u32), std::collections::HashSet<u32>> = BTreeMap::new();
    in_body = false;
    for &one in &all {
        in_body |= code(one) == op::FUNCTION;
        if !in_body { continue; }
        if let (op::ACCESS_CHAIN | 66, [_, chain, base, index, ..]) = (code(one), &one[1..])
            && let Some((tk, _)) = table_kind(base)
            && !fixed.contains(index)
            && !apart.contains(index)
            && !apart.contains(chain)
            && let Some((b_id, k_val)) = split_base_k(*index)
            && k_val < GUARD_SLOTS
        {
            let (grp, lim) = group_for(b_id, tk);
            group_ks.entry((b_id, grp, lim)).or_default().insert(k_val);
        }
    }

    let mut active_groups: BTreeMap<(u32, BaseClampGroup, u32), u32> = BTreeMap::new();
    for (gkey, ks) in group_ks {
        let k_max = ks.iter().copied().max().unwrap_or(0);
        if k_max > 0 && ks.len() >= 2 && k_max < GUARD_SLOTS {
            active_groups.insert(gkey, k_max);
        }
    }
    if active_groups.is_empty() {
        let (sites, saved) = bound_impl(words, slots, samplers, prove_uniform);
        return (sites, saved, 0);
    }

    let mut next = words[3];
    let mut alloc_id = || { next += 1; next - 1 };
    let mut val_to_const: HashMap<u32, u32> = const_u.iter().map(|(&id, &v)| (v, id)).collect();
    let mut new_consts: Vec<(u32, u32)> = Vec::new();
    let mut get_const = |val: u32, alloc: &mut dyn FnMut() -> u32| -> u32 {
        if let Some(&cid) = val_to_const.get(&val) {
            return cid;
        }
        let cid = alloc();
        val_to_const.insert(val, cid);
        new_consts.push((val, cid));
        cid
    };

    let mut safe_bases: HashMap<(u32, BaseClampGroup, u32), u32> = HashMap::new();
    let mut need_at_def: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    for (&(b_id, grp, lim), &k_max) in &active_groups {
        let lim_cid = get_const(lim - k_max, &mut alloc_id);
        let sb = alloc_id();
        safe_bases.insert((b_id, grp, lim), sb);
        need_at_def.entry(b_id).or_default().push((lim_cid, sb));
    }

    let scope = alloc_id();
    let mut types = Vec::new();
    let mask = mask.unwrap_or_else(|| { let m = alloc_id(); types.extend([4 << 16 | 23, m, uint, 4]); m });
    let yes = yes.unwrap_or_else(|| {
        let b = boolean.unwrap_or_else(|| { let b = alloc_id(); types.extend([2 << 16 | 20, b]); b });
        let y = alloc_id();
        types.extend([3 << 16 | 41, b, y]);
        y
    });

    let (mut body, mut marks) = (Vec::new(), Vec::new());
    let (mut sites, mut saved, mut base_clamped) = (0usize, 0usize, 0usize);
    let mut emitted_bases = 0usize;
    let total_bases = safe_bases.len();
    let mut lane = None;
    let mut known_fallback: HashMap<(u32, u32, bool), u32> = HashMap::new();
    let mut known_base_k: HashMap<((u32, BaseClampGroup, u32), u32), u32> = HashMap::new();
    let mut pending_after_phi: Vec<[u32; 7]> = Vec::new();
    in_body = false;

    for &one in &all {
        in_body |= code(one) == op::FUNCTION;
        if !in_body { continue; }
        let c = code(one);
        if !matches!(c, 245 | 248 | 59) && !pending_after_phi.is_empty() {
            for em in pending_after_phi.drain(..) {
                body.extend(em);
            }
        }
        if c == 248 {
            known_fallback.clear();
            known_base_k.clear();
            lane = None;
        }
        if let (op::ACCESS_CHAIN | 66, [ty, chain, base, index, more @ ..]) = (c, &one[1..])
            && let Some((tk, fallback_lim)) = table_kind(base)
            && !fixed.contains(index)
        {
            let lanes = apart.contains(index) || apart.contains(chain);
            let matched = if !lanes
                && let Some((b_id, k_val)) = split_base_k(*index)
                && k_val < GUARD_SLOTS
            {
                let (grp, lim) = group_for(b_id, tk);
                let gkey = (b_id, grp, lim);
                safe_bases.get(&gkey).copied().map(|sb| (gkey, sb, k_val))
            } else {
                None
            };
            if let Some((gkey, sb, k_val)) = matched {
                let bounded = *known_base_k.entry((gkey, k_val)).or_insert_with(|| {
                    if k_val == 0 {
                        sb
                    } else {
                        let k_cid = get_const(k_val, &mut alloc_id);
                        let res = alloc_id();
                        body.extend([5 << 16 | u32::from(op::I_ADD), uint, res, sb, k_cid]);
                        res
                    }
                });
                body.extend([one[0], *ty, *chain, *base, bounded]);
                body.extend(more);
                sites += 1;
                base_clamped += 1;
                continue;
            }
            // Fallback: exact build-245 per-site bound.
            let lim_cid = get_const(fallback_lim, &mut alloc_id);
            let bounded = *known_fallback.entry((*index, fallback_lim, lanes)).or_insert_with(|| {
                let mut from = *index;
                if !lanes && prove_uniform && uniform.values.contains(index) {
                    saved += 1;
                } else if !lanes {
                    let lane = *lane.get_or_insert_with(|| {
                        let (running, lane) = (alloc_id(), alloc_id());
                        body.extend([5 << 16 | BALLOT, mask, running, scope, yes]);
                        body.extend([5 << 16 | BALLOT_FIND_LSB, uint, lane, scope, running]);
                        lane
                    });
                    from = alloc_id();
                    body.extend([6 << 16 | BROADCAST, uint, from, scope, *index, lane]);
                }
                let bounded = alloc_id();
                body.extend([7 << 16 | 12, uint, bounded, glsl, UMIN, from, lim_cid]);
                if lanes {
                    marks.extend([3 << 16 | u32::from(op::DECORATE), bounded, 5300]);
                }
                bounded
            });
            body.extend([one[0], *ty, *chain, *base, bounded]);
            body.extend(more);
            sites += 1;
            continue;
        }
        body.extend(one);
        if one.len() >= 3
            && !matches!(c, 5 | 6 | 7 | 15 | 16 | 17 | 56 | 62 | 71 | 72 | 224 | 225 | 246 | 247 | 248 | 249 | 250 | 253)
            && let Some(emits) = need_at_def.get(&one[2])
        {
            for &(lim_cid, sb) in emits {
                let em = [7 << 16 | 12, uint, sb, glsl, UMIN, one[2], lim_cid];
                emitted_bases += 1;
                if c == 245 {
                    pending_after_phi.push(em);
                } else {
                    body.extend(em);
                }
            }
        }
    }
    if sites == 0 || emitted_bases != total_bases {
        let (sites, saved) = bound_impl(words, slots, samplers, prove_uniform);
        return (sites, saved, 0);
    }

    let mut out = words[..5].to_vec();
    out.extend([2 << 16 | 17, 61]);
    if !ballot {
        out.extend([2 << 16 | 17, 64]);
    }
    let mut marked = false;
    for &one in all.iter().take_while(|one| code(one) != op::FUNCTION) {
        if code(one) == op::DECORATE && !marked {
            marked = true;
            out.append(&mut marks);
        }
        out.extend(one);
    }
    out.append(&mut types);
    out.extend([4 << 16 | 43, uint, scope, 3]);
    for (val, cid) in new_consts {
        out.extend([4 << 16 | 43, uint, cid, val]);
    }
    out.append(&mut body);
    out[3] = next;
    *words = out;
    (sites, saved, base_clamped)
}

// Only a uint at a constant path into the push block, constants and pure
// 32-bit arithmetic on those values. In particular no inferred uniformity
// from descriptor decorations, storage loads, subgroup ops or control flow.
#[derive(Default)]
struct UniformIndices {
    push: std::collections::HashSet<u32>,
    pointers: std::collections::HashSet<u32>,
    values: std::collections::HashSet<u32>,
    shifts: std::collections::HashSet<u32>,
}

impl UniformIndices {
    fn observe(&mut self, inst: &[u32], uint: u32, fixed: &std::collections::HashSet<u32>) {
        let binary = |op| matches!(op, op::I_ADD | op::I_SUB | op::I_MUL |
            op::BITWISE_OR | op::BITWISE_XOR | op::BITWISE_AND);
        match (inst[0] as u16, &inst[1..]) {
            (op::VARIABLE, [_, id, 9]) => { self.push.insert(*id); }
            (op::CONSTANT, [ty, id, value]) if *ty == uint => {
                self.values.insert(*id);
                if *value < 32 { self.shifts.insert(*id); }
            }
            (op::ACCESS_CHAIN | 66, [_, id, base, path @ ..])
                if self.push.contains(base) && path.iter().all(|i| fixed.contains(i)) => {
                self.pointers.insert(*id);
            }
            (op::LOAD, [ty, id, ptr]) if *ty == uint && self.pointers.contains(ptr) => {
                self.values.insert(*id);
            }
            (code, [ty, id, a, b]) if *ty == uint && self.values.contains(a)
                && ((binary(code) && self.values.contains(b))
                    || (matches!(code, op::SHIFT_RIGHT_LOGICAL | op::SHIFT_LEFT_LOGICAL)
                        && self.shifts.contains(b))) => {
                self.values.insert(*id);
            }
            _ => {}
        }
    }
}

fn bound_impl(words: &mut Vec<u32>, slots: u32, samplers: u32, prove: bool) -> (usize, usize) {
    const EXT_INST_IMPORT: u16 = 11;
    const BROADCAST: u32 = 337;
    const BALLOT: u32 = 339;
    const BALLOT_FIND_LSB: u32 = 343;
    const UMIN: u32 = 38;
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("OLDWOLF_V4_BOUND").is_none_or(|v| v != "0")) || !used_by(words) {
        return (0, 0);
    }
    let all: Vec<&[u32]> = {
        let mut rest = &words[5..];
        std::iter::from_fn(|| {
            let len = (*rest.first()? >> 16).max(1) as usize;
            let (one, more) = rest.split_at_checked(len)?;
            rest = more;
            Some(one)
        }).collect()
    };
    let code = |one: &[u32]| one[0] as u16;
    let (mut set, mut binding) = (BTreeMap::new(), BTreeMap::new());
    let mut apart = std::collections::HashSet::new();
    let mut fixed = std::collections::HashSet::new();
    let (mut uint, mut glsl, mut boolean, mut yes, mut mask) = (None, None, None, None, None);
    let mut ballot = false;
    for one in &all {
        match (code(one), &one[1..]) {
            (op::DECORATE, [id, 34, value]) => { set.insert(*id, *value); }
            (op::DECORATE, [id, 33, value]) => { binding.insert(*id, *value); }
            (op::DECORATE, [id, 5300]) => { apart.insert(*id); }
            (17, [64]) => ballot = true,
            (20, [id]) => boolean = Some(*id),
            (21, [id, 32, 0]) => uint = Some(*id),
            (23, [id, of, 4]) if Some(*of) == uint => mask = Some(*id),
            (41, [_, id]) => yes = Some(*id),
            (EXT_INST_IMPORT, [id, name @ ..]) if name.first() == Some(&u32::from_le_bytes(*b"GLSL")) => glsl = Some(*id),
            (43 | 44, [_, id, ..]) => { fixed.insert(*id); }
            (op::FUNCTION, _) => break,
            _ => {}
        }
    }
    let (Some(uint), Some(glsl)) = (uint, glsl) else { return (0, 0) };
    let last = |variable: &u32| match (set.get(variable)?, binding.get(variable)?) {
        (1, 0) => Some(slots + WINDOWS - 1),
        (0, 3) => Some(samplers - 1),
        (0, 1 | 2 | 4 | 5) => Some(slots - 1),
        _ => None,
    };
    let mut next = words[3];
    let mut id = || { next += 1; next - 1 };
    let mut limits: BTreeMap<u32, u32> = BTreeMap::new();
    let scope = id();
    let mut types = Vec::new();
    let mask = mask.unwrap_or_else(|| { let mask = id(); types.extend([4 << 16 | 23, mask, uint, 4]); mask });
    let yes = yes.unwrap_or_else(|| {
        let boolean = boolean.unwrap_or_else(|| { let boolean = id(); types.extend([2 << 16 | 20, boolean]); boolean });
        let yes = id();
        types.extend([3 << 16 | 41, boolean, yes]);
        yes
    });
    let (mut body, mut marks, mut head) = (Vec::new(), Vec::new(), Vec::new());
    let (mut sites, mut in_body) = (0, false);
    // The first lane and the bounded indices by index and limit, for the rest of the block.
    let mut lane = None;
    let mut known: HashMap<(u32, u32, bool), u32> = HashMap::new();
    let mut uniform = UniformIndices::default();
    let mut saved = 0;
    for one in &all {
        if prove {
            uniform.observe(one, uint, &fixed);
        }
        in_body |= code(one) == op::FUNCTION;
        if !in_body {
            continue;
        }
        if code(one) == 248 {
            known.clear();
            lane = None;
        }
        if let (op::ACCESS_CHAIN | 66, [ty, chain, base, index, more @ ..]) = (code(one), &one[1..])
            && let Some(last) = last(base)
            && !fixed.contains(index)
        {
            let limit = *limits.entry(last).or_insert_with(&mut id);
            // Each lane its own: the driver goes through them one by one.
            let lanes = apart.contains(index) || apart.contains(chain);
            let bounded = *known.entry((*index, last, lanes)).or_insert_with(|| {
                let mut from = *index;
                // Same uint for any possible first active lane. The UMin
                // below remains mandatory even for a push-constant index.
                if !lanes && uniform.values.contains(index) {
                    saved += 1;
                } else if !lanes {
                    let lane = *lane.get_or_insert_with(|| {
                        let (running, lane) = (id(), id());
                        body.extend([5 << 16 | BALLOT, mask, running, scope, yes]);
                        body.extend([5 << 16 | BALLOT_FIND_LSB, uint, lane, scope, running]);
                        lane
                    });
                    from = id();
                    body.extend([6 << 16 | BROADCAST, uint, from, scope, *index, lane]);
                }
                let bounded = id();
                body.extend([7 << 16 | 12, uint, bounded, glsl, UMIN, from, limit]);
                if lanes {
                    marks.extend([3 << 16 | u32::from(op::DECORATE), bounded, 5300]);
                }
                bounded
            });
            body.extend([one[0], *ty, *chain, *base, bounded]);
            body.extend(more);
            sites += 1;
        } else {
            body.extend(*one);
        }
    }
    if sites == 0 {
        return (0, 0);
    }
    let mut out = words[..5].to_vec();
    out.extend([2 << 16 | 17, 61]);
    if !ballot {
        out.extend([2 << 16 | 17, 64]);
    }
    let mut marked = false;
    for one in all.iter().take_while(|one| code(one) != op::FUNCTION) {
        if code(one) == op::DECORATE && !marked {
            marked = true;
            out.append(&mut marks);
        }
        head.extend(*one);
        out.append(&mut head);
    }
    out.append(&mut types);
    out.extend([4 << 16 | 43, uint, scope, 3]);
    for (&last, &limit) in &limits {
        out.extend([4 << 16 | 43, uint, limit, last]);
    }
    out.append(&mut body);
    out[3] = next;
    *words = out;
    (sites, saved)
}

impl BufferViews {
    /// Same tables and clamps, returning the number of broadcasts removed.
    pub(crate) fn bound_uniform(&self, words: &mut Vec<u32>) -> usize {
        bound_impl(words, self.slots(), crate::direct::bindless::SAMPLER_SLOTS, true).1
    }

    /// Compute-only table-base clamping (`BOUND_BASE_CLAMP`): clamps each proven
    /// push-constant table base once to `LIMIT - K_max` instead of per-slot
    /// `UMin(base + K, LIMIT)`, sharing one clamp when a base indexes both set 0
    /// views and set 1 buffers. Returns `(saved_bcasts, base_clamped_sites)`.
    pub(crate) fn bound_compute_base_clamp(&self, words: &mut Vec<u32>, prove_uniform: bool) -> (usize, usize) {
        let (_, saved, clamped) = bound_base_clamp_tables(
            words,
            self.slots(),
            crate::direct::bindless::SAMPLER_SLOTS,
            crate::direct::bindless::CONSTANT_SAMPLERS,
            prove_uniform,
        );
        (saved, clamped)
    }

    /// [`bound_tables`] for the sets of this device.
    pub(crate) fn bound(&self, words: &mut Vec<u32>) {
        bound_tables(words, self.slots(), crate::direct::bindless::SAMPLER_SLOTS);
    }

    /// `plain` is a layout of the first set alone, with `views` global view slots.
    pub(crate) fn note_layout(&self, plain: vk::PipelineLayout, first: vk::DescriptorSetLayout, push_bytes: u32, views: u32) {
        self.slots.get_or_init(|| views);
        if let Some(old) = entry(plain) {
            // Of a device that is gone, whose handle came back.
            old.plain.store(0, Release);
        }
        self.state().layouts.insert(plain.as_raw(), Layout { first, push_bytes, both: None, pool: vk::DescriptorPool::null() });
    }

    /// The layout for a pipeline of `modules`, whose first set `plain` has.
    pub(crate) fn layout_for(&self, gpu: &Gpu, plain: vk::PipelineLayout, modules: &[&[u32]]) -> Result<vk::PipelineLayout> {
        if modules.iter().any(|words| used_by(words)) { Ok(self.both(gpu, plain)?.1) } else { Ok(plain) }
    }

    /// The layout of set 1, and `plain` with it.
    fn both(&self, gpu: &Gpu, plain: vk::PipelineLayout) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout)> {
        let device = &gpu.device;
        let mut state = self.state();
        let known = state.layouts.get_mut(&plain.as_raw()).context("a layout set 1 was never told of")?;
        if let Some(both) = known.both {
            return Ok(both);
        }
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(self.slots() + WINDOWS)
            .stage_flags(vk::ShaderStageFlags::ALL)];
        use vk::DescriptorBindingFlags as F;
        let flags = [F::UPDATE_AFTER_BIND | F::PARTIALLY_BOUND | F::UPDATE_UNUSED_WHILE_PENDING];
        let mut flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let entry = ENTRIES.iter().find(|entry| {
            // Taken by whoever turns the 0 into something no layout is.
            entry.plain.compare_exchange(0, u64::MAX, Acquire, Relaxed).is_ok()
        }).context("too many layouts with a set 1")?;
        // SAFETY: the infos outlive the calls.
        let made = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                    .bindings(&bindings)
                    .push_next(&mut flags),
                None,
            )
            .and_then(|own| {
                let sets = [known.first, own];
                let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).size(known.push_bytes)];
                let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&ranges);
                match device.create_pipeline_layout(&info, None) {
                    Ok(layout) => Ok((own, layout)),
                    Err(error) => {
                        device.destroy_descriptor_set_layout(own, None);
                        Err(error)
                    }
                }
            })
        };
        match made {
            Ok(both) => {
                entry.both.store(both.1.as_raw(), Relaxed);
                entry.set.store(0, Relaxed);
                entry.plain.store(plain.as_raw(), Release);
                known.both = Some(both);
                Ok(both)
            }
            Err(error) => {
                entry.plain.store(0, Release);
                Err(error).context("layout of the buffer views")
            }
        }
    }

    pub(crate) fn capture_sets(&self, plain: vk::PipelineLayout)
        -> Option<([vk::DescriptorSetLayout; 2], vk::DescriptorSet)> {
        let state = self.state();
        let layout = state.layouts.get(&plain.as_raw())?;
        let set = entry(plain)?.set.load(Acquire);
        (set != 0).then_some(([layout.first, layout.both?.0], vk::DescriptorSet::from_raw(set)))
    }

    pub(crate) fn capture_window(&self, slot: u32) -> Option<vk::DescriptorBufferInfo> {
        self.state().live.get(&slot.checked_sub(self.slots())?).copied()
    }

    /// Set 1 for the first set of `plain`, with nothing in it but the windows.
    /// None in a run without the second translation.
    pub(crate) fn make_set(&self, gpu: &Gpu, plain: vk::PipelineLayout) -> Result<Option<vk::DescriptorSet>> {
        let Some(null) = &self.null else { return Ok(None) };
        let device = &gpu.device;
        let (own, _) = self.both(gpu, plain)?;
        let count = self.slots() + WINDOWS;
        let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: count }];
        // SAFETY: the set is new, so no work and no other thread uses it.
        let (pool, set) = unsafe {
            let pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )?;
            let sets = [own];
            let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&sets);
            let set = match device.allocate_descriptor_sets(&info) {
                Ok(sets) => sets[0],
                Err(error) => {
                    device.destroy_descriptor_pool(pool, None);
                    return Err(error).context("set of the buffer views");
                }
            };
            let nothing = vec![null.info(); 65_536];
            for first in (0..count).step_by(nothing.len()) {
                write(device, set, first, &nothing[..nothing.len().min((count - first) as usize)]);
            }
            (pool, set)
        };
        let mut state = self.state();
        for (&window, &info) in &state.live {
            // SAFETY: as above.
            unsafe { write(device, set, self.slots() + window, &[info]) };
        }
        state.sets.push(set);
        state.layouts.get_mut(&plain.as_raw()).context("the layout went away")?.pool = pool;
        entry(plain).context("the layout went away")?.set.store(set.as_raw(), Release);
        println!("oldwolf buffer views | slots={} windows={WINDOWS}", self.slots());
        Ok(Some(set))
    }

    /// What stands at a slot without a buffer.
    pub(crate) fn nothing(&self) -> Option<vk::DescriptorBufferInfo> {
        self.null.as_ref().map(Null::info)
    }

    /// Before `plain` is destroyed. SAFETY: no work uses the set or the
    /// pipelines made with its layout.
    pub(crate) unsafe fn forget(&self, device: &ash::Device, plain: vk::PipelineLayout) {
        let mut state = self.state();
        if let Some(entry) = entry(plain) {
            let set = vk::DescriptorSet::from_raw(entry.set.load(Relaxed));
            state.sets.retain(|&known| known != set);
            entry.plain.store(0, Release);
        }
        if let Some(layout) = state.layouts.remove(&plain.as_raw()) {
            // SAFETY: as above.
            unsafe { layout.destroy(device) };
        }
    }

    /// SAFETY: the device is idle and about to go.
    pub(crate) unsafe fn destroy(&mut self, device: &ash::Device) {
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        for (plain, layout) in std::mem::take(&mut state.layouts) {
            if layout.both.is_some() && let Some(entry) = entry(vk::PipelineLayout::from_raw(plain)) {
                entry.plain.store(0, Release);
            }
            // SAFETY: as above.
            unsafe { layout.destroy(device) };
        }
        if let Some(null) = self.null.take() {
            // SAFETY: as above.
            unsafe {
                device.destroy_buffer(null.buffer, None);
                device.free_memory(null.memory, None);
            }
        }
    }
}

impl Layout {
    unsafe fn destroy(self, device: &ash::Device) {
        // SAFETY: of the caller. A null pool is none.
        unsafe {
            device.destroy_descriptor_pool(self.pool, None);
            if let Some((own, layout)) = self.both {
                device.destroy_pipeline_layout(layout, None);
                device.destroy_descriptor_set_layout(own, None);
            }
        }
    }
}

/// Binds the first set for programs with and without a set 1. `plain` is the
/// layout they are all pushed with: the two agree as far as it goes.
///
/// SAFETY: of `vkCmdBindDescriptorSets`.
pub(crate) unsafe fn bind(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    point: vk::PipelineBindPoint,
    plain: vk::PipelineLayout,
    first: vk::DescriptorSet,
) {
    let both = entry(plain).map(|entry| (entry.both.load(Relaxed), entry.set.load(Acquire))).filter(|&(_, set)| set != 0);
    // SAFETY: of the caller.
    unsafe {
        match both {
            Some((layout, set)) => {
                let sets = [first, vk::DescriptorSet::from_raw(set)];
                device.cmd_bind_descriptor_sets(cmd, point, vk::PipelineLayout::from_raw(layout), 0, &sets, &[]);
            }
            None => device.cmd_bind_descriptor_sets(cmd, point, plain, 0, &[first], &[]),
        }
    }
}

/// For tests with a small first set of their own: the layout for `modules`,
/// and set 1 with what the records (32 bytes each) say of `buffers`.
#[cfg(test)]
pub(crate) fn attach(
    gpu: &Gpu,
    plain: vk::PipelineLayout,
    first: vk::DescriptorSetLayout,
    push_bytes: u32,
    modules: &[&[u32]],
    records: &Buffer,
    buffers: &[&Buffer],
) -> vk::PipelineLayout {
    const SLOTS: u32 = 8;
    let views = &gpu.buffer_views;
    views.note_layout(plain, first, push_bytes, SLOTS);
    let layout = views.layout_for(gpu, plain, modules).expect("layout with buffer views");
    if layout == plain {
        return layout;
    }
    let set = views.make_set(gpu, plain).expect("buffer views").expect("OLDWOLF_SPIRV_V2_TESTS");
    // SAFETY: a test's own memory, and nothing runs yet.
    let records = unsafe { std::slice::from_raw_parts(records.mapping().unwrap().as_ptr().cast::<[u32; 8]>(), SLOTS as usize) };
    for (slot, &[lo, hi, size, ..]) in records.iter().enumerate() {
        let address = u64::from(hi) << 32 | u64::from(lo);
        let known = buffers.iter().find(|b| b.address != 0 && (b.address..b.address + b.size).contains(&address));
        if let Some(info) = known.and_then(|b| describe(b, address - b.address, u64::from(size))) {
            // SAFETY: as above.
            unsafe { write(&gpu.device, set, slot as u32, &[info]) };
        }
    }
    layout
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(path: &std::path::Path) -> Vec<u32> {
        std::fs::read(path).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    #[test]
    fn uniform_tables_only_trust_constant_push_paths() {
        let mut proof = UniformIndices::default();
        let fixed = [3, 4].into_iter().collect();
        let mut observe = |code: u16, args: &[u32]| {
            let mut inst = vec![u32::from(code) | ((args.len() as u32 + 1) << 16)];
            inst.extend(args);
            proof.observe(&inst, 1, &fixed);
        };
        observe(op::CONSTANT, &[1, 3, 0]);
        observe(op::CONSTANT, &[1, 4, 32]);
        observe(op::VARIABLE, &[2, 5, 9]);
        observe(op::ACCESS_CHAIN, &[2, 6, 5, 3, 4]);
        observe(op::LOAD, &[1, 7, 6]);
        observe(op::I_ADD, &[1, 8, 7, 4]);
        observe(op::SHIFT_RIGHT_LOGICAL, &[1, 9, 8, 3]);
        observe(op::SHIFT_RIGHT_LOGICAL, &[1, 10, 8, 4]); // undefined shift
        observe(op::VARIABLE, &[2, 11, 12]); // storage buffer
        observe(op::ACCESS_CHAIN, &[2, 12, 11, 3, 4]);
        observe(op::LOAD, &[1, 13, 12]);
        observe(op::ACCESS_CHAIN, &[2, 14, 5, 3, 13]); // unknown path
        observe(op::LOAD, &[1, 15, 14]);
        observe(op::I_ADD, &[1, 16, 8, 13]);
        observe(op::LOAD, &[1, 17, 6, 1]); // volatile
        assert_eq!(proof.values, [3, 4, 7, 8, 9].into_iter().collect());
    }

    fn count_op(words: &[u32], code: u16) -> usize {
        let mut rest = &words[5..];
        let mut n = 0;
        while let Some(&header) = rest.first() {
            n += usize::from(header as u16 == code);
            rest = &rest[(header >> 16) as usize..];
        }
        n
    }

    #[test]
    fn uniform_tables_preserve_clamps_and_varying_indices() {
        // Minimal instruction stream with one repeated uniform index, one
        // unproven index and an explicitly NonUniform chain.
        let mut module = vec![0x0723_0203, 0x10500, 0, 40, 0];
        let mut emit = |code: u16, args: &[u32]| {
            module.push((((args.len() + 1) as u32) << 16) | u32::from(code));
            module.extend(args);
        };
        emit(11, &[2, u32::from_le_bytes(*b"GLSL")]);
        emit(71, &[10, 34, 1]);
        emit(71, &[10, 33, 0]);
        emit(71, &[25, 5300]);
        emit(21, &[1, 32, 0]);
        emit(43, &[1, 3, 0]);
        emit(59, &[4, 5, 9]);
        emit(54, &[1, 6, 0, 7]);
        emit(248, &[8]);
        emit(65, &[4, 11, 5, 3, 3]);
        emit(61, &[1, 12, 11]);
        for (chain, index) in [(20, 12), (21, 12), (22, 13), (25, 12)] {
            emit(65, &[4, chain, 10, index, 3, 3]);
        }
        let mut original = module.clone();
        assert_eq!(bound_impl(&mut original, 1024, 64, false), (4, 0));
        assert_eq!(bound_impl(&mut module, 1024, 64, true), (4, 1));
        assert_eq!(count_op(&original, 337), 2);
        assert_eq!(count_op(&module, 337), 1);
        for words in [&module, &original] {
            assert_eq!(count_op(words, 12), 3); // UMin
            assert_eq!(count_op(words, 71), 4); // NonUniform propagated
            assert_eq!(count_op(words, 339), 1); // ballot for unknown index
        }
    }

    /// CPU only. Compare both driver inputs and export for spirv-val.
    #[test]
    #[ignore]
    fn uniform_tables_of_files() {
        let dir = |name| std::path::PathBuf::from(std::env::var_os(name).expect(name));
        for path in std::fs::read_dir(dir("OW_BOUND_IN")).unwrap().map(|entry| entry.unwrap().path()) {
            if path.extension().is_none_or(|kind| kind != "spv") { continue }
            let mut module = words(&path);
            let mut old = module.clone();
            let samplers = crate::direct::bindless::SAMPLER_SLOTS;
            let sites = bound_tables(&mut old, CANONICAL_VIEWS, samplers);
            let (after, saved) = bound_impl(&mut module, CANONICAL_VIEWS, samplers, true);
            assert_eq!(sites, after);
            assert_eq!(count_op(&old, 337), count_op(&module, 337) + saved);
            for code in [12, 65, 66, 71] {
                assert_eq!(count_op(&old, code), count_op(&module, code));
            }
            let ballots = count_op(&old, 339) - count_op(&module, 339);
            assert_eq!(old.len() - module.len(), 6 * saved + 10 * ballots);
            let name = path.file_name().unwrap();
            println!("{} {sites} {saved} {ballots}", name.to_string_lossy());
            for (mode, words) in [("old", old), ("new", module)] {
                let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
                std::fs::write(dir("OW_BOUND_OUT").join(mode).join(name), bytes).unwrap();
            }
        }
    }

    /// Every `*.spv` in `OW_BOUND_IN` once more in `OW_BOUND_OUT`, for spirv-val and the driver's own code.
    #[test]
    #[ignore]
    fn bound_tables_of_files() {
        let dir = |name| std::path::PathBuf::from(std::env::var_os(name).expect(name));
        for path in std::fs::read_dir(dir("OW_BOUND_IN")).unwrap().map(|entry| entry.unwrap().path()) {
            if path.extension().is_none_or(|kind| kind != "spv") { continue }
            let mut module = words(&path);
            let before = module.len();
            let sites = bound_tables(&mut module, CANONICAL_VIEWS, crate::direct::bindless::SAMPLER_SLOTS);
            println!("bound tables | {} sites={sites} words={before}->{}", path.file_name().unwrap().to_string_lossy(), module.len());
            let bytes: Vec<u8> = module.iter().flat_map(|word| word.to_le_bytes()).collect();
            std::fs::write(dir("OW_BOUND_OUT").join(path.file_name().unwrap()), bytes).unwrap();
        }
    }

    fn umin_limits(words: &[u32]) -> Vec<u32> {
        let mut consts = HashMap::new();
        let mut out = Vec::new();
        let mut rest = &words[5..];
        while let Some(&header) = rest.first() {
            let len = (header >> 16) as usize;
            let inst = &rest[..len];
            match (header as u16, &inst[1..]) {
                (43, [_, id, val]) => { consts.insert(*id, *val); }
                (12, [_, _, _, 38, _, lim]) => {
                    if let Some(&v) = consts.get(lim) {
                        out.push(v);
                    }
                }
                _ => {}
            }
            rest = &rest[len..];
        }
        out
    }

    #[test]
    fn base_clamp_guard_math_valid_last_garbage_and_max_u32() {
        // Check all three descriptor tables: Set 0 views, Set 1 windows, and Set 0 samplers.
        let samplers = crate::direct::bindless::SAMPLER_SLOTS;
        let const_samplers = crate::direct::bindless::CONSTANT_SAMPLERS;
        let tables: [(&str, u32, u32); 3] = [
            ("set0_views", CANONICAL_VIEWS - 1, CANONICAL_VIEWS - GUARD_SLOTS - 1),
            ("set1_windows", CANONICAL_VIEWS + WINDOWS - 1, CANONICAL_VIEWS + MAX_LIVE_WINDOWS - 1),
            ("set0_samplers", samplers - const_samplers - 1, samplers - const_samplers - GUARD_SLOTS - 1),
        ];
        for (name, limit, last_live) in tables {
            let guard_lo = limit - (GUARD_SLOTS - 1);
            assert_eq!(last_live + 1, guard_lo, "{name}: live slots must end right before guard zone");
            for k_max in [1u32, 7, 125, 255, GUARD_SLOTS - 1] {
                let clamp_val = limit - k_max;
                // 1. Valid base near 0
                for k in [0, 1, k_max / 2, k_max] {
                    let b = 42u32;
                    assert_eq!(b.min(clamp_val) + k, b + k, "{name} valid base");
                }
                // 2. Base at the VERY LAST allowed live slot (even when K_max == 511 in a dead branch)
                assert_eq!(last_live.min(clamp_val), last_live, "{name} last_live preserved");
                assert_eq!(last_live.min(clamp_val) + 0, last_live, "{name} last_live + 0 exact");
                for k in [1, k_max] {
                    let slot = last_live.min(clamp_val) + k;
                    assert!((guard_lo..=limit).contains(&slot), "{name} dead offset from last_live must land in null guard, got {slot}");
                }
                // 3. Garbage bases & u32::MAX must NEVER hit a live slot and NEVER exceed limit
                for garbage in [guard_lo, limit, limit + 1, 0xDEAD_BEEF, u32::MAX - 10, u32::MAX] {
                    for k in [0, 1, k_max / 2, k_max] {
                        let slot = garbage.min(clamp_val).checked_add(k).expect("no u32 overflow");
                        assert!(
                            (guard_lo..=limit).contains(&slot),
                            "{name} garbage {garbage:#x} + {k} landed at {slot}, outside null guard [{guard_lo}..={limit}]"
                        );
                        assert!(slot > last_live, "{name} garbage hit live slot");
                    }
                }
            }
        }
    }

    #[test]
    fn base_clamp_respects_k_gt_511_nonconst_nonuniform_unproven_and_dead_branches() {
        // Build a SPIR-V module with:
        // - Push-constant base %12 (proven uniform)
        // - Dead branch (OpBranchConditional %false) accessing base + 400
        // - Live branch accessing:
        //   * base + 4 (via Shr(128, 5) == 4, v4 style!) on Set 0 binding 1
        //   * base + 8 on Set 1 binding 0 (shared Set0+Set1 clamp!)
        //   * base + 600 (> 511 -> MUST stay on old per-site clamp!)
        //   * base + %99 (non-constant var -> MUST stay on old per-site clamp!)
        //   * unproven %98 (not from push constant -> MUST stay on old per-site clamp!)
        //   * NonUniform decorated chain with base + 4 (-> MUST stay on old per-site clamp!)
        let mut m = vec![0x0723_0203, 0x10500, 0, 120, 0];
        let mut emit = |code: u16, args: &[u32]| {
            m.push((((args.len() + 1) as u32) << 16) | u32::from(code));
            m.extend(args);
        };
        emit(11, &[2, u32::from_le_bytes(*b"GLSL")]);
        // Set 0 binding 1 (%10) and Set 1 binding 0 (%11)
        emit(71, &[10, 34, 0]);
        emit(71, &[10, 33, 1]);
        emit(71, &[11, 34, 1]);
        emit(71, &[11, 33, 0]);
        // NonUniform chain %55
        emit(71, &[55, 5300]);
        // Types
        emit(20, &[19]); // bool
        emit(21, &[1, 32, 0]); // uint
        // Constants
        emit(42, &[19, 20]); // false
        emit(43, &[1, 3, 0]); // 0
        emit(43, &[1, 4, 128]); // 128
        emit(43, &[1, 5, 5]); // 5
        emit(43, &[1, 6, 8]); // 8
        emit(43, &[1, 7, 400]); // 400 (in dead branch)
        emit(43, &[1, 8, 600]); // 600 (> 511)
        // PushConstant var %15
        emit(59, &[9, 15, 9]);
        // Function
        emit(54, &[1, 30, 0, 31]);
        emit(248, &[32]);
        emit(65, &[9, 16, 15, 3, 3]);
        emit(61, &[1, 12, 16]); // base %12 (proven uniform)
        emit(194, &[1, 40, 4, 5]); // 128 >> 5 == 4
        emit(128, &[1, 41, 12, 40]); // base + 4
        emit(128, &[1, 42, 12, 6]);  // base + 8
        emit(128, &[1, 43, 12, 7]);  // base + 400
        emit(128, &[1, 44, 12, 8]);  // base + 600
        emit(128, &[1, 45, 12, 99]); // base + nonconst
        // Live accesses:
        emit(65, &[9, 50, 10, 41, 3]); // Set 0: base + 4 (base-clamped)
        emit(65, &[9, 51, 11, 42, 3]); // Set 1: base + 8 (shared Set0+Set1 clamp!)
        emit(65, &[9, 52, 11, 44, 3]); // Set 1: base + 600 (> 511 -> fallback!)
        emit(65, &[9, 53, 11, 45, 3]); // Set 1: base + nonconst -> fallback!
        emit(65, &[9, 54, 11, 98, 3]); // Set 1: unproven %98 -> fallback!
        emit(65, &[9, 55, 10, 41, 3]); // Set 0: NonUniform chain -> fallback!
        emit(250, &[20, 33, 34]); // branch on false -> %33 dead, %34 live
        emit(248, &[33]);
        emit(65, &[9, 56, 10, 43, 3]); // Dead branch Set 0: base + 400 (determines K_max = 400!)
        emit(249, &[34]);
        emit(248, &[34]);
        emit(253, &[]);
        emit(56, &[]);

        let slots = CANONICAL_VIEWS;
        let samplers = crate::direct::bindless::SAMPLER_SLOTS;
        let const_samplers = crate::direct::bindless::CONSTANT_SAMPLERS;

        let mut base_clamped_mod = m.clone();
        let (sites, saved, clamped) =
            bound_base_clamp_tables(&mut base_clamped_mod, slots, samplers, const_samplers, false);
        assert_eq!(sites, 7);
        assert_eq!(clamped, 3, "only base+4, base+8, and dead-branch base+400 may be base-clamped");
        assert_eq!(saved, 0);

        let lims = umin_limits(&base_clamped_mod);
        // Must have ONE shared base clamp at (slots - 1) - 400 (from dead branch K_max = 400!)
        assert_eq!(
            lims.iter().filter(|&&v| v == (slots - 1) - 400).count(),
            1,
            "expected single shared Set0+Set1 base clamp at LIMIT - 400, got {lims:?}"
        );
        // And the 4 fallback sites: base+600 (Set1), base+nonconst (Set1), unproven (Set1), NonUniform (Set0)
        assert_eq!(lims.iter().filter(|&&v| v == slots + WINDOWS - 1).count(), 3);
        assert_eq!(lims.iter().filter(|&&v| v == slots - 1).count(), 1);
        // Non-UT mode: the 3 non-NonUniform fallback sites still got broadcasts (op 337)
        assert_eq!(count_op(&base_clamped_mod, 337), 3);

        // Hybrid PhysicalStorageBuffer (OpConvertUToPtr) module must stay byte-for-byte identical to bound_impl!
        let mut psb_mod = m.clone();
        let insert_at = psb_mod.len() - 2; // before OpReturn / OpFunctionEnd
        let psb_inst = [(4u32 << 16) | u32::from(op::CONVERT_U_TO_PTR), 9, 110, 12];
        psb_mod.splice(insert_at..insert_at, psb_inst);
        let mut psb_old = psb_mod.clone();
        let (s_old, sv_old) = bound_impl(&mut psb_old, slots, samplers, true);
        let (s_new, sv_new, c_new) = bound_base_clamp_tables(&mut psb_mod, slots, samplers, const_samplers, true);
        assert_eq!((s_new, sv_new, c_new), (s_old, sv_old, 0));
        assert_eq!(psb_mod, psb_old, "PSB module must be byte-for-byte identical to build-245");
    }
}
