//! Suballocated Vulkan memory. Optimal images and linear buffers use
//! separate blocks. Coherent staging blocks are mapped once for their lifetime.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
};

use anyhow::{Context, Result};
use ash::vk;

use crate::gpu::{AllocationKind, Gpu};

const BLOCK_BYTES: u64 = 64 << 20;
pub(crate) const HOST_IMAGE_BLOCK_BYTES: u64 = 8 << 20;
const LOCAL_BLOCK_BYTES: u64 = 32 << 20;
const HOST_BLOCK_BYTES: u64 = 64 << 20;
const STAGING_BLOCK_BYTES: u64 = 32 << 20;
const MIN_BLOCK_BYTES: u64 = 4 << 20;
pub(crate) const HOST_FLOOR: u64 = 512 << 20;

/// What stays free of the system memory the card may use. Windows gives it half
/// the RAM: 2 GiB of the 8 of a 16 GB PC were refused while the title needed them.
static NONLOCAL_RESERVE: AtomicU64 = AtomicU64::new(2 << 30);

pub(crate) fn nonlocal_reserve_of(heap_bytes: u64) -> u64 {
    if heap_bytes < 12 << 30 { 512 << 20 } else { 2 << 30 }
}

/// Once, when the card is opened and before anything is allocated.
pub(crate) fn size_nonlocal_reserve(heap_bytes: u64) {
    let reserve = nonlocal_reserve_of(heap_bytes);
    NONLOCAL_RESERVE.store(reserve, Relaxed);
    println!("oldwolf shared memory | heap_mib={} kept_free_mib={}", heap_bytes >> 20, reserve >> 20);
}

pub(crate) fn nonlocal_reserve() -> u64 {
    NONLOCAL_RESERVE.load(Relaxed)
}

/// What no frame can do without: the title's own pages, what the processor
/// hands over, the copies its meshes are read from (own limit), and the scratch
/// with its own limit. The reserve is kept free for
/// these, so it never refuses them; only the driver does.
pub(crate) fn may_use_reserve(kind: AllocationKind) -> bool {
    matches!(kind, AllocationKind::CoreImport | AllocationKind::MappedBuffer | AllocationKind::HostCopy | AllocationKind::ScratchHost)
}

pub(crate) fn host_heap_soft_floor() -> u64 {
    nonlocal_reserve() + (1024 << 20)
}

pub(crate) fn host_heap_acute_floor() -> u64 {
    nonlocal_reserve() + (512 << 20)
}

pub(crate) const HOST_SCRATCH_LIMIT: u64 = 512 << 20;

pub(crate) fn image_pool_block_bytes(local: bool, spill_reclaim: bool) -> u64 {
    if !local && spill_reclaim {
        HOST_IMAGE_BLOCK_BYTES
    } else {
        BLOCK_BYTES
    }
}

pub(crate) fn image_pool_max_bytes(local: bool, shared: bool, spill_reclaim: bool) -> u64 {
    if !local && spill_reclaim {
        HOST_IMAGE_BLOCK_BYTES
    } else if shared {
        BLOCK_BYTES
    } else {
        BLOCK_BYTES / 2
    }
}

pub(crate) fn image_release_pressure_floor(
    local: bool,
    headroom_active: bool,
    vram_floor: u64,
    spill_reclaim: bool,
) -> u64 {
    if local {
        if headroom_active {
            (1024 << 20).max(vram_floor)
        } else {
            1024 << 20
        }
    } else if spill_reclaim {
        host_heap_soft_floor()
    } else {
        1024 << 20
    }
}

pub(crate) fn scratch_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    shared_budget()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_SCRATCH_BUDGET").is_none_or(|v| v != "0"))
}

pub(crate) fn host_floor() -> u64 {
    if scratch_budget() { nonlocal_reserve() } else { HOST_FLOOR }
}

pub(crate) fn allocation_pressure(err: vk::Result) -> bool {
    matches!(err, vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
        | vk::Result::ERROR_TOO_MANY_OBJECTS | vk::Result::ERROR_MEMORY_MAP_FAILED)
}

pub(crate) fn shared_budget() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    crate::copy_backing::enabled() &&
        *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_ALLOC_BUDGET").is_none_or(|v| v != "0"))
}

pub(crate) fn budgeted() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    crate::copy_backing::enabled()
        || *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_BUDGETED_GPU_MEMORY").is_some_and(|v| v == "1"))
}

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_IMAGE_POOL").is_none_or(|value| value != "0"))
}

pub(crate) struct ImageMemory {
    memory: vk::DeviceMemory,
    offset: u64,
    bytes: u64,
    memory_type: u32,
    pooled: bool,
}

struct Block {
    memory: vk::DeviceMemory,
    memory_type: u32,
    bytes: u64,
    free: BTreeMap<u64, u64>,
    /// The same by size, `(bytes, start)`.
    sizes: BTreeSet<(u64, u64)>,
    /// The sum of `free`.
    left: u64,
    mapping: Option<usize>,
    kind: AllocationKind,
}

#[derive(Default)]
pub(crate) struct ImagePool(Vec<Block>);

/// Bytes free inside the blocks for images on the card. The driver counts a
/// block as used however empty it is.
static LOCAL_HOLES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn local_holes() -> u64 {
    LOCAL_HOLES.load(Relaxed)
}

fn holes(gpu: &Gpu, memory_type: u32, more: u64, less: u64) {
    let flags = gpu.memory.memory_types[memory_type as usize].property_flags;
    if flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
        // The parts add up to what is free now, so this never goes below zero.
        LOCAL_HOLES.fetch_add(more.wrapping_sub(less), Relaxed);
    }
}

impl Block {
    fn is_empty(&self) -> bool {
        self.free.get(&0) == Some(&self.bytes)
    }

    fn release(self, gpu: &Gpu) {
        unsafe {
            if let Some(base) = self.mapping {
                crate::memory_census::release(base, crate::memory_census::Owner::Vulkan);
                gpu.device.unmap_memory(self.memory);
            }
            gpu.free_memory(self.memory, self.kind, self.bytes);
        }
    }

    fn put(&mut self, start: u64, end: u64) {
        self.free.insert(start, end);
        self.sizes.insert((end - start, start));
    }

    fn cut(&mut self, start: u64, end: u64) {
        self.free.remove(&start);
        self.sizes.remove(&(end - start, start));
    }

    fn take(&mut self, bytes: u64, alignment: u64) -> Option<u64> {
        self.take_by(bytes, alignment, crate::live::on(crate::live::Id::HolesBySize))
    }

    /// `by_size`: the smallest hole that fits (`HOLES_BY_SIZE`). Else the first,
    /// past all that do not, with everybody who wants card memory waiting.
    fn take_by(&mut self, bytes: u64, alignment: u64, by_size: bool) -> Option<u64> {
        let fits = |start: u64, end: u64| {
            let offset = start.checked_next_multiple_of(alignment)?;
            (offset.checked_add(bytes)? <= end).then_some((start, end, offset))
        };
        let (start, end, offset) = if by_size {
            self.sizes.range((bytes, 0)..).find_map(|&(size, start)| fits(start, start + size))?
        } else {
            self.free.iter().find_map(|(&start, &end)| fits(start, end))?
        };
        self.cut(start, end);
        if offset > start {
            self.put(start, offset);
        }
        if offset + bytes < end {
            self.put(offset + bytes, end);
        }
        self.left -= bytes;
        Some(offset)
    }

    /// The largest hole there is, `(offset, bytes)` in whole pages of `page`
    /// bytes, `most` at most.
    fn largest(&self, page: u64, most: u64) -> Option<(u64, u64)> {
        let &(size, start) = self.sizes.last()?;
        let offset = start.checked_next_multiple_of(page)?;
        let bytes = (start + size).checked_sub(offset)?.min(most) / page * page;
        (bytes != 0).then_some((offset, bytes))
    }

    /// Takes just this part of a hole, as [`Self::largest`] found it.
    fn carve(&mut self, offset: u64, bytes: u64) {
        let (&start, &end) = self.free.range(..=offset).next_back().expect("the hole it was found in");
        debug_assert!(offset + bytes <= end);
        self.cut(start, end);
        if offset > start {
            self.put(start, offset);
        }
        if offset + bytes < end {
            self.put(offset + bytes, end);
        }
        self.left -= bytes;
    }

    fn give(&mut self, mut start: u64, mut end: u64) -> bool {
        self.left += end - start;
        if let Some((&before, &stop)) = self.free.range(..start).next_back()
            && stop == start
        {
            self.cut(before, stop);
            start = before;
        }
        if let Some(&stop) = self.free.get(&end) {
            self.cut(end, stop);
            end = stop;
        }
        self.put(start, end);
        start == 0 && end == self.bytes
    }
}

impl ImageMemory {
    pub(crate) fn note_fault_binding(&self, image: vk::Image) {
        crate::fault::memory(image, self.memory, self.offset, self.bytes);
    }

    pub(crate) fn place(&self) -> (vk::DeviceMemory, u64) {
        (self.memory, self.offset)
    }

    pub(crate) fn memory_type(&self) -> u32 {
        self.memory_type
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The block it lies in together with others.
    pub(crate) fn block(&self) -> Option<vk::DeviceMemory> {
        self.pooled.then_some(self.memory)
    }

    /// The memory if nothing else is in it.
    pub(crate) fn alone(&self) -> Option<vk::DeviceMemory> {
        (!self.pooled).then_some(self.memory)
    }

    /// The image is unbound and retained by the caller through destruction.
    pub(crate) unsafe fn bind(
        gpu: &Gpu,
        image: vk::Image,
        memory_type: u32,
        requirements: vk::MemoryRequirements,
        requires_dedicated: bool,
    ) -> Result<Self> {
        unsafe { Self::bind_inner(gpu, image, memory_type, requirements, requires_dedicated, true) }
    }

    /// Fallback bind used only after system-memory placement fails, so the title
    /// stays alive rather than crashing when non-local memory is exhausted.
    pub(crate) unsafe fn bind_without_floor(
        gpu: &Gpu,
        image: vk::Image,
        memory_type: u32,
        requirements: vk::MemoryRequirements,
        requires_dedicated: bool,
    ) -> Result<Self> {
        unsafe { Self::bind_inner(gpu, image, memory_type, requirements, requires_dedicated, false) }
    }

    unsafe fn bind_inner(
        gpu: &Gpu,
        image: vk::Image,
        memory_type: u32,
        requirements: vk::MemoryRequirements,
        requires_dedicated: bool,
        enforce_floor: bool,
    ) -> Result<Self> {
        let bytes = requirements.size;
        let is_device_local = gpu.memory.memory_types[memory_type as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let spill_reclaim = crate::direct::bindless::spill_reclaim_on();
        let allow_pool = enabled()
            && !requires_dedicated
            && bytes <= image_pool_max_bytes(is_device_local, shared_budget(), spill_reclaim)
            && (is_device_local || shared_budget() || !crate::image::spill_fix_on());
        let allocate = vk::MemoryAllocateInfo::default().memory_type_index(memory_type);
        let pooled = if allow_pool {
            let mut pool = gpu.image_pool.lock().unwrap_or_else(|error| error.into_inner());
            pool.take(gpu, memory_type, bytes, requirements.alignment, allocate)?
        } else {
            None
        };
        let allocation = match pooled {
            Some(allocation) => allocation,
            None => {
                let headroom_active = crate::copy_backing::vram_headroom_active();
                if headroom_active && enforce_floor && is_device_local {
                    let heap = gpu.memory.memory_types[memory_type as usize].heap_index;
                    let floor = crate::copy_backing::vram_floor();
                    let mut room = gpu.heap_room(heap);
                    if dedicated_image_blocked_by_floor(true, true, true, room, bytes, floor) {
                        gpu.trim_memory_blocks();
                        room = gpu.heap_room(heap);
                    }
                    if dedicated_image_blocked_by_floor(true, true, true, room, bytes, floor) {
                        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
                            .context("device-local image vram headroom floor");
                    }
                }
                let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
                let info = allocate.allocation_size(bytes).push_next(&mut dedicated);
                Self {
                    memory: unsafe { gpu.allocate_memory(&info, AllocationKind::Image) }?,
                    offset: 0,
                    bytes,
                    memory_type,
                    pooled: false,
                }
            }
        };
        if let Err(error) = unsafe { gpu.device.bind_image_memory(image, allocation.memory, allocation.offset) } {
            unsafe { allocation.release(gpu) };
            return Err(error.into());
        }
        Ok(allocation)
    }

    /// Call after destroying the image and retiring all GPU use.
    pub(crate) unsafe fn release(self, gpu: &Gpu) {
        if self.pooled {
            let mut pool = gpu.image_pool.lock().unwrap_or_else(|error| error.into_inner());
            let index = pool.0.iter().position(|block| block.memory == self.memory)
                .expect("pooled image retains its block");
            holes(gpu, self.memory_type, self.bytes, 0);
            if !pool.0[index].give(self.offset, self.offset + self.bytes) {
                return;
            }
            // Keep one empty block per memory type: streaming would otherwise
            // free and reallocate 64 MiB blocks back to back.
            let memory_type = pool.0[index].memory_type;
            let info = gpu.memory.memory_types[memory_type as usize];
            let local = info.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
            let pressure_floor = image_release_pressure_floor(
                local,
                crate::copy_backing::vram_headroom_active(),
                crate::copy_backing::vram_floor(),
                crate::direct::bindless::spill_reclaim_on(),
            );
            let under_pressure = budgeted() && gpu.heap_room(info.heap_index)
                .is_some_and(|room| room < pressure_floor);
            let spare = pool.0.iter().enumerate().any(|(i, b)| {
                i != index && b.memory_type == memory_type && b.is_empty()
            });
            if !spare && !under_pressure {
                return;
            }
            let empty = pool.0.swap_remove(index);
            holes(gpu, memory_type, 0, empty.bytes);
            // The driver takes its time; the others need the pool.
            drop(pool);
            empty.release(gpu);
        } else {
            unsafe { gpu.free_memory(self.memory, AllocationKind::Image, self.bytes) };
        }
    }
}

impl ImagePool {
    /// Called once the last image reference to the device has been released.
    pub(crate) unsafe fn release_all(&mut self, gpu: &Gpu) {
        for block in self.0.drain(..) {
            debug_assert!(block.is_empty());
            holes(gpu, block.memory_type, 0, block.bytes);
            block.release(gpu);
        }
    }

    pub(crate) fn trim(&mut self, gpu: &Gpu) {
        let mut index = 0;
        while index < self.0.len() {
            if self.0[index].is_empty() {
                let empty = self.0.swap_remove(index);
                holes(gpu, empty.memory_type, 0, empty.bytes);
                empty.release(gpu);
            } else {
                index += 1;
            }
        }
    }

    /// The largest hole between the textures, for pages of title memory
    /// (`core_memory::hot`): in a block that is in use anyway, of a memory type
    /// in `types` that the CPU cannot see. Never a new block. It goes back with
    /// [`ImageMemory::release`].
    pub(crate) fn take_hole(&mut self, gpu: &Gpu, types: u32, page: u64, least: u64, most: u64) -> Option<ImageMemory> {
        use vk::MemoryPropertyFlags as P;
        let fits = |block: &Block| {
            let flags = gpu.memory.memory_types[block.memory_type as usize].property_flags;
            types & 1 << block.memory_type != 0
                && flags.contains(P::DEVICE_LOCAL)
                && !flags.contains(P::HOST_VISIBLE)
                && !block.is_empty()
        };
        let (block, (offset, bytes)) = self
            .0
            .iter_mut()
            .filter(|block| block.left >= least && fits(block))
            .filter_map(|block| Some((block.largest(page, most)?, block)))
            .filter(|((_, bytes), _)| *bytes >= least)
            // Of two alike the one in the fuller block: that one stays longest.
            .max_by_key(|((_, bytes), block)| (*bytes, u64::MAX - block.left))
            .map(|(at, block)| (block, at))?;
        block.carve(offset, bytes);
        holes(gpu, block.memory_type, 0, bytes);
        Some(ImageMemory { memory: block.memory, offset, bytes, memory_type: block.memory_type, pooled: true })
    }

    pub(crate) fn free_bytes(&self, memory_type: u32) -> u64 {
        self.0
            .iter()
            .filter(|b| b.memory_type == memory_type)
            .map(|b| b.left)
            .sum()
    }

    /// What is free in each block.
    pub(crate) fn left(&self) -> std::collections::HashMap<vk::DeviceMemory, u64> {
        self.0.iter().map(|block| (block.memory, block.left)).collect()
    }


    pub(crate) fn can_fit(&self, memory_type: u32, bytes: u64, alignment: u64) -> bool {
        self.0.iter().filter(|b| b.memory_type == memory_type).any(|b| {
            b.free.iter().any(|(&start, &end)| {
                start
                    .checked_next_multiple_of(alignment)
                    .and_then(|off| off.checked_add(bytes))
                    .is_some_and(|stop| stop <= end)
            })
        })
    }

    fn take(
        &mut self,
        gpu: &Gpu,
        memory_type: u32,
        bytes: u64,
        alignment: u64,
        allocate: vk::MemoryAllocateInfo<'_>,
    ) -> Result<Option<ImageMemory>> {
        for block in self.0.iter_mut().filter(|block| block.memory_type == memory_type && block.left >= bytes) {
            if let Some(offset) = block.take(bytes, alignment) {
                holes(gpu, memory_type, 0, bytes);
                return Ok(Some(ImageMemory { memory: block.memory, offset, bytes, memory_type, pooled: true }));
            }
        }
        let heap = gpu.memory.memory_types[memory_type as usize].heap_index;
        let local = gpu.memory.memory_heaps[heap as usize].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let room = if budgeted() { gpu.heap_room(heap).unwrap_or(u64::MAX) } else { u64::MAX };
        let room = if shared_budget() {
            room.saturating_sub(if local { super::copy_backing::vram_floor() } else { host_floor() })
        } else { room };
        let preferred = image_pool_block_bytes(local, crate::direct::bindless::spill_reclaim_on());
        let minimum = bytes.max(MIN_BLOCK_BYTES).next_power_of_two();
        let mut capacity = preferred.max(minimum);
        loop {
            if capacity <= room {
                // Buffers with an address can lie in its holes (`take_hole`).
                let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                let mut info = allocate.allocation_size(capacity);
                if local {
                    info = info.push_next(&mut flags);
                }
                match unsafe { gpu.allocate_memory(&info, AllocationKind::Image) } {
                    Ok(memory) => {
                        let mut block = Block {
                            memory, memory_type, bytes: capacity,
                            free: BTreeMap::from([(0, capacity)]), sizes: BTreeSet::from([(capacity, 0)]),
                            left: capacity, mapping: None, kind: AllocationKind::Image,
                        };
                        let offset = block.take(bytes, alignment).expect("new image block has room");
                        self.0.push(block);
                        holes(gpu, memory_type, capacity, bytes);
                        return Ok(Some(ImageMemory { memory, offset, bytes, memory_type, pooled: true }));
                    }
                    Err(error) if shared_budget() && !crate::copy_backing::allocation_error(&error) => return Err(error),
                    Err(_) => {}
                }
            }
            if !shared_budget() || capacity <= minimum {
                if shared_budget() {
                    self.trim(gpu);
                }
                return Ok(None);
            }
            capacity /= 2;
        }
    }
}

/// Owned addressable buffers. Mapped and unmapped blocks stay separate.
/// Each VkBuffer is destroyed before its span is returned to the pool.
#[derive(Default)]
pub(crate) struct LocalBufferPool(Vec<Block>);

pub(crate) struct LocalBufferMemory {
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) offset: u64,
    pub(crate) mapping: Option<usize>,
    bytes: u64,
}

/// An empty block that left its pool.
pub(crate) struct Emptied(Block);

impl Emptied {
    pub(crate) fn free(self, gpu: &Gpu) {
        self.0.release(gpu);
    }
}

impl LocalBufferPool {
    pub(crate) fn unused(&self, kind: AllocationKind) -> u64 {
        self.0.iter().filter(|b| b.kind == kind).map(|b| b.left).sum()
    }

    pub(crate) fn take(
        &mut self,
        gpu: &Gpu,
        memory_type: u32,
        requirements: vk::MemoryRequirements,
        mapped: bool,
        kind: AllocationKind,
    ) -> Result<Option<LocalBufferMemory>> {
        let bytes = requirements.size;
        let device_local = gpu.memory.memory_types[memory_type as usize]
            .property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let preferred = if !shared_budget() || kind == AllocationKind::Guard { 8 << 20 }
            else if matches!(kind, AllocationKind::MappedBuffer) { STAGING_BLOCK_BYTES }
            else if scratch_budget() && kind == AllocationKind::ScratchHost { 16 << 20 }
            else if device_local { LOCAL_BLOCK_BYTES }
            else { HOST_BLOCK_BYTES };
        if bytes > if shared_budget() { preferred } else { preferred / 2 } {
            return Ok(None);
        }
        for block in self.0.iter_mut().filter(|b| b.memory_type == memory_type
            && b.mapping.is_some() == mapped && b.kind == kind)
        {
            if let Some(offset) = block.take(bytes, requirements.alignment) {
                return Ok(Some(LocalBufferMemory { memory: block.memory, offset,
                    mapping: block.mapping.map(|base| base + offset as usize), bytes }));
            }
        }
        let heap = gpu.memory.memory_types[memory_type as usize].heap_index;
        let room = gpu.heap_room(heap).unwrap_or(u64::MAX);
        let room = if shared_budget() {
            let floor = if device_local {
                super::copy_backing::vram_floor()
            } else if may_use_reserve(kind) {
                0
            } else {
                host_floor()
            };
            let mut room = room.saturating_sub(floor);
            if kind == AllocationKind::Scratch && device_local {
                room = room.min(super::copy_backing::SCRATCH_BUDGET.saturating_sub(gpu.allocation_bytes(kind)));
            }
            if scratch_budget() && kind == AllocationKind::ScratchHost {
                room = room.min(HOST_SCRATCH_LIMIT.saturating_sub(gpu.allocation_bytes(kind)));
            }
            room
        } else { room };
        let minimum = bytes.max(MIN_BLOCK_BYTES).next_power_of_two();
        let mut capacity = preferred;
        loop {
            if capacity <= room || (!shared_budget() && !device_local) {
                let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(capacity).memory_type_index(memory_type).push_next(&mut flags);
                match unsafe { gpu.allocate_memory(&info, kind) } {
                    Ok(memory) => {
                        let mapping = if mapped {
                            match unsafe { gpu.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
                                Ok(pointer) => {
                                    crate::memory_census::record(pointer.addr(), crate::memory_census::Owner::Vulkan);
                                    Some(pointer.addr())
                                }
                                Err(error) => {
                                    unsafe { gpu.free_memory(memory, kind, capacity) };
                                    if shared_budget() && allocation_pressure(error) && capacity > minimum {
                                        capacity /= 2;
                                        continue;
                                    }
                                    return Err(error).context("map coherent buffer block");
                                }
                            }
                        } else { None };
                        let mut block = Block { memory, memory_type, bytes: capacity,
                            free: BTreeMap::from([(0, capacity)]), sizes: BTreeSet::from([(capacity, 0)]), left: capacity, mapping, kind };
                        let offset = block.take(bytes, requirements.alignment).expect("new buffer block has room");
                        self.0.push(block);
                        return Ok(Some(LocalBufferMemory { memory, offset,
                            mapping: mapping.map(|base| base + offset as usize), bytes }));
                    }
                    Err(error) if crate::guest::is_device_lost(&error)
                        || (shared_budget() && !crate::copy_backing::allocation_error(&error)) => return Err(error),
                    Err(_) => {}
                }
            }
            if !shared_budget() || capacity <= minimum {
                if shared_budget() { self.trim(gpu); }
                return Ok(None);
            }
            capacity /= 2;
        }
    }

    /// Gives a span back; what it returns goes to the driver ([`Emptied::free`])
    /// when the pool is unlocked.
    #[must_use]
    pub(crate) fn release(&mut self, gpu: &Gpu, span: LocalBufferMemory) -> Option<Emptied> {
        let index = self.0.iter().position(|b| b.memory == span.memory)
            .expect("pooled buffer retains its block");
        let block = &mut self.0[index];
        if !block.give(span.offset, span.offset + span.bytes) {
            return None;
        }
        let info = gpu.memory.memory_types[self.0[index].memory_type as usize];
        let under_vram_floor = crate::copy_backing::vram_headroom_active()
            && info.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            && gpu.heap_room(info.heap_index)
                .is_some_and(|room| room < crate::copy_backing::vram_floor());
        if !shared_budget()
            || under_vram_floor
            || self.0.iter().any(|other| other.memory != span.memory
                && other.memory_type == self.0[index].memory_type && other.kind == self.0[index].kind
                && other.mapping.is_some() == self.0[index].mapping.is_some() && other.is_empty())
        {
            return Some(Emptied(self.0.swap_remove(index)));
        }
        None
    }

    pub(crate) fn trim(&mut self, gpu: &Gpu) {
        let mut index = 0;
        while index < self.0.len() {
            if self.0[index].is_empty() {
                self.0.swap_remove(index).release(gpu);
            } else {
                index += 1;
            }
        }
    }
}

pub(crate) fn dedicated_image_blocked_by_floor(
    headroom_active: bool,
    enforce_floor: bool,
    is_device_local: bool,
    room: Option<u64>,
    bytes: u64,
    floor: u64,
) -> bool {
    headroom_active
        && enforce_floor
        && is_device_local
        && room.is_some_and(|room| !crate::copy_backing::headroom_floor_allows(room, bytes, floor))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedicated_image_floor_gate_blocks_only_local_over_floor() {
        let floor = 1024 << 20;
        let bytes = 32 << 20;
        assert!(dedicated_image_blocked_by_floor(true, true, true, Some(501 << 20), bytes, floor));
        assert!(dedicated_image_blocked_by_floor(true, true, true, Some(floor + bytes - 1), bytes, floor));
        assert!(!dedicated_image_blocked_by_floor(true, true, true, Some(floor + bytes), bytes, floor));
        assert!(!dedicated_image_blocked_by_floor(false, true, true, Some(501 << 20), bytes, floor));
        assert!(!dedicated_image_blocked_by_floor(true, false, true, Some(501 << 20), bytes, floor));
        assert!(!dedicated_image_blocked_by_floor(true, true, false, Some(501 << 20), bytes, floor));
        assert!(!dedicated_image_blocked_by_floor(true, true, true, None, bytes, floor));
    }

    #[test]
    fn spill_reclaim_host_pool_uses_8mib_blocks_and_nonlocal_reserve_floor() {
        // Default OFF keeps legacy 64 MiB blocks and 1 GiB release floor.
        assert_eq!(image_pool_block_bytes(false, false), BLOCK_BYTES);
        assert_eq!(image_pool_max_bytes(false, true, false), BLOCK_BYTES);
        assert_eq!(image_release_pressure_floor(false, false, 320 << 20, false), 1024 << 20);
        // Spill reclaim ON shrinks host blocks to 8 MiB (larger spilled images use dedicated allocs)
        // and raises host release pressure floor above NONLOCAL_RESERVE (2 GiB -> 3 GiB).
        assert_eq!(image_pool_block_bytes(false, true), HOST_IMAGE_BLOCK_BYTES);
        assert_eq!(image_pool_max_bytes(false, true, true), HOST_IMAGE_BLOCK_BYTES);
        assert_eq!(image_pool_block_bytes(true, true), BLOCK_BYTES);
        let host_floor = image_release_pressure_floor(false, false, 320 << 20, true);
        assert_eq!(host_floor, host_heap_soft_floor());
        assert!(host_floor > nonlocal_reserve());
    }

    /// Copies and images give way; without the others the picture has holes.
    #[test]
    fn the_reserve_is_for_what_a_frame_needs() {
        use AllocationKind::*;
        assert!([CoreImport, MappedBuffer, HostCopy, ScratchHost].into_iter().all(may_use_reserve));
        assert!(![HostImport, LocalBuffer, Image, Scratch, Guard].into_iter().any(may_use_reserve));
    }

    #[test]
    fn a_small_shared_heap_keeps_less_free() {
        assert_eq!(nonlocal_reserve_of(8 << 30), 512 << 20);
        assert_eq!(nonlocal_reserve_of(16 << 30), 2 << 30);
    }

    #[test]
    fn aligned_holes_rejoin_their_block() {
        let mut block = Block {
            memory: vk::DeviceMemory::null(),
            memory_type: 0,
            bytes: BLOCK_BYTES,
            free: BTreeMap::from([(0, BLOCK_BYTES)]),
            sizes: BTreeSet::from([(BLOCK_BYTES, 0)]),
            left: BLOCK_BYTES,
            mapping: None,
            kind: AllocationKind::Image,
        };
        assert_eq!(block.take(3, 1), Some(0));
        assert_eq!(block.take(64, 64), Some(64));
        assert_eq!(block.take(5, 1), Some(3));
        assert!(!block.give(64, 128));
        assert!(!block.give(0, 3));
        assert_eq!(block.left, BLOCK_BYTES - 5);
        assert!(block.give(3, 8));
        assert!(block.is_empty() && block.left == BLOCK_BYTES);
        assert_eq!(block.take(BLOCK_BYTES, 4096), Some(0));
    }

    /// Textures come and go, in waves of 3,400 and 2,600 MiB, and a third of them,
    /// anywhere, is unused and may go. By age they leave holes in every block; from the emptiest
    /// block first (`IMAGE_POOL_PACK`) they leave whole blocks. To look for a
    /// new one's place in the fullest block first was tried as well: no better.
    #[test]
    fn a_carved_hole_is_whole_pages_and_goes_back() {
        const PAGE: u64 = 64 << 10;
        let mut block = Block { memory: vk::DeviceMemory::null(), memory_type: 0, bytes: BLOCK_BYTES, free: BTreeMap::from([(0, BLOCK_BYTES)]),
            sizes: BTreeSet::from([(BLOCK_BYTES, 0)]), left: BLOCK_BYTES, mapping: None, kind: AllocationKind::Image };
        let small = block.take(5 << 10, 256).unwrap();
        let (offset, bytes) = block.largest(PAGE, u64::MAX).unwrap();
        assert_eq!((offset, bytes), (PAGE, BLOCK_BYTES - PAGE));
        let (offset, bytes) = block.largest(PAGE, 8 << 20).unwrap();
        assert_eq!((offset, bytes), (PAGE, 8 << 20));
        block.carve(offset, bytes);
        assert_eq!(block.left, BLOCK_BYTES - (5 << 10) - (8 << 20));
        assert_eq!(block.free.iter().map(|(&s, &e)| e - s).sum::<u64>(), block.left);
        // A texture does not land in it.
        while let Some(at) = block.take(1 << 20, 4096) {
            assert!(at + (1 << 20) <= offset || at >= offset + bytes);
        }
        assert!(!block.give(offset, offset + bytes) && block.largest(PAGE, u64::MAX) == Some((offset, bytes)));
        assert!(!block.is_empty() && small == 0);
    }

    #[test]
    fn from_the_emptiest_block_first_leaves_whole_blocks_free() {
        let run = |pack: bool, by_size: bool| {
            let mut searching = std::time::Duration::ZERO;
            let mut pool = ImagePool::default();
            let mut x = 0x2545_f491_4f6c_dd1du64;
            let mut next = |n: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x % n
            };
            let (mut live, mut held, mut made) = (Vec::new(), 0u64, 0u64);
            let (mut holes, mut looks) = (0, 0);
            for step in 0..40_000u64 {
                // 5.5 KiB to 1.4 MiB.
                let bytes = ((5632u64 << (2 * next(5))) + 4096 * next(8)).next_multiple_of(4096);
                let started = std::time::Instant::now();
                let fits = pool.0.iter_mut().filter(|block| block.left >= bytes);
                let at = fits.into_iter().find_map(|block| Some((block.memory, block.take_by(bytes, 4096, by_size)?)));
                searching += started.elapsed();
                let (memory, offset) = at.unwrap_or_else(|| {
                    use ash::vk::Handle;
                    made += 1;
                    let memory = vk::DeviceMemory::from_raw(made);
                    let mut block = Block { memory, memory_type: 0, bytes: BLOCK_BYTES, free: BTreeMap::from([(0, BLOCK_BYTES)]),
                        sizes: BTreeSet::from([(BLOCK_BYTES, 0)]), left: BLOCK_BYTES, mapping: None, kind: AllocationKind::Image };
                    let offset = block.take(bytes, 4096).unwrap();
                    pool.0.push(block);
                    (memory, offset)
                });
                live.push((memory, offset, bytes));
                held += bytes;
                let wave = (if step / 4000 % 2 == 0 { 3400 } else { 2600 }) << 20;
                if held > wave {
                    // As the images thread does it: 64 MiB at a look.
                    // When one was used last says nothing about where it lies.
                    let (mut goes, used): (Vec<_>, Vec<_>) = live.drain(..).partition(|_| next(3) == 0);
                    for i in (1..goes.len()).rev() {
                        goes.swap(i, next(i as u64 + 1) as usize);
                    }
                    live = used;
                    if pack {
                        let left = pool.left();
                        goes.sort_by_key(|&(memory, ..)| u64::MAX - left[&memory]);
                    }
                    let mut stay = Vec::new();
                    for (memory, offset, bytes) in goes {
                        if held + BLOCK_BYTES <= wave {
                            stay.push((memory, offset, bytes));
                            continue;
                        }
                        held -= bytes;
                        let block = pool.0.iter().position(|block| block.memory == memory).unwrap();
                        if pool.0[block].give(offset, offset + bytes) {
                            pool.0.swap_remove(block);
                        }
                    }
                    live.extend(stay);
                }
                if step > 8000 && step.is_multiple_of(100) {
                    assert_eq!(pool.free_bytes(0), pool.0.len() as u64 * BLOCK_BYTES - held);
                    for block in &pool.0 {
                        let holes: Vec<_> = block.free.iter().map(|(&start, &end)| (start, end)).collect();
                        assert!(holes.windows(2).all(|two| two[0].1 < two[1].0), "apart, or they were one");
                        assert_eq!(holes.iter().map(|&(start, end)| (end - start, start)).collect::<BTreeSet<_>>(), block.sizes);
                        assert_eq!(holes.iter().map(|&(start, end)| end - start).sum::<u64>(), block.left);
                    }
                    holes += pool.free_bytes(0);
                    looks += 1;
                }
            }
            (holes / looks >> 20, searching.as_nanos() / 40_000)
        };
        let (by_age, by_block, by_size) = (run(false, false), run(true, false), run(true, true));
        println!("(MiB empty inside the blocks, ns to find a place) | by age {by_age:?} | from the emptiest block {by_block:?} | and the smallest hole {by_size:?}");
        assert!(4 * by_block.0 < 3 * by_age.0 && 4 * by_size.0 < 3 * by_age.0);
    }

    #[test]
    fn gpu_spilled_host_image_bypasses_64mib_pool() -> Result<()> {
        let gpu = Gpu::open()?;
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width: 256, height: 256, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let img = unsafe { gpu.device.create_image(&info, None)? };
        let req = unsafe { gpu.device.get_image_memory_requirements(img) };
        let types = &gpu.memory.memory_types[..gpu.memory.memory_type_count as usize];
        let host = (0..types.len())
            .find(|&i| {
                req.memory_type_bits & (1 << i) != 0
                    && !types[i].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .expect("host memory type");
        let before = gpu.allocation_bytes(AllocationKind::Image);
        let mem = unsafe { ImageMemory::bind(&gpu, img, host as u32, req, false)? };
        let during = gpu.allocation_bytes(AllocationKind::Image) - before;
        assert!(!mem.pooled, "host-memory image must not allocate a 64 MiB ImagePool block");
        assert!(during < BLOCK_BYTES, "host-memory image over-allocated: {during} bytes");
        unsafe {
            gpu.device.destroy_image(img, None);
            mem.release(&gpu);
        }
        assert_eq!(
            gpu.allocation_bytes(AllocationKind::Image),
            before,
            "host-memory image must release 100% of memory immediately (no 64 MiB spare)"
        );
        Ok(())
    }
}
