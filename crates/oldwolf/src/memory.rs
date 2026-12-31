use std::{ffi::c_void, ptr::NonNull};

use anyhow::{Context, Result, ensure};
use ash::vk;
use windows_sys::Win32::{
    Foundation::{CloseHandle, INVALID_HANDLE_VALUE},
    System::{
        Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
            MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER,
            MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, MapViewOfFile3, PAGE_NOACCESS,
            PAGE_READWRITE, SEC_RESERVE, UnmapViewOfFile, VirtualAlloc, VirtualAlloc2, VirtualFree,
        },
        Threading::GetCurrentProcess,
    },
};

use crate::gpu::{AllocationKind, Gpu};

const HOST: vk::ExternalMemoryHandleTypeFlags =
    vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
const COHERENT: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
        | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
);

struct WindowsPages {
    base: NonNull<c_void>,
    aligned: NonNull<c_void>,
}

impl WindowsPages {
    fn new(size: usize, align: usize) -> Result<Self> {
        let reserve = size
            .checked_add(align - 1)
            .context("host allocation size overflow")?;
        // SAFETY: Windows chooses the address and commits the entire range.
        let allocation = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                reserve,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        let base = NonNull::new(allocation).ok_or_else(std::io::Error::last_os_error)?;
        let shift = base.as_ptr().addr().wrapping_neg() & (align - 1);
        // SAFETY: shift is at most align - 1 and at least size bytes follow.
        let aligned =
            unsafe { NonNull::new_unchecked(base.as_ptr().cast::<u8>().add(shift).cast()) };
        Ok(Self { base, aligned })
    }
}

impl Drop for WindowsPages {
    fn drop(&mut self) {
        // SAFETY: Vulkan no longer imports these pages, and base is the original reservation.
        unsafe { VirtualFree(self.base.as_ptr(), 0, MEM_RELEASE) };
    }
}

/// The GPU imports one stable view of this pagefile-backed section. A second
/// view stands in for a title VA mapping and may come and go independently.
struct SectionPages {
    canonical: MEMORY_MAPPED_VIEW_ADDRESS,
    title: MEMORY_MAPPED_VIEW_ADDRESS,
}

impl SectionPages {
    fn new(size: usize, alignment: usize) -> Result<Self> {
        // SAFETY: unnamed pagefile-backed section; the mapped views retain it.
        let section = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                (size as u64 >> 32) as u32,
                size as u32,
                std::ptr::null(),
            )
        };
        ensure!(
            !section.is_null(),
            "CreateFileMappingW: {}",
            std::io::Error::last_os_error()
        );
        let result = Self::map(section, size, alignment);
        // SAFETY: the two views have their own references or the error path freed them.
        unsafe { CloseHandle(section) };
        result
    }

    fn map(
        section: windows_sys::Win32::Foundation::HANDLE,
        size: usize,
        alignment: usize,
    ) -> Result<Self> {
        // SAFETY: the section is valid and its entire backing range is mapped.
        let canonical = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, size) };
        ensure!(
            !canonical.Value.is_null(),
            "MapViewOfFile: {}",
            std::io::Error::last_os_error()
        );
        let mut pages = Self {
            canonical,
            title: MEMORY_MAPPED_VIEW_ADDRESS {
                Value: std::ptr::null_mut(),
            },
        };
        ensure!(
            canonical.Value.addr().is_multiple_of(alignment),
            "canonical view does not meet Vulkan host import alignment"
        );
        // SAFETY: commit only the range reserved by MapViewOfFile and reserve a new title VA.
        let (committed, process) = unsafe {
            (
                VirtualAlloc(canonical.Value, size, MEM_COMMIT, PAGE_READWRITE),
                GetCurrentProcess(),
            )
        };
        ensure!(
            committed == canonical.Value,
            "commit section window: {}",
            std::io::Error::last_os_error()
        );
        let title_va = unsafe {
            VirtualAlloc2(
                process,
                std::ptr::null(),
                size,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            )
        };
        ensure!(
            !title_va.is_null(),
            "reserve the title placeholder: {}",
            std::io::Error::last_os_error()
        );
        // SAFETY: title_va is a section-sized placeholder. Mapping replaces it on success.
        pages.title = unsafe {
            MapViewOfFile3(
                section,
                process,
                title_va,
                0,
                size,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        if pages.title.Value.is_null() {
            let err = std::io::Error::last_os_error();
            // SAFETY: the failed map left title_va as a placeholder.
            unsafe { VirtualFree(title_va, 0, MEM_RELEASE) };
            return Err(err).context("map the title alias into its placeholder");
        }
        ensure!(
            pages.title.Value == title_va && title_va != canonical.Value,
            "section views are not distinct"
        );
        Ok(pages)
    }
}

impl Drop for SectionPages {
    fn drop(&mut self) {
        // SAFETY: imports have been released. Unmap the complete original views.
        unsafe {
            if !self.title.Value.is_null() {
                UnmapViewOfFile(self.title);
            }
            UnmapViewOfFile(self.canonical);
        }
    }
}

enum HostPages {
    Private(WindowsPages),
    Section(SectionPages),
    TitleWindow(MEMORY_MAPPED_VIEW_ADDRESS),
    TitleWindows(SectionWindows),
    /// The title's own committed pages (not XMem), imported in place.
    TitleHost(*mut c_void),
}

impl HostPages {
    fn imported_ptr(&self) -> *mut c_void {
        match self {
            Self::Private(pages) => pages.aligned.as_ptr(),
            Self::Section(pages) => pages.canonical.Value,
            Self::TitleWindow(view) => view.Value,
            Self::TitleWindows(windows) => windows.0[0].address,
            Self::TitleHost(address) => *address,
        }
    }

    fn title_ptr(&self) -> *mut c_void {
        match self {
            Self::Private(pages) => pages.aligned.as_ptr(),
            Self::Section(pages) => pages.title.Value,
            Self::TitleWindow(_) => std::ptr::null_mut(),
            Self::TitleWindows(windows) => windows.0[0].address,
            Self::TitleHost(address) => *address,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SectionRange {
    pub(crate) handle: usize,
    pub(crate) offset: u64,
    pub(crate) size: usize,
}

struct SectionWindow {
    address: *mut c_void,
    size: usize,
    mapped: bool,
}

struct SectionWindows(Vec<SectionWindow>);

impl SectionWindows {
    fn map(ranges: &[SectionRange], size: usize) -> Result<Self> {
        let total = ranges
            .iter()
            .try_fold(0usize, |sum, range| sum.checked_add(range.size));
        ensure!(
            total == Some(size) && ranges.len() > 1,
            "invalid stitched XMem extent"
        );
        // Each placeholder is owned independently after the split. Keeping the
        // owned views here pins the backing independently of the guest aliases.
        let process = unsafe { GetCurrentProcess() };
        let base = unsafe {
            VirtualAlloc2(
                process,
                std::ptr::null(),
                size,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            )
        };
        ensure!(
            !base.is_null(),
            "reserve stitched XMem aliases: {}",
            std::io::Error::last_os_error()
        );
        let mut windows = Self(vec![SectionWindow {
            address: base,
            size,
            mapped: false,
        }]);
        for range in &ranges[..ranges.len() - 1] {
            let last = windows.0.last_mut().expect("remaining XMem placeholder");
            ensure!(
                range.size != 0 && range.size < last.size,
                "invalid XMem placeholder split"
            );
            ensure!(
                unsafe {
                    VirtualFree(
                        last.address,
                        range.size,
                        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                    )
                } != 0,
                "split stitched XMem alias: {}",
                std::io::Error::last_os_error()
            );
            let remaining = SectionWindow {
                address: last.address.wrapping_byte_add(range.size),
                size: last.size - range.size,
                mapped: false,
            };
            last.size = range.size;
            windows.0.push(remaining);
        }
        for (view, range) in windows.0.iter_mut().zip(ranges) {
            let (section, offset, owned_hole) = if range.handle != 0 {
                (range.handle as _, range.offset, None)
            } else {
                // Demand-zero pagefile section for an unmapped XMem hole:
                // every VAD in the stitched host import stays MEM_MAPPED
                // PAGE_READWRITE, isolated per buffer, and freed on UnmapViewOfFile.
                let hole = unsafe {
                    CreateFileMappingW(
                        INVALID_HANDLE_VALUE,
                        std::ptr::null(),
                        PAGE_READWRITE,
                        (view.size as u64 >> 32) as u32,
                        view.size as u32,
                        std::ptr::null(),
                    )
                };
                ensure!(
                    !hole.is_null(),
                    "create zero section for XMem hole ({} bytes): {}",
                    view.size,
                    std::io::Error::last_os_error()
                );
                (hole, 0u64, Some(hole))
            };
            let pointer = unsafe {
                MapViewOfFile3(
                    section,
                    process,
                    view.address,
                    offset,
                    view.size,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if let Some(hole) = owned_hole {
                // SAFETY: the mapped view holds its own kernel reference (or map failed).
                unsafe { CloseHandle(hole) };
            }
            ensure!(
                !pointer.Value.is_null(),
                "map stitched XMem alias: {}",
                std::io::Error::last_os_error()
            );
            debug_assert_eq!(pointer.Value, view.address);
            view.mapped = true;
        }
        Ok(windows)
    }
}

impl Drop for SectionWindows {
    fn drop(&mut self) {
        for view in &self.0 {
            unsafe {
                if view.mapped {
                    UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: view.address,
                    });
                } else {
                    VirtualFree(view.address, 0, MEM_RELEASE);
                }
            }
        }
    }
}

impl Drop for HostPages {
    fn drop(&mut self) {
        if let Self::TitleWindow(view) = self {
            // SAFETY: this owned view outlives the Vulkan import.
            unsafe { UnmapViewOfFile(*view) };
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Placement {
    ImportedPrivate,
    ImportedSection,
    /// `core`: a core memory section import (`AllocationKind::CoreImport`).
    TitleSection { handle: usize, offset: u64, direct: bool, core: bool },
    TitleHost { address: usize },
    RawRootHost { address: usize },
    Mapped,
    Local,
    CopyLocal,
    CopyHost,
    Scratch,
    ScratchHost,
}

fn local_buffer_below_floor(headroom_active: bool, room: Option<u64>, bytes: u64, floor: u64) -> bool {
    headroom_active
        && room.is_some_and(|room| !crate::copy_backing::headroom_floor_allows(room, bytes, floor))
}

// (live objects, bound bytes) for ordinary host, contiguous XMem and stitched XMem.
static TITLE_IMPORTS: [[std::sync::atomic::AtomicU64; 2]; 3] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 3];

pub(crate) fn title_import_stats() -> [[u64; 2]; 3] {
    TITLE_IMPORTS.each_ref().map(|group| group.each_ref().map(|n| n.load(std::sync::atomic::Ordering::Relaxed)))
}

struct TitleImport {
    group: usize,
    guest_start: usize,
    requested: usize,
    bytes: u64,
    owner: &'static str,
}

static IMPORT_SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static LIVE_TITLE_IMPORTS: std::sync::Mutex<std::collections::BTreeMap<u64, TitleImport>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

pub(crate) fn report_largest_title_imports() {
    let imports = LIVE_TITLE_IMPORTS.lock().unwrap_or_else(|e| e.into_inner());
    let mut largest = imports.values().collect::<Vec<_>>();
    largest.sort_unstable_by_key(|item| std::cmp::Reverse(item.bytes));
    let rows = largest.into_iter().take(8).map(|item| format!(
        "guest={:#x} bytes={} requested={} kind={} owner={}",
        item.guest_start, item.bytes, item.requested,
        ["host", "xmem-contiguous", "xmem-stitched"][item.group], item.owner,
    )).collect::<Vec<_>>();
    drop(imports);
    for row in rows {
        eprintln!("oldwolf largest live import | {row}");
    }
}

pub(crate) struct Buffer {
    gpu: std::sync::Arc<Gpu>,
    pub(crate) handle: vk::Buffer,
    memory: vk::DeviceMemory,
    pub(crate) allocation_kind: AllocationKind,
    allocation_bytes: u64,
    local_span: Option<crate::image_memory::LocalBufferMemory>,
    /// A place between the textures, in a block of the image pool.
    hole: Option<crate::image_memory::ImageMemory>,
    title_import: Option<(u64, usize)>,
    pages: Option<HostPages>,
    mapped: Option<NonNull<c_void>>,
    pub(crate) cached_system_mapping: bool,
    invalidated: std::sync::atomic::AtomicBool,
    section_alive: Vec<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    pub(crate) copy_id: u64,
    pub(crate) direct_guest: Option<u64>,
    pub(crate) address: vk::DeviceAddress,
    pub(crate) size: vk::DeviceSize,
    pub(crate) windows: crate::buffer_views::Windows,
}

// SAFETY: the Windows pointers are opaque lifetimes and persistent mappings.
// Host access remains explicitly synchronized by the caller.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    /// The buffer's own device memory (for sparse binds of a section import).
    pub(crate) fn device_memory(&self) -> vk::DeviceMemory {
        self.memory
    }

    /// Where the buffer starts in [`Self::device_memory`], for who binds pages
    /// of a sparse buffer to that.
    pub(crate) fn memory_base(&self) -> u64 {
        self.hole.as_ref().map_or(0, |hole| hole.place().1)
    }

    /// As [`Self::block`], but in a hole between the textures.
    pub(crate) fn in_hole(gpu: &std::sync::Arc<Gpu>, hole: crate::image_memory::ImageMemory) -> Result<Self> {
        let size = hole.bytes();
        let ((memory, offset), kind) = (hole.place(), hole.memory_type());
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: info remains valid until the call returns; the hole is ours
        // until it is released, and nothing uses the buffer yet.
        unsafe {
            let handle = match gpu.device.create_buffer(&info, None) {
                Ok(handle) => handle,
                Err(e) => {
                    hole.release(gpu);
                    return Err(e).context("create a buffer in a hole");
                }
            };
            let needs = gpu.device.get_buffer_memory_requirements(handle);
            let fits = needs.memory_type_bits & 1 << kind != 0 && needs.size <= size && offset.is_multiple_of(needs.alignment);
            let bound = if fits {
                gpu.device.bind_buffer_memory(handle, memory, offset).context("bind a buffer in a hole")
            } else {
                Err(anyhow::anyhow!("a hole does not suit a buffer: {needs:?}"))
            };
            if let Err(e) = bound {
                gpu.device.destroy_buffer(handle, None);
                hole.release(gpu);
                return Err(e);
            }
            let address = gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(handle));
            Ok(Self {
                gpu: gpu.clone(),
                handle,
                memory,
                allocation_kind: AllocationKind::Image,
                allocation_bytes: 0,
                local_span: None,
                hole: Some(hole),
                title_import: None,
                pages: None,
                mapped: None,
                cached_system_mapping: false,
                invalidated: std::sync::atomic::AtomicBool::new(false),
                section_alive: Vec::new(),
                copy_id: 0,
                direct_guest: None,
                address,
                size,
                windows: Default::default(),
            })
        }
    }

    /// Plain VRAM that pages of a sparse buffer can be bound to
    /// (`core_memory::hot`): one allocation of its own, of a memory type in
    /// `types` (what the sparse buffer takes), that the CPU cannot see.
    pub(crate) fn block(gpu: &std::sync::Arc<Gpu>, size: u64, types: u32) -> Result<Self> {
        Self::on_card(gpu, size, types, false)
    }

    /// The same that the processor can write, and should not read: every load
    /// goes over the bus.
    pub(crate) fn window(gpu: &std::sync::Arc<Gpu>, size: u64) -> Result<Self> {
        let mut buffer = Self::on_card(gpu, size, u32::MAX, true)?;
        // SAFETY: the memory is host visible, the buffer's own and mapped once.
        let at = unsafe { gpu.device.map_memory(buffer.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
            .context("map card memory")?;
        buffer.mapped = Some(NonNull::new(at).context("driver returned a null mapping")?);
        crate::memory_census::record(at.addr(), crate::memory_census::Owner::Vulkan);
        Ok(buffer)
    }

    fn on_card(gpu: &std::sync::Arc<Gpu>, size: u64, types: u32, host: bool) -> Result<Self> {
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: info remains valid until the call returns.
        let handle = unsafe { gpu.device.create_buffer(&info, None) }.context("create VRAM block")?;
        // SAFETY: a live buffer of this device.
        let needs = unsafe { gpu.device.get_buffer_memory_requirements(handle) };
        let made = (|| {
            use vk::MemoryPropertyFlags as P;
            let kinds = &gpu.memory.memory_types[..gpu.memory.memory_type_count as usize];
            let kind = kinds
                .iter()
                .enumerate()
                .position(|(i, t)| {
                    needs.memory_type_bits & types & 1 << i != 0
                        && t.property_flags.contains(P::DEVICE_LOCAL)
                        && t.property_flags.contains(P::HOST_VISIBLE | P::HOST_COHERENT) == host
                })
                .context("no such type of VRAM")?;
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(kind as u32)
                .push_next(&mut flags);
            // SAFETY: info remains valid until the call returns; the memory is
            // freed with the buffer that owns it.
            let memory = unsafe { gpu.allocate_memory(&info, AllocationKind::LocalBuffer) }.context("allocate VRAM block")?;
            // SAFETY: fresh memory of the size the buffer asked for.
            if let Err(e) = unsafe { gpu.device.bind_buffer_memory(handle, memory, 0) } {
                // SAFETY: nothing uses the memory yet.
                unsafe { gpu.free_memory(memory, AllocationKind::LocalBuffer, needs.size) };
                return Err(e).context("bind VRAM block");
            }
            Ok(memory)
        })();
        let memory = match made {
            Ok(memory) => memory,
            Err(e) => {
                // SAFETY: nothing uses the buffer yet.
                unsafe { gpu.device.destroy_buffer(handle, None) };
                return Err(e);
            }
        };
        // SAFETY: a live, bound buffer created with SHADER_DEVICE_ADDRESS.
        let address = unsafe {
            gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(handle))
        };
        Ok(Self {
            gpu: gpu.clone(),
            handle,
            memory,
            allocation_kind: AllocationKind::LocalBuffer,
            allocation_bytes: needs.size,
            local_span: None,
            hole: None,
            title_import: None,
            pages: None,
            mapped: None,
            cached_system_mapping: false,
            invalidated: std::sync::atomic::AtomicBool::new(false),
            section_alive: Vec::new(),
            copy_id: 0,
            direct_guest: None,
            address,
            size,
            windows: Default::default(),
        })
    }

    /// An empty sparse buffer the core memory model binds title section
    /// imports (and later device-local pages) into, page by page, so a title
    /// range that crosses views has one GPU address. No memory of its own.
    /// `residency`: pages may stay unbound (`SPARSE_RESIDENCY`; needs
    /// `gpu.sparse_residency`).
    pub(crate) fn sparse(gpu: &std::sync::Arc<Gpu>, size: u64, residency: bool) -> Result<Self> {
        ensure!(gpu.sparse_binding, "device has no sparse binding");
        ensure!(!residency || gpu.sparse_residency, "device has no sparse residency buffers");
        let flags = if residency {
            vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY
        } else {
            vk::BufferCreateFlags::SPARSE_BINDING
        };
        let usage = vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER;
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(HOST);
        let info = vk::BufferCreateInfo::default()
            .flags(flags)
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external);
        // SAFETY: info remains valid until the call returns.
        let handle = unsafe { gpu.device.create_buffer(&info, None) }.context("create sparse buffer")?;
        // SAFETY: a live buffer created with SHADER_DEVICE_ADDRESS.
        let address = unsafe {
            gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(handle))
        };
        Ok(Self {
            gpu: gpu.clone(),
            handle,
            memory: vk::DeviceMemory::null(),
            allocation_kind: AllocationKind::HostImport,
            allocation_bytes: 0,
            local_span: None,
            hole: None,
            title_import: None,
            pages: None,
            mapped: None,
            cached_system_mapping: false,
            invalidated: std::sync::atomic::AtomicBool::new(false),
            section_alive: Vec::new(),
            copy_id: 0,
            direct_guest: None,
            address,
            size,
            windows: Default::default(),
        })
    }

    pub(crate) fn scratch(gpu: &std::sync::Arc<Gpu>, size: u64) -> Result<Self> {
        if !crate::image_memory::shared_budget() {
            return Self::new(gpu, size, Placement::Local);
        }
        let room = if crate::copy_backing::vram_headroom_active() {
            crate::copy_backing::refresh_local_room(gpu)
        } else {
            crate::copy_backing::local_room()
        };
        if crate::copy_backing::headroom_floor_allows(room, size, crate::copy_backing::vram_floor()) {
            match Self::new(gpu, size, Placement::Scratch) {
                Ok(buffer) => return Ok(buffer),
                Err(error) if !crate::copy_backing::allocation_error(&error) => return Err(error),
                Err(_) => {}
            }
        }
        Self::new(gpu, size, Placement::ScratchHost)
    }


    pub(crate) fn set_section_alive(
        &mut self,
        flags: Vec<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) {
        self.section_alive = flags;
    }

    pub(crate) fn invalidate_import(&self) {
        self.invalidated.store(true, std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn is_dead(&self) -> bool {
        !crate::copy_backing::current(self.copy_id)
            || self.invalidated.load(std::sync::atomic::Ordering::Acquire) || self.section_alive
            .iter()
            .any(|alive| !alive.load(std::sync::atomic::Ordering::Acquire))
    }

    pub(crate) fn is_host_scratch(&self) -> bool {
        self.allocation_kind == AllocationKind::ScratchHost
    }

    pub(crate) fn mapping(&self) -> Option<NonNull<c_void>> {
        self.mapped
    }

    pub(crate) fn coherent_address(&self) -> Option<NonNull<c_void>> {
        if self.copy_id != 0 {
            return crate::copy_backing::cpu_address(self.copy_id).and_then(|address| NonNull::new(address as *mut c_void));
        }
        self.mapped.or_else(|| {
            self.pages
                .as_ref()
                .and_then(|pages| NonNull::new(pages.imported_ptr()))
        })
    }

    pub(crate) fn new(
        gpu: &std::sync::Arc<Gpu>,
        size: vk::DeviceSize,
        placement: Placement,
    ) -> Result<Self> {
        Self::with_usage(gpu, size, placement, vk::BufferUsageFlags::empty())
    }

    pub(crate) fn with_usage(
        gpu: &std::sync::Arc<Gpu>,
        size: vk::DeviceSize,
        placement: Placement,
        extra_usage: vk::BufferUsageFlags,
    ) -> Result<Self> {
        Self::create(gpu, size, placement, extra_usage, &[])
    }

    pub(crate) fn from_title_ranges(
        gpu: &std::sync::Arc<Gpu>,
        size: u64,
        extra_usage: vk::BufferUsageFlags,
        ranges: &[SectionRange],
    ) -> Result<Self> {
        let first = ranges.first().context("missing XMem backing")?;
        let placement = Placement::TitleSection {
            handle: first.handle,
            offset: first.offset,
            direct: false,
            core: false,
        };
        Self::create(gpu, size, placement, extra_usage, ranges)
    }

    pub(crate) fn from_direct_xmem(
        gpu: &std::sync::Arc<Gpu>, size: u64, ranges: &[SectionRange],
    ) -> Result<Self> {
        Self::direct_xmem(gpu, size, ranges, false)
    }

    /// One whole core memory section, imported once (`guest::core_memory`).
    pub(crate) fn from_core_section(
        gpu: &std::sync::Arc<Gpu>, size: u64, ranges: &[SectionRange],
    ) -> Result<Self> {
        Self::direct_xmem(gpu, size, ranges, true)
    }

    fn direct_xmem(
        gpu: &std::sync::Arc<Gpu>, size: u64, ranges: &[SectionRange], core: bool,
    ) -> Result<Self> {
        let first = ranges.first().context("missing XMem backing")?;
        let placement = Placement::TitleSection { handle: first.handle, offset: first.offset, direct: true, core };
        Self::create(
            gpu, size, placement,
            vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER,
            ranges,
        )
    }

    /// Imports the title's committed pages at `address` (aligned to the
    /// driver's host import alignment) without a copy.
    pub(crate) fn from_title_host(
        gpu: &std::sync::Arc<Gpu>,
        address: usize,
        size: u64,
        extra_usage: vk::BufferUsageFlags,
    ) -> Result<Self> {
        Self::create(gpu, size, Placement::TitleHost { address }, extra_usage, &[])
    }

    pub(crate) fn from_raw_root_host(
        gpu: &std::sync::Arc<Gpu>,
        address: usize,
        size: u64,
    ) -> Result<Self> {
        Self::with_usage(gpu, size, Placement::RawRootHost { address }, vk::BufferUsageFlags::empty())
    }

    pub(crate) fn note_title_import(&mut self, group: usize, guest_start: usize, requested: usize, owner: &'static str) {
        use std::sync::atomic::Ordering::Relaxed;
        if crate::gpu::memory_log_on() {
            let id = IMPORT_SEQUENCE.fetch_add(1, Relaxed);
            self.title_import = Some((id, group));
            crate::fault::title_range(self.handle, guest_start as u64, requested as u64);
            LIVE_TITLE_IMPORTS.lock().unwrap_or_else(|e| e.into_inner()).insert(id, TitleImport {
                group, guest_start, requested, bytes: self.allocation_bytes, owner,
            });
            TITLE_IMPORTS[group][0].fetch_add(1, Relaxed);
            TITLE_IMPORTS[group][1].fetch_add(self.allocation_bytes, Relaxed);
        }
    }

    fn create(
        gpu: &std::sync::Arc<Gpu>,
        size: u64,
        placement: Placement,
        extra_usage: vk::BufferUsageFlags,
        ranges: &[SectionRange],
    ) -> Result<Self> {
        Self::create_inner(gpu, size, placement, extra_usage, ranges, false)
    }

    /// Try the separate local guard pool first. Under allocation pressure use
    /// the original allocator, including its normal headroom and spill policy.
    pub(crate) fn guard(gpu: &std::sync::Arc<Gpu>, size: u64, usage: vk::BufferUsageFlags) -> Result<Self> {
        match Self::create_inner(gpu, size, Placement::CopyLocal, usage, &[], true) {
            Err(e) if crate::copy_backing::allocation_error(&e) => Self::with_usage(gpu, size, Placement::Local, usage),
            result => result,
        }
    }

    fn create_inner(
        gpu: &std::sync::Arc<Gpu>,
        size: u64,
        placement: Placement,
        extra_usage: vk::BufferUsageFlags,
        ranges: &[SectionRange],
        guard: bool,
    ) -> Result<Self> {
        ensure!(
            !crate::copy_backing::enabled() || !matches!(placement, Placement::TitleHost { .. } | Placement::TitleSection { direct: false, .. }),
            "copy backing cannot import title memory",
        );
        let usage = vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | extra_usage;
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(HOST);
        let mut info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let alignment = if matches!(
            placement,
            Placement::ImportedPrivate
                | Placement::ImportedSection
                | Placement::TitleSection { .. }
                | Placement::TitleHost { .. }
                | Placement::RawRootHost { .. }
        ) {
            let align = gpu
                .host_alignment
                .context("Vulkan device does not advertise VK_EXT_external_memory_host")?;
            let external_info = vk::PhysicalDeviceExternalBufferInfo::default()
                .usage(usage)
                .handle_type(HOST);
            let mut props = vk::ExternalBufferProperties::default();
            // SAFETY: query for the same buffer flags and usage supplied below.
            unsafe {
                gpu.instance.get_physical_device_external_buffer_properties(
                    gpu.physical,
                    &external_info,
                    &mut props,
                )
            };
            ensure!(
                props
                    .external_memory_properties
                    .external_memory_features
                    .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE),
                "driver cannot import host memory into an addressable storage and transfer buffer",
            );
            info = info.push_next(&mut external);
            Some(align)
        } else {
            None
        };

        // SAFETY: info remains valid until the call returns.
        let handle = unsafe { gpu.device.create_buffer(&info, None) }.context("create buffer")?;
        let mut allocation_kind = match placement {
            Placement::CopyLocal if guard => AllocationKind::Guard,
            Placement::Mapped => AllocationKind::MappedBuffer,
            Placement::CopyHost if crate::image_memory::shared_budget() => AllocationKind::HostCopy,
            Placement::Scratch => AllocationKind::Scratch,
            Placement::ScratchHost => AllocationKind::ScratchHost,
            Placement::Local | Placement::CopyLocal | Placement::CopyHost => AllocationKind::LocalBuffer,
            Placement::TitleSection { core: true, .. } => AllocationKind::CoreImport,
            _ => AllocationKind::HostImport,
        };
        let mut buffer = Self {
            gpu: gpu.clone(),
            handle,
            memory: vk::DeviceMemory::null(),
            allocation_kind,
            allocation_bytes: 0,
            local_span: None,
            hole: None,
            title_import: None,
            pages: None,
            mapped: None,
            cached_system_mapping: false,
            invalidated: std::sync::atomic::AtomicBool::new(false),
            section_alive: Vec::new(),
            copy_id: 0,
            direct_guest: None,
            address: 0,
            size,
            windows: Default::default(),
        };
        // SAFETY: this buffer belongs to gpu.device and will remain alive through memory binding.
        let shared_budget = crate::image_memory::shared_budget();
        let map_owned = placement == Placement::Mapped || (shared_budget && placement == Placement::CopyHost);
        let pool_local = if shared_budget {
            matches!(placement, Placement::Local | Placement::CopyLocal | Placement::CopyHost | Placement::Mapped | Placement::Scratch | Placement::ScratchHost)
        } else {
            matches!(placement, Placement::Local | Placement::CopyLocal | Placement::CopyHost) && crate::image_memory::budgeted()
        };
        let mut dedicated_requirements = vk::MemoryDedicatedRequirements::default();
        let requirements = if pool_local {
            let mut result = vk::MemoryRequirements2::default().push_next(&mut dedicated_requirements);
            let info = vk::BufferMemoryRequirementsInfo2::default().buffer(handle);
            unsafe { gpu.device.get_buffer_memory_requirements2(&info, &mut result) };
            result.memory_requirements
        } else {
            unsafe { gpu.device.get_buffer_memory_requirements(handle) }
        };
        let mut size_bytes = requirements.size;
        let mut candidates = requirements.memory_type_bits;
        let mut importer = vk::ImportMemoryHostPointerInfoEXT::default();
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(handle);
        let mut allocation = vk::MemoryAllocateInfo::default().push_next(&mut flags);
        if let Some(align) = alignment {
            size_bytes = size_bytes
                .checked_next_multiple_of(align as u64)
                .context("import size overflow")?;
            ensure!(
                size_bytes == requirements.size,
                "buffer allocation size does not match driver import alignment"
            );
            let size = usize::try_from(size_bytes)?;
            let pages = match placement {
                Placement::ImportedSection => HostPages::Section(SectionPages::new(size, align)?),
                Placement::TitleSection { .. } if ranges.len() > 1 => {
                    HostPages::TitleWindows(SectionWindows::map(ranges, size)?)
                }
                Placement::TitleSection { handle, offset, .. } => {
                    ensure!(handle != 0, "single XMem window cannot be an unmapped hole");
                    // SAFETY: the caller provides a live XMem section with a committed
                    // window. This separate view retains it across title VA remaps.
                    let view = unsafe {
                        MapViewOfFile(
                            handle as _,
                            FILE_MAP_WRITE,
                            (offset >> 32) as u32,
                            offset as u32,
                            size,
                        )
                    };
                    ensure!(
                        !view.Value.is_null(),
                        "map canonical XMem window: {}",
                        std::io::Error::last_os_error()
                    );
                    HostPages::TitleWindow(view)
                }
                Placement::TitleHost { address } | Placement::RawRootHost { address } =>
                    HostPages::TitleHost(address as *mut c_void),
                _ => HostPages::Private(WindowsPages::new(size, align)?),
            };
            ensure!(
                pages.imported_ptr().addr().is_multiple_of(align),
                "host import address alignment"
            );
            let extension = ash::ext::external_memory_host::Device::new(&gpu.instance, &gpu.device);
            let mut properties = vk::MemoryHostPointerPropertiesEXT::default();
            // SAFETY: pages are committed, aligned, live and have never been imported.
            unsafe {
                (extension.fp().get_memory_host_pointer_properties_ext)(
                    gpu.device.handle(),
                    HOST,
                    pages.imported_ptr(),
                    &mut properties,
                )
                .result()
            }
            .context("query import memory types for Windows pages")?;
            candidates &= properties.memory_type_bits;
            importer = importer
                .handle_type(HOST)
                .host_pointer(pages.imported_ptr());
            buffer.pages = Some(pages);
            allocation = allocation.push_next(&mut importer);
        } else {
            allocation = allocation.push_next(&mut dedicated);
        }

        let required = match placement {
            Placement::ImportedPrivate
            | Placement::ImportedSection
            | Placement::TitleSection { .. }
            | Placement::TitleHost { .. }
            | Placement::RawRootHost { .. }
            | Placement::Mapped | Placement::CopyHost => COHERENT,
            Placement::Local | Placement::CopyLocal | Placement::Scratch => vk::MemoryPropertyFlags::DEVICE_LOCAL,
            Placement::ScratchHost => COHERENT,
        };
        let memory_type = (0..gpu.memory.memory_type_count)
            .filter(|&i| candidates & (1 << i) != 0)
            .filter(|&i| gpu.memory.memory_types[i as usize].property_flags.contains(required))
            .max_by_key(|&i| {
                let flags = gpu.memory.memory_types[i as usize].property_flags;
                match placement {
                    Placement::ImportedPrivate | Placement::ImportedSection | Placement::TitleSection { .. } | Placement::TitleHost { .. } | Placement::RawRootHost { .. } => (false, flags.contains(vk::MemoryPropertyFlags::HOST_CACHED)),
                    Placement::Mapped => (shared_budget && !flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL), flags.contains(vk::MemoryPropertyFlags::HOST_CACHED)),
                    Placement::Local | Placement::CopyLocal | Placement::Scratch => (false, !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)),
                    Placement::CopyHost | Placement::ScratchHost => (
                        !flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
                        flags.contains(vk::MemoryPropertyFlags::HOST_CACHED),
                    ),
                }
            })
            .with_context(|| format!("no memory type supports required flags {required:?}; candidate mask 0x{candidates:x}"))?;
        let mut selected_memory_type = memory_type;
        let allow_over_floor = !crate::copy_backing::vram_headroom_active()
            || !matches!(placement, Placement::Local | Placement::CopyLocal | Placement::Scratch);
        let mut span = if pool_local && dedicated_requirements.requires_dedicated_allocation == vk::FALSE {
            gpu.local_buffer_pool.lock().unwrap_or_else(|e| e.into_inner()).take(
                gpu,
                selected_memory_type,
                requirements,
                map_owned,
                allocation_kind,
                allow_over_floor,
            )?
        } else {
            None
        };
        let mut spilled_local = false;
        if span.is_none()
            && crate::copy_backing::vram_headroom_active()
            && matches!(placement, Placement::Local | Placement::CopyLocal | Placement::Scratch)
        {
            let floor = crate::copy_backing::vram_floor();
            let local_heap = gpu.memory.memory_types[selected_memory_type as usize].heap_index;
            let mut room = gpu.heap_room(local_heap);
            if local_buffer_below_floor(true, room, size_bytes, floor) {
                gpu.trim_memory_blocks();
                room = gpu.heap_room(local_heap);
            }
            if local_buffer_below_floor(true, room, size_bytes, floor) {
                match placement {
                    Placement::CopyLocal => {
                        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
                            .context("local copy vram headroom floor");
                    }
                    Placement::Scratch => {
                        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
                            .context("local scratch vram headroom floor");
                    }
                    Placement::Local => {
                        if let Some(host_type) = (0..gpu.memory.memory_type_count)
                            .filter(|&i| candidates & (1 << i) != 0)
                            .filter(|&i| {
                                !gpu.memory.memory_types[i as usize]
                                    .property_flags
                                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                            })
                            .max_by_key(|&i| {
                                let flags = gpu.memory.memory_types[i as usize].property_flags;
                                (
                                    !flags.contains(vk::MemoryPropertyFlags::HOST_CACHED),
                                    flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT),
                                )
                            })
                        {
                            let host_kind = if shared_budget {
                                AllocationKind::HostCopy
                            } else {
                                allocation_kind
                            };
                            let host_span = if pool_local
                                && dedicated_requirements.requires_dedicated_allocation == vk::FALSE
                            {
                                gpu.local_buffer_pool
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .take(gpu, host_type, requirements, false, host_kind, true)?
                            } else {
                                None
                            };
                            selected_memory_type = host_type;
                            allocation_kind = host_kind;
                            buffer.allocation_kind = host_kind;
                            span = host_span;
                            spilled_local = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        let allocation = allocation
            .allocation_size(size_bytes)
            .memory_type_index(selected_memory_type);
        // SAFETY: allocation chains refer to the same live buffer and the correct aligned range.
        unsafe {
            let offset = if let Some(span) = span {
                buffer.memory = span.memory;
                let offset = span.offset;
                buffer.local_span = Some(span);
                offset
            } else {
                if placement == Placement::Scratch
                    && gpu.allocation_bytes(allocation_kind).saturating_add(size_bytes) > crate::copy_backing::SCRATCH_BUDGET
                {
                    return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY).context("local scratch budget");
                }
                match gpu.allocate_memory(&allocation, allocation_kind) {
                    Ok(memory) => {
                        buffer.memory = memory;
                        buffer.allocation_bytes = size_bytes;
                        0
                    }
                    Err(host_error)
                        if spilled_local && !crate::guest::is_device_lost(&host_error) =>
                    {
                        spilled_local = false;
                        allocation_kind = AllocationKind::LocalBuffer;
                        buffer.allocation_kind = allocation_kind;
                        let local_span = if pool_local
                            && crate::image_memory::small_buffer_pool_on()
                            && dedicated_requirements.requires_dedicated_allocation == vk::FALSE
                        {
                            gpu.local_buffer_pool
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .take(gpu, memory_type, requirements, false, allocation_kind, true)
                                .ok()
                                .flatten()
                        } else {
                            None
                        };
                        if let Some(span) = local_span {
                            buffer.memory = span.memory;
                            let off = span.offset;
                            buffer.local_span = Some(span);
                            off
                        } else {
                            let fallback = allocation.memory_type_index(memory_type);
                            buffer.memory = gpu
                                .allocate_memory(&fallback, allocation_kind)
                                .with_context(|| {
                                    format!("system-memory local buffer spill failed: {host_error:#}")
                                })?;
                            buffer.allocation_bytes = size_bytes;
                            0
                        }
                    }
                    Err(error) => return Err(error),
                }
            };
            gpu.device
                .bind_buffer_memory(handle, buffer.memory, offset)
                .context("bind buffer memory")?;
            buffer.address = gpu
                .device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(handle));
        }
        if spilled_local {
            static SPILLED_BYTES: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            static SPILLED_COUNT: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            let total = SPILLED_BYTES.fetch_add(size_bytes, std::sync::atomic::Ordering::Relaxed)
                + size_bytes;
            let n = SPILLED_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                let room_mib = gpu
                    .heap_room(gpu.memory.memory_types[memory_type as usize].heap_index)
                    .map(|r| r >> 20);
                eprintln!(
                    "oldwolf local buffer in system memory | n={n} total_mib={} bytes={} room_mib={room_mib:?} floor_mib={}",
                    total >> 20,
                    size_bytes,
                    crate::copy_backing::vram_floor() >> 20,
                );
            }
        }
        ensure!(
            buffer.address != 0,
            "driver returned a null buffer device address"
        );
        if let Some(span) = &buffer.local_span {
            buffer.mapped = span.mapping.and_then(|base| NonNull::new(base as *mut c_void));
        } else if map_owned {
            // SAFETY: memory_type satisfies HOST_VISIBLE and the entire allocation belongs to this buffer.
            let ptr = unsafe {
                gpu.device.map_memory(
                    buffer.memory,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                )
            }
            .context("map coherent Vulkan memory")?;
            buffer.mapped = Some(NonNull::new(ptr).context("driver returned a null mapping")?);
            crate::memory_census::record(ptr.addr(), crate::memory_census::Owner::Vulkan);
        }
        let selected = gpu.memory.memory_types[selected_memory_type as usize].property_flags;
        buffer.cached_system_mapping = buffer.mapped.is_some()
            && selected.contains(vk::MemoryPropertyFlags::HOST_CACHED | vk::MemoryPropertyFlags::HOST_COHERENT)
            && !selected.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let flags = gpu.memory.memory_types[memory_type as usize].property_flags;
        if let Placement::RawRootHost { address } = placement {
            eprintln!(
                "oldwolf root in place memory | guest={address:#x} bytes={size_bytes} alignment={} type={memory_type} flags={flags:?}",
                alignment.unwrap()
            );
        }
        if matches!(
            placement,
            Placement::ImportedPrivate
                | Placement::ImportedSection
                | Placement::TitleSection { .. }
                | Placement::TitleHost { .. }
                | Placement::RawRootHost { .. }
        ) {
            static IMPORTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = IMPORTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                println!(
                    "oldwolf imported memory | n={n} bytes={size_bytes} alignment={} type={memory_type} {flags:?}",
                    alignment.unwrap()
                );
            }
        }
        crate::fault::created(buffer.handle, buffer.address, buffer.size, match placement {
            Placement::Mapped => "mapped",
            Placement::CopyHost => "owned-copy-host",
            Placement::CopyLocal => "owned-copy-local",
            Placement::Local if spilled_local => "device-local-spilled",
            Placement::Local => "device-local",
            Placement::Scratch => "scratch-local",
            Placement::ScratchHost => "scratch-host",
            _ => "imported",
        });
        crate::fault::memory(buffer.handle, buffer.memory, buffer.local_span.as_ref().map_or(0, |span| span.offset), size_bytes);
        Ok(buffer)
    }

    // SAFETY: the caller must hold CPU ownership of the range, with no pending GPU access.
    pub(crate) unsafe fn host_words(&mut self) -> &mut [u32] {
        let ptr = self
            .pages
            .as_ref()
            .and_then(|pages| NonNull::new(pages.title_ptr()))
            .or(self.mapped)
            .expect("CPU-visible buffer");
        // SAFETY: both allocation paths return aligned storage covering size bytes. Visibility
        // and synchronization for CPU access are the caller's responsibility.
        unsafe {
            std::slice::from_raw_parts_mut(ptr.as_ptr().cast::<u32>(), self.size as usize / 4)
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        crate::fault::destroyed(self.handle);
        crate::copy_backing::release(self.copy_id);
        self.windows.release(&self.gpu);
        // SAFETY: no submitted work is pending when the buffer owner releases it.
        // Field destruction frees the host pages after the Vulkan import is freed.
        unsafe {
            let device = &self.gpu.device;
            if let Some(mapping) = self.mapped
                && self.local_span.is_none()
            {
                crate::memory_census::release(mapping.as_ptr().addr(), crate::memory_census::Owner::Vulkan);
                device.unmap_memory(self.memory);
            }
            device.destroy_buffer(self.handle, None);
            if let Some(hole) = self.hole.take() {
                hole.release(&self.gpu);
            } else if let Some(span) = self.local_span.take() {
                let emptied = self.gpu.local_buffer_pool.lock().unwrap_or_else(|e| e.into_inner()).release(&self.gpu, span);
                // Not under the lock: the order thread wants the pool too.
                if let Some(emptied) = emptied {
                    emptied.free(&self.gpu);
                }
            } else if self.memory != vk::DeviceMemory::null() {
                self.gpu.free_memory(self.memory, self.allocation_kind, self.allocation_bytes);
            }
        }
        if let Some((id, group)) = self.title_import {
            use std::sync::atomic::Ordering::Relaxed;
            LIVE_TITLE_IMPORTS.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
            TITLE_IMPORTS[group][0].fetch_sub(1, Relaxed);
            TITLE_IMPORTS[group][1].fetch_sub(self.allocation_bytes, Relaxed);
        }
    }
}

#[cfg(test)]
mod vram_headroom_tests {
    use super::*;

    #[test]
    fn local_buffer_floor_check_triggers_only_when_headroom_active() {
        let floor = 1024 << 20;
        let mesh_replay = 96 << 20;
        assert!(!local_buffer_below_floor(false, Some(501 << 20), mesh_replay, floor));
        assert!(local_buffer_below_floor(true, Some(501 << 20), mesh_replay, floor));
        assert!(local_buffer_below_floor(true, Some(floor + mesh_replay - 1), mesh_replay, floor));
        assert!(!local_buffer_below_floor(true, Some(floor + mesh_replay), mesh_replay, floor));
        assert!(!local_buffer_below_floor(true, None, mesh_replay, floor));
    }
}
