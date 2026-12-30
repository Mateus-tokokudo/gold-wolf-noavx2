//! Narrow Vulkan barrier scopes mapped from D3D12.X resource barriers,
//! enhanced barrier groups, and `SyncTopOfPipeX` / `SyncBottomOfPipeX` flags.
//!
//! Every D3D12.X constant here is grounded in `Scarlett/d3d12_xs.h` (GDKX 261000).
//! Anything unknown, `COMMON`, aliasing, depth-write exit (RX 580 Hi-Z quirk on
//! AMD 25.8.1), or whole-GPU sync flag stays [`SyncScope::FULL`].

use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};

/// `OLDWOLF_NARROW_BARRIERS=1`: record the narrowest correct Vulkan
/// `MemoryBarrier2` scope for title barriers instead of draining the whole GPU.
/// Default OFF so A/B runs compare directly against full barriers.
pub(in crate::direct) fn narrow_barriers() -> bool {
    static SAID: std::sync::Once = std::sync::Once::new();
    let on = crate::live::on(crate::live::Id::NarrowBarriers);
    if on {
        SAID.call_once(|| eprintln!("oldwolf narrow barriers | enabled=1"));
    }
    on
}

// ---- Vulkan stage / access building blocks ----
// OldWolf enables compute, vertex, geometry, and fragment stages (no tessellation
// and no hardware mesh/task stages; console mesh shaders execute as compute).

const NON_PIXEL_SHADERS: S = S::from_raw(
    S::COMPUTE_SHADER.as_raw() | S::VERTEX_SHADER.as_raw() | S::GEOMETRY_SHADER.as_raw(),
);
const ALL_SHADERS: S = S::from_raw(NON_PIXEL_SHADERS.as_raw() | S::FRAGMENT_SHADER.as_raw());
const DEPTH_STAGES: S = S::from_raw(
    S::EARLY_FRAGMENT_TESTS.as_raw() | S::LATE_FRAGMENT_TESTS.as_raw(),
);

const SHADER_WRITES: A = crate::gpu::SHADER_WRITES;
const SHADER_READS: A = A::from_raw(
    A::SHADER_READ.as_raw()
        | A::SHADER_SAMPLED_READ.as_raw()
        | A::SHADER_STORAGE_READ.as_raw()
        | A::UNIFORM_READ.as_raw(),
);
const UAV_DST_ACCESS: A = A::from_raw(
    SHADER_READS.as_raw() | SHADER_WRITES.as_raw() | A::INDIRECT_COMMAND_READ.as_raw(),
);
const COLOR_RW: A = A::from_raw(
    A::COLOR_ATTACHMENT_READ.as_raw() | A::COLOR_ATTACHMENT_WRITE.as_raw(),
);
const DEPTH_RW: A = A::from_raw(
    A::DEPTH_STENCIL_ATTACHMENT_READ.as_raw() | A::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw(),
);
const MEMORY_RW: A = A::from_raw(A::MEMORY_READ.as_raw() | A::MEMORY_WRITE.as_raw());
const TRANSFER_RW: A = A::from_raw(A::TRANSFER_READ.as_raw() | A::TRANSFER_WRITE.as_raw());

// ---- GDKX D3D12_RESOURCE_STATES (`d3d12_xs.h:15570-15625`) ----

const STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0001;
const STATE_INDEX_BUFFER: u32 = 0x0002;
const STATE_RENDER_TARGET: u32 = 0x0004;
const STATE_UNORDERED_ACCESS: u32 = 0x0008;
const STATE_DEPTH_WRITE: u32 = 0x0010;
const STATE_DEPTH_READ: u32 = 0x0020;
const STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0040;
const STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0080;
const STATE_INDIRECT_ARGUMENT: u32 = 0x0200;
const STATE_COPY_DEST: u32 = 0x0400;
const STATE_COPY_SOURCE: u32 = 0x0800;
const STATE_RESOLVE_DEST: u32 = 0x1000;
const STATE_RESOLVE_SOURCE: u32 = 0x2000;

const STATE_WRITE_MASK: u32 = STATE_RENDER_TARGET
    | STATE_UNORDERED_ACCESS
    | STATE_DEPTH_WRITE
    | STATE_COPY_DEST
    | STATE_RESOLVE_DEST;

/// Mapped `D3D12_RESOURCE_STATES` bits (excludes `COMMON`, `STREAM_OUT`, `PRESENT`,
/// `RAYTRACING_*`, `SHADING_RATE_SOURCE`, `VIDEO_*`, and unknown bits).
const STATE_KNOWN_MASK: u32 = STATE_VERTEX_AND_CONSTANT_BUFFER
    | STATE_INDEX_BUFFER
    | STATE_RENDER_TARGET
    | STATE_UNORDERED_ACCESS
    | STATE_DEPTH_WRITE
    | STATE_DEPTH_READ
    | STATE_NON_PIXEL_SHADER_RESOURCE
    | STATE_PIXEL_SHADER_RESOURCE
    | STATE_INDIRECT_ARGUMENT
    | STATE_COPY_DEST
    | STATE_COPY_SOURCE
    | STATE_RESOLVE_DEST
    | STATE_RESOLVE_SOURCE;

/// Xbox compression/metadata preserve modifiers (`d3d12_xs.h:15608-15624`).
/// Stripped only when at least one mapped base state bit remains.
const STATE_XBOX_PRESERVE_MASK: u32 = 0x7E00_0000;

// ---- GDKX D3D12_BARRIER_SYNC (`d3d12_xs.h:25700-25726`) ----

const BSYNC_ALL: u32 = 0x0000_0001;
const BSYNC_DRAW: u32 = 0x0000_0002;
const BSYNC_INDEX_INPUT: u32 = 0x0000_0004;
const BSYNC_VERTEX_SHADING: u32 = 0x0000_0008;
const BSYNC_PIXEL_SHADING: u32 = 0x0000_0010;
const BSYNC_DEPTH_STENCIL: u32 = 0x0000_0020;
const BSYNC_RENDER_TARGET: u32 = 0x0000_0040;
const BSYNC_COMPUTE_SHADING: u32 = 0x0000_0080;
const BSYNC_COPY: u32 = 0x0000_0200;
const BSYNC_RESOLVE: u32 = 0x0000_0400;
const BSYNC_EXECUTE_INDIRECT: u32 = 0x0000_0800;
const BSYNC_ALL_SHADING: u32 = 0x0000_1000;
const BSYNC_NON_PIXEL_SHADING: u32 = 0x0000_2000;
const BSYNC_CLEAR_UAV: u32 = 0x0000_8000;

const BSYNC_KNOWN_MASK: u32 = BSYNC_DRAW
    | BSYNC_INDEX_INPUT
    | BSYNC_VERTEX_SHADING
    | BSYNC_PIXEL_SHADING
    | BSYNC_DEPTH_STENCIL
    | BSYNC_RENDER_TARGET
    | BSYNC_COMPUTE_SHADING
    | BSYNC_COPY
    | BSYNC_RESOLVE
    | BSYNC_EXECUTE_INDIRECT
    | BSYNC_ALL_SHADING
    | BSYNC_NON_PIXEL_SHADING
    | BSYNC_CLEAR_UAV;

// ---- GDKX D3D12_BARRIER_ACCESS (`d3d12_xs.h:25729-25757`) ----

const BACCESS_VERTEX_BUFFER: u32 = 0x0000_0001;
const BACCESS_CONSTANT_BUFFER: u32 = 0x0000_0002;
const BACCESS_INDEX_BUFFER: u32 = 0x0000_0004;
const BACCESS_RENDER_TARGET: u32 = 0x0000_0008;
const BACCESS_UNORDERED_ACCESS: u32 = 0x0000_0010;
const BACCESS_DEPTH_STENCIL_WRITE: u32 = 0x0000_0020;
const BACCESS_DEPTH_STENCIL_READ: u32 = 0x0000_0040;
const BACCESS_SHADER_RESOURCE: u32 = 0x0000_0080;
const BACCESS_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const BACCESS_COPY_DEST: u32 = 0x0000_0400;
const BACCESS_COPY_SOURCE: u32 = 0x0000_0800;
const BACCESS_RESOLVE_DEST: u32 = 0x0000_1000;
const BACCESS_RESOLVE_SOURCE: u32 = 0x0000_2000;
const BACCESS_NO_ACCESS: u32 = 0x8000_0000;

const BACCESS_KNOWN_MASK: u32 = BACCESS_VERTEX_BUFFER
    | BACCESS_CONSTANT_BUFFER
    | BACCESS_INDEX_BUFFER
    | BACCESS_RENDER_TARGET
    | BACCESS_UNORDERED_ACCESS
    | BACCESS_DEPTH_STENCIL_WRITE
    | BACCESS_DEPTH_STENCIL_READ
    | BACCESS_SHADER_RESOURCE
    | BACCESS_INDIRECT_ARGUMENT
    | BACCESS_COPY_DEST
    | BACCESS_COPY_SOURCE
    | BACCESS_RESOLVE_DEST
    | BACCESS_RESOLVE_SOURCE;

// ---- GDKX D3D12XBOX_SYNC_FLAGS (`d3d12_xs.h:15402-15531`) ----

const XSYNC_ICACHE_MASK: u32 = 0x0000_0003; // INVALIDATE | RANGE | MARGIN
const XSYNC_GL1_RANGE_MASK: u32 = 0x0000_000C; // GL1_RANGE | GL1_MARGIN
const XSYNC_PFP_SYNC_ME: u32 = 0x0000_0040;
const XSYNC_KCACHE_INVALIDATE: u32 = 0x0000_0080;
const XSYNC_VCACHE_INVALIDATE: u32 = 0x0000_0100; // alias GL0_INVALIDATE
const XSYNC_GL1_INVALIDATE: u32 = 0x0000_0200;
const XSYNC_GL2_MASK: u32 = 0x0000_DC00; // UNSHARED | VOLATILE | RANGE | MARGIN | INVALIDATE | WRITEBACK
const XSYNC_COLOR_BLOCK_DATA_FLUSH: u32 = 0x0004_0000;
const XSYNC_CS_PARTIAL_FLUSH: u32 = 0x0010_0000;
const XSYNC_VS_PARTIAL_FLUSH: u32 = 0x0020_0000;
const XSYNC_PS_PARTIAL_FLUSH: u32 = 0x0040_0000;
const XSYNC_COLOR_BLOCK_INVALIDATE: u32 = 0x0200_0000;
const XSYNC_COLOR_BLOCK_META_FLUSH: u32 = 0x0800_0000;

const XSYNC_COLOR_FLUSH_MASK: u32 = XSYNC_COLOR_BLOCK_DATA_FLUSH | XSYNC_COLOR_BLOCK_META_FLUSH;
const XSYNC_PARTIAL_FLUSH_MASK: u32 =
    XSYNC_CS_PARTIAL_FLUSH | XSYNC_VS_PARTIAL_FLUSH | XSYNC_PS_PARTIAL_FLUSH;
const XSYNC_CACHE_MASK: u32 = XSYNC_ICACHE_MASK
    | XSYNC_GL1_RANGE_MASK
    | XSYNC_PFP_SYNC_ME
    | XSYNC_KCACHE_INVALIDATE
    | XSYNC_VCACHE_INVALIDATE
    | XSYNC_GL1_INVALIDATE
    | XSYNC_GL2_MASK;

/// Narrowable `D3D12XBOX_SYNC_FLAGS` bits. Everything else (`MCACHE_*`,
/// `SYNC_CPDMA`, `DEPTH_BLOCK_*`, `STREAMOUT_FLUSH`, `BASE_COHERENCY`,
/// `COLOR_BLOCK_COHERENCY`, `IDLE`, and undefined bits) stays [`SyncScope::FULL`].
const XSYNC_NARROWABLE_MASK: u32 =
    XSYNC_CACHE_MASK | XSYNC_COLOR_FLUSH_MASK | XSYNC_PARTIAL_FLUSH_MASK | XSYNC_COLOR_BLOCK_INVALIDATE;

// ---- GDKX D3D12XBOX_SYNC_CONTROL_FLAGS (`d3d12_xs.h:15535-15552`) ----

const XCTRL_TOP_SELECT_ENGINE_PFP: u32 = 0x8000_0000;
const XCTRL_GCR_SEQUENCE_FORWARD: u32 = 0x0001_0000;
const XCTRL_GCR_SEQUENCE_REVERSE: u32 = 0x0002_0000;
const XCTRL_NARROWABLE_MASK: u32 =
    XCTRL_TOP_SELECT_ENGINE_PFP | XCTRL_GCR_SEQUENCE_FORWARD | XCTRL_GCR_SEQUENCE_REVERSE;

// ---- C ABI structs for barrier parsing (`d3d12_xs.h:15628-15660, 25784-25826`) ----

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GlobalBarrier {
    pub(super) sync_before: u32,
    pub(super) sync_after: u32,
    pub(super) access_before: u32,
    pub(super) access_after: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct TextureBarrier {
    pub(super) sync_before: u32,
    pub(super) sync_after: u32,
    pub(super) access_before: u32,
    pub(super) access_after: u32,
    pub(super) layout_before: u32,
    pub(super) layout_after: u32,
    pub(super) resource: u64,
    pub(super) subresources: [u32; 6],
    pub(super) flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct BufferBarrier {
    pub(super) sync_before: u32,
    pub(super) sync_after: u32,
    pub(super) access_before: u32,
    pub(super) access_after: u32,
    pub(super) resource: u64,
    pub(super) offset: u64,
    pub(super) size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct BarrierGroup {
    pub(super) kind: u32,
    pub(super) count: u32,
    pub(super) ptr: *const u8,
}

/// Vulkan barrier scope carried from title barrier calls to command recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SyncScope {
    pub(crate) src_stage: S,
    pub(crate) src_access: A,
    pub(crate) dst_stage: S,
    pub(crate) dst_access: A,
    /// True when the barrier must drain/flush the whole GPU.
    pub(crate) full: bool,
    /// True when this scope came solely from `D3D12_RESOURCE_BARRIER_TYPE_UAV`
    /// barriers, allowing `core2` to keep `src_stage` on `COMPUTE_SHADER` when
    /// no graphics draw has run since the last full barrier in the segment.
    pub(crate) uav_only: bool,
    /// True when this scope came from a `SyncBottomOfPipeX` partial-flush
    /// packet, so an immediately following cache-only `SyncTopOfPipeX` pairs
    /// with its source stages rather than widening `src_stage`.
    pub(crate) bop_partial: bool,
    /// True when this scope came from a cache-only `SyncTopOfPipeX` /
    /// `SyncBottomOfPipeX` packet (no partial-flush or CB-flush flags).
    pub(crate) top_cache_only: bool,
    /// True when every barrier folded into this scope is a pure D3D12
    /// read-to-read transition (neither before nor after is a write state).
    /// With all Vulkan images permanently in `GENERAL`, these are no-ops.
    pub(crate) read_only_transition: bool,
}

impl SyncScope {
    pub(crate) const FULL: Self = Self {
        src_stage: S::ALL_COMMANDS,
        src_access: A::MEMORY_WRITE,
        dst_stage: S::ALL_COMMANDS,
        dst_access: MEMORY_RW,
        full: true,
        uav_only: false,
        bop_partial: false,
        top_cache_only: false,
        read_only_transition: false,
    };

    /// Pure read-to-read transition with no layout change and no RAW/WAR/WAW hazard.
    pub(crate) fn is_read_only_transition(self) -> bool {
        !self.full && self.read_only_transition
    }

    /// Build a Vulkan `MemoryBarrier2` for this scope.
    pub(crate) fn to_vk_barrier(self) -> vk::MemoryBarrier2<'static> {
        if self.full {
            vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_WRITE)
                .dst_stage_mask(S::ALL_COMMANDS)
                .dst_access_mask(MEMORY_RW)
        } else {
            vk::MemoryBarrier2::default()
                .src_stage_mask(self.src_stage)
                .src_access_mask(self.src_access)
                .dst_stage_mask(self.dst_stage)
                .dst_access_mask(self.dst_access)
        }
    }

    /// Fold a subsequent barrier onto `self` (union of scopes).
    ///
    /// When `self` is a `SyncBottomOfPipeX` partial-flush and `next` is an
    /// immediately following cache-only `SyncTopOfPipeX`, `next` supplies the
    /// consumer cache/PFP destination scopes while keeping `self`'s producer
    /// stages intact.
    pub(crate) fn fold_next(self, next: Self) -> Self {
        if self.full || next.full {
            return Self::FULL;
        }
        if self.bop_partial && next.top_cache_only {
            return Self {
                src_stage: self.src_stage,
                src_access: self.src_access,
                dst_stage: self.dst_stage | next.dst_stage,
                dst_access: self.dst_access | next.dst_access,
                full: false,
                uav_only: false,
                bop_partial: true,
                top_cache_only: false,
                read_only_transition: false,
            };
        }
        Self {
            src_stage: self.src_stage | next.src_stage,
            src_access: self.src_access | next.src_access,
            dst_stage: self.dst_stage | next.dst_stage,
            dst_access: self.dst_access | next.dst_access,
            full: false,
            uav_only: self.uav_only && next.uav_only,
            bop_partial: self.bop_partial && next.bop_partial,
            top_cache_only: self.top_cache_only && next.top_cache_only,
            read_only_transition: self.read_only_transition && next.read_only_transition,
        }
    }

    /// Narrow a pure UAV barrier's source stages inside a `core2` segment when
    /// no graphics draw has executed since the segment's opening `full_barrier`
    /// or last full barrier.
    pub(crate) fn narrow_for_segment(self, graphics_active: bool) -> Self {
        if !self.full && self.uav_only && !graphics_active {
            Self {
                src_stage: S::COMPUTE_SHADER,
                ..self
            }
        } else {
            self
        }
    }

    /// True only when this barrier guarantees that any prior runtime transfer
    /// (`TextureTransfer`, `ImageCopy`, `ClearDepth`, `initialize_zero`) is
    /// visible to both color and depth rendering attachments, so `waits::settled()`
    /// may clear `UNSETTLED`.
    pub(crate) fn settles_transfers(self) -> bool {
        if self.full {
            return true;
        }
        let src_ok = (self.src_stage.contains(S::ALL_COMMANDS)
            || self.src_stage.contains(S::ALL_TRANSFER))
            && (self.src_access.contains(A::MEMORY_WRITE)
                || self.src_access.contains(A::TRANSFER_WRITE));
        let dst_all = self.dst_stage.contains(S::ALL_COMMANDS);
        let dst_color = (dst_all || self.dst_stage.contains(S::COLOR_ATTACHMENT_OUTPUT))
            && (self.dst_access.contains(MEMORY_RW) || self.dst_access.contains(COLOR_RW));
        let dst_depth = (dst_all || self.dst_stage.contains(DEPTH_STAGES))
            && (self.dst_access.contains(MEMORY_RW) || self.dst_access.contains(DEPTH_RW));
        src_ok && dst_color && dst_depth
    }

    /// True when this barrier covers everything `shader_writes(compute, graphics, strict)`
    /// would emit, so `next_gpu_command_is_pipeline_sync` may safely elide it.
    pub(crate) fn covers_shader_writes(self, compute: bool, graphics: bool, strict: bool) -> bool {
        if self.full {
            return true;
        }
        if strict {
            return false;
        }
        let src_all = self.src_stage.contains(S::ALL_COMMANDS);
        let src_compute = !compute || src_all || self.src_stage.contains(S::COMPUTE_SHADER);
        let src_gfx = !graphics
            || src_all
            || self.src_stage.contains(S::ALL_GRAPHICS)
            || self.src_stage.contains(
                S::VERTEX_SHADER | S::GEOMETRY_SHADER | S::FRAGMENT_SHADER,
            );
        let src_acc =
            self.src_access.contains(A::MEMORY_WRITE) || self.src_access.contains(SHADER_WRITES);
        let dst_all = self.dst_stage.contains(S::ALL_COMMANDS);
        let dst_stage = dst_all
            || (self.dst_stage.contains(ALL_SHADERS | S::DRAW_INDIRECT)
                && (self.dst_stage.contains(S::ALL_GRAPHICS)
                    || self.dst_stage.contains(S::VERTEX_INPUT))
                && (self.dst_stage.contains(S::ALL_TRANSFER)
                    || self.dst_stage.contains(S::COPY)));
        let dst_acc = self.dst_access.contains(MEMORY_RW)
            || self.dst_access.contains(
                A::SHADER_READ
                    | A::SHADER_STORAGE_WRITE
                    | A::INDIRECT_COMMAND_READ
                    | A::VERTEX_ATTRIBUTE_READ
                    | A::INDEX_READ
                    | A::UNIFORM_READ
                    | A::TRANSFER_READ
                    | A::TRANSFER_WRITE,
            );
        src_compute && src_gfx && src_acc && dst_stage && dst_acc
    }

    /// `D3D12_RESOURCE_BARRIER_TYPE_UAV` (`d3d12_xs.h:15632`).
    ///
    /// Keeps `DRAW_INDIRECT` + `INDIRECT_COMMAND_READ` in `dst` so a descriptor-table
    /// UAV write followed by a UAV barrier and an indirect draw/dispatch (or
    /// `indirect_guard` compute read) stays ordered.
    pub(crate) const fn from_uav() -> Self {
        Self {
            src_stage: ALL_SHADERS,
            src_access: SHADER_WRITES,
            dst_stage: S::from_raw(ALL_SHADERS.as_raw() | S::DRAW_INDIRECT.as_raw()),
            dst_access: UAV_DST_ACCESS,
            full: false,
            uav_only: true,
            bop_partial: false,
            top_cache_only: false,
            read_only_transition: false,
        }
    }

    /// `D3D12_RESOURCE_BARRIER_TYPE_ALIASING` (`d3d12_xs.h:15631`).
    /// Always full: aliased memory may change backing format, layout, or role.
    pub(crate) const fn from_aliasing() -> Self {
        Self::FULL
    }

    /// `D3D12_RESOURCE_BARRIER_TYPE_TRANSITION` (`d3d12_xs.h:15570-15625`).
    pub(crate) fn from_transition(before: u32, after: u32) -> Self {
        let before_base = before & !STATE_XBOX_PRESERVE_MASK;
        let after_base = after & !STATE_XBOX_PRESERVE_MASK;
        // COMMON (0), STREAM_OUT, PRESENT, RAYTRACING_*, SHADING_RATE_SOURCE,
        // VIDEO_*, or any unknown state bit stays FULL.
        if before_base == 0
            || after_base == 0
            || (before_base & !STATE_KNOWN_MASK) != 0
            || (after_base & !STATE_KNOWN_MASK) != 0
        {
            return Self::FULL;
        }
        // RX 580 `OLDWOLF_DEPTH_HIZ=1` invariant (`depth_write.rs:76`, `bindless.rs:7989`):
        // barriers leaving DEPTH_WRITE stay full.
        if (before_base & STATE_DEPTH_WRITE) != 0 {
            return Self::FULL;
        }
        let (src_stage, src_access) = map_legacy_state(before_base, true);
        let (dst_stage, dst_access) = map_legacy_state(after_base, false);
        let read_only_transition =
            (before_base & STATE_WRITE_MASK) == 0 && (after_base & STATE_WRITE_MASK) == 0;
        Self {
            src_stage,
            src_access,
            dst_stage,
            dst_access,
            full: false,
            uav_only: false,
            bop_partial: false,
            top_cache_only: false,
            read_only_transition,
        }
    }

    /// Enhanced barrier (`D3D12_BARRIER_GROUP`, `d3d12_xs.h:25700-25757`).
    pub(crate) fn from_enhanced(
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
    ) -> Self {
        // SYNC_NONE (0), SYNC_ALL (0x1), SPLIT, RAYTRACING, VIDEO, or unknown -> FULL.
        if sync_before == 0
            || sync_after == 0
            || (sync_before & BSYNC_ALL) != 0
            || (sync_after & BSYNC_ALL) != 0
            || (sync_before & !BSYNC_KNOWN_MASK) != 0
            || (sync_after & !BSYNC_KNOWN_MASK) != 0
        {
            return Self::FULL;
        }
        // RX 580 Hi-Z invariant: leaving depth-stencil sync or write stays FULL.
        if (sync_before & (BSYNC_DEPTH_STENCIL | BSYNC_DRAW)) != 0
            || (access_before & BACCESS_DEPTH_STENCIL_WRITE) != 0
        {
            return Self::FULL;
        }
        // ACCESS_COMMON (0), STREAM_OUTPUT, RT_AS, SHADING_RATE, VIDEO, unknown,
        // or NO_ACCESS mixed with other bits -> FULL.
        let valid_access = |acc: u32| {
            acc == BACCESS_NO_ACCESS || (acc != 0 && (acc & !BACCESS_KNOWN_MASK) == 0)
        };
        if !valid_access(access_before) || !valid_access(access_after) {
            return Self::FULL;
        }

        let mut src_stage = map_barrier_sync(sync_before);
        let mut dst_stage = map_barrier_sync(sync_after);
        let (src_extra_stage, src_access) = map_barrier_access(access_before, true);
        let (dst_extra_stage, dst_access) = map_barrier_access(access_after, false);
        src_stage |= src_extra_stage;
        dst_stage |= dst_extra_stage;
        if !(src_access & SHADER_WRITES).is_empty() && (src_stage & ALL_SHADERS).is_empty() {
            src_stage |= ALL_SHADERS;
        }
        if !(dst_access & (SHADER_READS | SHADER_WRITES)).is_empty()
            && (dst_stage & ALL_SHADERS).is_empty()
        {
            dst_stage |= ALL_SHADERS;
        }

        Self {
            src_stage,
            src_access,
            dst_stage,
            dst_access,
            full: false,
            uav_only: false,
            bop_partial: false,
            top_cache_only: false,
            read_only_transition: false,
        }
    }

    /// `SyncTopOfPipeX` (`is_bop = false`) / `SyncBottomOfPipeX` (`is_bop = true`)
    /// (`d3d12_xs.h:15402-15552, 27666-27678`).
    pub(crate) fn from_xbox_sync(sync_flags: u32, control_flags: u32, is_bop: bool) -> Self {
        if sync_flags == 0
            || (sync_flags & !XSYNC_NARROWABLE_MASK) != 0
            || (control_flags & !XCTRL_NARROWABLE_MASK) != 0
        {
            return Self::FULL;
        }

        let has_flush = (sync_flags & (XSYNC_PARTIAL_FLUSH_MASK | XSYNC_COLOR_FLUSH_MASK)) != 0;
        let has_pfp = (sync_flags & XSYNC_PFP_SYNC_ME) != 0
            || (control_flags & XCTRL_TOP_SELECT_ENGINE_PFP) != 0;
        let has_gl2 = (sync_flags & XSYNC_GL2_MASK) != 0;
        let has_cb_inv = (sync_flags & XSYNC_COLOR_BLOCK_INVALIDATE) != 0;

        let mut dst_stage = ALL_SHADERS | S::DRAW_INDIRECT;
        let mut dst_access = UAV_DST_ACCESS;
        if has_pfp {
            dst_stage |= S::VERTEX_INPUT;
            dst_access |= A::VERTEX_ATTRIBUTE_READ | A::INDEX_READ;
        }
        if has_gl2 {
            dst_stage |= S::ALL_TRANSFER;
            dst_access |= TRANSFER_RW;
        }
        if has_cb_inv {
            dst_stage |= S::COLOR_ATTACHMENT_OUTPUT;
            dst_access |= COLOR_RW;
        }

        if has_flush {
            let mut src_stage = S::empty();
            let mut src_access = A::empty();
            if (sync_flags & XSYNC_CS_PARTIAL_FLUSH) != 0 {
                src_stage |= S::COMPUTE_SHADER;
                src_access |= SHADER_WRITES;
            }
            if (sync_flags & XSYNC_VS_PARTIAL_FLUSH) != 0 {
                src_stage |= S::VERTEX_SHADER | S::GEOMETRY_SHADER;
                src_access |= SHADER_WRITES;
            }
            if (sync_flags & XSYNC_PS_PARTIAL_FLUSH) != 0 {
                src_stage |= S::FRAGMENT_SHADER;
                src_access |= SHADER_WRITES;
            }
            if (sync_flags & XSYNC_COLOR_FLUSH_MASK) != 0 {
                src_stage |= S::COLOR_ATTACHMENT_OUTPUT;
                src_access |= A::COLOR_ATTACHMENT_WRITE;
            }
            Self {
                src_stage,
                src_access,
                dst_stage,
                dst_access,
                full: false,
                uav_only: false,
                bop_partial: is_bop,
                top_cache_only: false,
                read_only_transition: false,
            }
        } else {
            // Cache/PFP-only SyncTopOfPipeX (or BOP cache op without partial flush).
            // Safe standalone (covers shaders + transfers, no CB/DB flush) and
            // preserves a preceding BOP partial-flush's narrower `src` when folded.
            Self {
                src_stage: ALL_SHADERS | S::ALL_TRANSFER,
                src_access: SHADER_WRITES | A::TRANSFER_WRITE,
                dst_stage,
                dst_access,
                full: false,
                uav_only: false,
                bop_partial: false,
                top_cache_only: true,
                read_only_transition: false,
            }
        }
    }
}

fn map_legacy_state(state: u32, is_src: bool) -> (S, A) {
    let mut stage = S::empty();
    let mut access = A::empty();

    if (state & STATE_VERTEX_AND_CONSTANT_BUFFER) != 0 {
        stage |= S::VERTEX_ATTRIBUTE_INPUT | ALL_SHADERS;
        if !is_src {
            access |= A::VERTEX_ATTRIBUTE_READ | SHADER_READS;
        }
    }
    if (state & STATE_INDEX_BUFFER) != 0 {
        // Mesh shaders read index buffers from COMPUTE_SHADER.
        stage |= S::INDEX_INPUT | S::COMPUTE_SHADER;
        if !is_src {
            access |= A::INDEX_READ | SHADER_READS;
        }
    }
    if (state & STATE_RENDER_TARGET) != 0 {
        stage |= S::COLOR_ATTACHMENT_OUTPUT;
        access |= if is_src { A::COLOR_ATTACHMENT_WRITE } else { COLOR_RW };
    }
    if (state & STATE_UNORDERED_ACCESS) != 0 {
        if is_src {
            stage |= ALL_SHADERS;
            access |= SHADER_WRITES;
        } else {
            stage |= ALL_SHADERS | S::DRAW_INDIRECT;
            access |= UAV_DST_ACCESS;
        }
    }
    if (state & STATE_DEPTH_WRITE) != 0 {
        // Only reached for `is_src == false` (leaving DEPTH_WRITE returns FULL above).
        stage |= DEPTH_STAGES;
        access |= DEPTH_RW;
    }
    if (state & STATE_DEPTH_READ) != 0 {
        stage |= DEPTH_STAGES;
        if !is_src {
            access |= A::DEPTH_STENCIL_ATTACHMENT_READ;
        }
    }
    if (state & STATE_NON_PIXEL_SHADER_RESOURCE) != 0 {
        stage |= NON_PIXEL_SHADERS;
        if !is_src {
            access |= SHADER_READS;
        }
    }
    if (state & STATE_PIXEL_SHADER_RESOURCE) != 0 {
        stage |= S::FRAGMENT_SHADER;
        if !is_src {
            access |= SHADER_READS;
        }
    }
    if (state & STATE_INDIRECT_ARGUMENT) != 0 {
        // `indirect_guard` reads indirect arguments in COMPUTE_SHADER before
        // DRAW_INDIRECT consumes the guarded staging buffer.
        stage |= S::DRAW_INDIRECT | S::COMPUTE_SHADER;
        if !is_src {
            access |= A::INDIRECT_COMMAND_READ | SHADER_READS;
        }
    }
    if (state & (STATE_COPY_DEST | STATE_RESOLVE_DEST)) != 0 {
        stage |= S::ALL_TRANSFER;
        access |= A::TRANSFER_WRITE;
    }
    if (state & (STATE_COPY_SOURCE | STATE_RESOLVE_SOURCE)) != 0 {
        stage |= S::ALL_TRANSFER;
        if !is_src {
            access |= A::TRANSFER_READ;
        }
    }
    (stage, access)
}

fn map_barrier_sync(sync: u32) -> S {
    let mut stage = S::empty();
    if (sync & BSYNC_DRAW) != 0 {
        stage |= S::DRAW_INDIRECT
            | S::VERTEX_INPUT
            | ALL_SHADERS
            | DEPTH_STAGES
            | S::COLOR_ATTACHMENT_OUTPUT;
    }
    if (sync & BSYNC_INDEX_INPUT) != 0 {
        stage |= S::INDEX_INPUT | S::COMPUTE_SHADER;
    }
    if (sync & BSYNC_VERTEX_SHADING) != 0 {
        stage |= S::VERTEX_ATTRIBUTE_INPUT | NON_PIXEL_SHADERS;
    }
    if (sync & BSYNC_PIXEL_SHADING) != 0 {
        stage |= S::FRAGMENT_SHADER;
    }
    if (sync & BSYNC_DEPTH_STENCIL) != 0 {
        stage |= DEPTH_STAGES;
    }
    if (sync & BSYNC_RENDER_TARGET) != 0 {
        stage |= S::COLOR_ATTACHMENT_OUTPUT;
    }
    if (sync & BSYNC_COMPUTE_SHADING) != 0 {
        stage |= S::COMPUTE_SHADER;
    }
    if (sync & (BSYNC_COPY | BSYNC_RESOLVE)) != 0 {
        stage |= S::ALL_TRANSFER;
    }
    if (sync & BSYNC_EXECUTE_INDIRECT) != 0 {
        stage |= S::DRAW_INDIRECT | S::COMPUTE_SHADER;
    }
    if (sync & BSYNC_ALL_SHADING) != 0 {
        stage |= ALL_SHADERS;
    }
    if (sync & BSYNC_NON_PIXEL_SHADING) != 0 {
        stage |= NON_PIXEL_SHADERS;
    }
    if (sync & BSYNC_CLEAR_UAV) != 0 {
        stage |= S::COMPUTE_SHADER | S::ALL_TRANSFER;
    }
    stage
}

fn map_barrier_access(access: u32, is_src: bool) -> (S, A) {
    if access == BACCESS_NO_ACCESS {
        return (S::empty(), A::empty());
    }
    let mut stage = S::empty();
    let mut flags = A::empty();

    if (access & BACCESS_VERTEX_BUFFER) != 0 && !is_src {
        stage |= S::VERTEX_ATTRIBUTE_INPUT | NON_PIXEL_SHADERS;
        flags |= A::VERTEX_ATTRIBUTE_READ | SHADER_READS;
    }
    if (access & BACCESS_CONSTANT_BUFFER) != 0 && !is_src {
        stage |= ALL_SHADERS;
        flags |= SHADER_READS;
    }
    if (access & BACCESS_INDEX_BUFFER) != 0 && !is_src {
        stage |= S::INDEX_INPUT | S::COMPUTE_SHADER;
        flags |= A::INDEX_READ | SHADER_READS;
    }
    if (access & BACCESS_RENDER_TARGET) != 0 {
        stage |= S::COLOR_ATTACHMENT_OUTPUT;
        flags |= if is_src { A::COLOR_ATTACHMENT_WRITE } else { COLOR_RW };
    }
    if (access & BACCESS_UNORDERED_ACCESS) != 0 {
        if is_src {
            flags |= SHADER_WRITES;
        } else {
            stage |= S::DRAW_INDIRECT;
            flags |= UAV_DST_ACCESS;
        }
    }
    if (access & BACCESS_DEPTH_STENCIL_WRITE) != 0 && !is_src {
        stage |= DEPTH_STAGES;
        flags |= DEPTH_RW;
    }
    if (access & BACCESS_DEPTH_STENCIL_READ) != 0 && !is_src {
        stage |= DEPTH_STAGES;
        flags |= A::DEPTH_STENCIL_ATTACHMENT_READ;
    }
    if (access & BACCESS_SHADER_RESOURCE) != 0 && !is_src {
        flags |= SHADER_READS;
    }
    if (access & BACCESS_INDIRECT_ARGUMENT) != 0 && !is_src {
        stage |= S::DRAW_INDIRECT | S::COMPUTE_SHADER;
        flags |= A::INDIRECT_COMMAND_READ | SHADER_READS;
    }
    if (access & (BACCESS_COPY_DEST | BACCESS_RESOLVE_DEST)) != 0 {
        stage |= S::ALL_TRANSFER;
        flags |= A::TRANSFER_WRITE;
    }
    if (access & (BACCESS_COPY_SOURCE | BACCESS_RESOLVE_SOURCE)) != 0 && !is_src {
        stage |= S::ALL_TRANSFER;
        flags |= A::TRANSFER_READ;
    }
    (stage, flags)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    fn assert_full(scope: SyncScope, label: &str) {
        assert!(scope.full, "{label}: expected FULL, got {scope:?}");
        let b = scope.to_vk_barrier();
        assert_eq!(b.src_stage_mask, S::ALL_COMMANDS, "{label}");
        assert_eq!(b.src_access_mask, A::MEMORY_WRITE, "{label}");
        assert_eq!(b.dst_stage_mask, S::ALL_COMMANDS, "{label}");
        assert_eq!(b.dst_access_mask, MEMORY_RW, "{label}");
    }

    fn assert_narrow(scope: SyncScope, src_s: S, src_a: A, dst_s: S, dst_a: A, label: &str) {
        assert!(!scope.full, "{label}: expected narrow, got FULL");
        let b = scope.to_vk_barrier();
        assert_eq!(b.src_stage_mask, src_s, "{label}: src_stage");
        assert_eq!(b.src_access_mask, src_a, "{label}: src_access");
        assert_eq!(b.dst_stage_mask, dst_s, "{label}: dst_stage");
        assert_eq!(b.dst_access_mask, dst_a, "{label}: dst_access");
    }

    #[test]
    fn abi_struct_layouts_match_gdkx() {
        assert_eq!(size_of::<GlobalBarrier>(), 16);
        assert_eq!(size_of::<TextureBarrier>(), 64);
        assert_eq!(offset_of!(TextureBarrier, resource), 24);
        assert_eq!(offset_of!(TextureBarrier, subresources), 32);
        assert_eq!(offset_of!(TextureBarrier, flags), 56);
        assert_eq!(size_of::<BufferBarrier>(), 40);
        assert_eq!(offset_of!(BufferBarrier, resource), 16);
        assert_eq!(offset_of!(BufferBarrier, offset), 24);
        assert_eq!(offset_of!(BufferBarrier, size), 32);
        assert_eq!(size_of::<BarrierGroup>(), 16);
        assert_eq!(offset_of!(BarrierGroup, ptr), 8);

        // Verify D3D12_RESOURCE_TRANSITION_BARRIER field unpacking from `operands: [u64; 3]`.
        #[repr(C)]
        struct RawTransition {
            kind: u32,
            flags: u32,
            resource: u64,
            subresource: u32,
            before: u32,
            after: u32,
            pad: u32,
        }
        assert_eq!(size_of::<RawTransition>(), 32);
        let raw = RawTransition {
            kind: 0,
            flags: 0,
            resource: 0x1234_5678,
            subresource: 0xFFFF_FFFF,
            before: STATE_UNORDERED_ACCESS,
            after: STATE_INDIRECT_ARGUMENT,
            pad: 0,
        };
        let operands: [u64; 3] = unsafe {
            (&raw as *const RawTransition)
                .cast::<u8>()
                .add(8)
                .cast::<[u64; 3]>()
                .read_unaligned()
        };
        assert_eq!((operands[1] >> 32) as u32, STATE_UNORDERED_ACCESS);
        assert_eq!(operands[2] as u32, STATE_INDIRECT_ARGUMENT);
    }

    #[test]
    fn transition_mapped_state_pairs() {
        // UAV -> PIXEL_SHADER_RESOURCE
        assert_narrow(
            SyncScope::from_transition(STATE_UNORDERED_ACCESS, STATE_PIXEL_SHADER_RESOURCE),
            ALL_SHADERS,
            SHADER_WRITES,
            S::FRAGMENT_SHADER,
            SHADER_READS,
            "UAV -> PS_SRV",
        );

        // UAV -> NON_PIXEL_SHADER_RESOURCE
        assert_narrow(
            SyncScope::from_transition(STATE_UNORDERED_ACCESS, STATE_NON_PIXEL_SHADER_RESOURCE),
            ALL_SHADERS,
            SHADER_WRITES,
            NON_PIXEL_SHADERS,
            SHADER_READS,
            "UAV -> NON_PS_SRV",
        );

        // UAV -> INDIRECT_ARGUMENT (covers both DRAW_INDIRECT and indirect_guard's COMPUTE_SHADER)
        assert_narrow(
            SyncScope::from_transition(STATE_UNORDERED_ACCESS, STATE_INDIRECT_ARGUMENT),
            ALL_SHADERS,
            SHADER_WRITES,
            S::DRAW_INDIRECT | S::COMPUTE_SHADER,
            A::INDIRECT_COMMAND_READ | SHADER_READS,
            "UAV -> INDIRECT_ARGUMENT",
        );

        // UAV -> VERTEX_AND_CONSTANT_BUFFER
        assert_narrow(
            SyncScope::from_transition(STATE_UNORDERED_ACCESS, STATE_VERTEX_AND_CONSTANT_BUFFER),
            ALL_SHADERS,
            SHADER_WRITES,
            S::VERTEX_ATTRIBUTE_INPUT | ALL_SHADERS,
            A::VERTEX_ATTRIBUTE_READ | SHADER_READS,
            "UAV -> VB_CB",
        );

        // UAV -> INDEX_BUFFER (includes COMPUTE_SHADER for mesh shaders)
        assert_narrow(
            SyncScope::from_transition(STATE_UNORDERED_ACCESS, STATE_INDEX_BUFFER),
            ALL_SHADERS,
            SHADER_WRITES,
            S::INDEX_INPUT | S::COMPUTE_SHADER,
            A::INDEX_READ | SHADER_READS,
            "UAV -> INDEX_BUFFER",
        );

        // UAV -> COPY_SOURCE
        assert_narrow(
            SyncScope::from_transition(STATE_UNORDERED_ACCESS, STATE_COPY_SOURCE),
            ALL_SHADERS,
            SHADER_WRITES,
            S::ALL_TRANSFER,
            A::TRANSFER_READ,
            "UAV -> COPY_SOURCE",
        );

        // RENDER_TARGET -> PIXEL_SHADER_RESOURCE
        assert_narrow(
            SyncScope::from_transition(STATE_RENDER_TARGET, STATE_PIXEL_SHADER_RESOURCE),
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_WRITE,
            S::FRAGMENT_SHADER,
            SHADER_READS,
            "RTV -> PS_SRV",
        );

        // RENDER_TARGET -> NON_PIXEL_SHADER_RESOURCE
        assert_narrow(
            SyncScope::from_transition(STATE_RENDER_TARGET, STATE_NON_PIXEL_SHADER_RESOURCE),
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_WRITE,
            NON_PIXEL_SHADERS,
            SHADER_READS,
            "RTV -> NON_PS_SRV",
        );

        // RENDER_TARGET -> RESOLVE_SOURCE
        assert_narrow(
            SyncScope::from_transition(STATE_RENDER_TARGET, STATE_RESOLVE_SOURCE),
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_WRITE,
            S::ALL_TRANSFER,
            A::TRANSFER_READ,
            "RTV -> RESOLVE_SOURCE",
        );

        // COPY_DEST -> PIXEL_SHADER_RESOURCE
        assert_narrow(
            SyncScope::from_transition(STATE_COPY_DEST, STATE_PIXEL_SHADER_RESOURCE),
            S::ALL_TRANSFER,
            A::TRANSFER_WRITE,
            S::FRAGMENT_SHADER,
            SHADER_READS,
            "COPY_DEST -> PS_SRV",
        );

        // COPY_DEST -> INDIRECT_ARGUMENT
        assert_narrow(
            SyncScope::from_transition(STATE_COPY_DEST, STATE_INDIRECT_ARGUMENT),
            S::ALL_TRANSFER,
            A::TRANSFER_WRITE,
            S::DRAW_INDIRECT | S::COMPUTE_SHADER,
            A::INDIRECT_COMMAND_READ | SHADER_READS,
            "COPY_DEST -> INDIRECT_ARGUMENT",
        );

        // COPY_DEST -> RENDER_TARGET
        assert_narrow(
            SyncScope::from_transition(STATE_COPY_DEST, STATE_RENDER_TARGET),
            S::ALL_TRANSFER,
            A::TRANSFER_WRITE,
            S::COLOR_ATTACHMENT_OUTPUT,
            COLOR_RW,
            "COPY_DEST -> RTV",
        );

        // COPY_DEST -> DEPTH_WRITE (entering depth write is narrow; leaving is FULL)
        assert_narrow(
            SyncScope::from_transition(STATE_COPY_DEST, STATE_DEPTH_WRITE),
            S::ALL_TRANSFER,
            A::TRANSFER_WRITE,
            DEPTH_STAGES,
            DEPTH_RW,
            "COPY_DEST -> DEPTH_WRITE",
        );

        // RESOLVE_DEST -> PIXEL_SHADER_RESOURCE
        assert_narrow(
            SyncScope::from_transition(STATE_RESOLVE_DEST, STATE_PIXEL_SHADER_RESOURCE),
            S::ALL_TRANSFER,
            A::TRANSFER_WRITE,
            S::FRAGMENT_SHADER,
            SHADER_READS,
            "RESOLVE_DEST -> PS_SRV",
        );

        // WAR: PIXEL_SHADER_RESOURCE -> RENDER_TARGET (read-only source -> empty src_access)
        assert_narrow(
            SyncScope::from_transition(STATE_PIXEL_SHADER_RESOURCE, STATE_RENDER_TARGET),
            S::FRAGMENT_SHADER,
            A::empty(),
            S::COLOR_ATTACHMENT_OUTPUT,
            COLOR_RW,
            "PS_SRV -> RTV (WAR)",
        );

        // WAR: DEPTH_READ -> DEPTH_WRITE (leaving DEPTH_READ is read-only)
        assert_narrow(
            SyncScope::from_transition(STATE_DEPTH_READ, STATE_DEPTH_WRITE),
            DEPTH_STAGES,
            A::empty(),
            DEPTH_STAGES,
            DEPTH_RW,
            "DEPTH_READ -> DEPTH_WRITE (WAR)",
        );

        // Combined GENERIC_READ -> UNORDERED_ACCESS
        let generic_read = STATE_VERTEX_AND_CONSTANT_BUFFER
            | STATE_INDEX_BUFFER
            | STATE_COPY_SOURCE
            | STATE_NON_PIXEL_SHADER_RESOURCE
            | STATE_PIXEL_SHADER_RESOURCE;
        assert_narrow(
            SyncScope::from_transition(generic_read, STATE_UNORDERED_ACCESS),
            S::VERTEX_ATTRIBUTE_INPUT | S::INDEX_INPUT | ALL_SHADERS | S::ALL_TRANSFER,
            A::empty(),
            ALL_SHADERS | S::DRAW_INDIRECT,
            UAV_DST_ACCESS,
            "GENERIC_READ -> UAV",
        );

        // Xbox preserve modifier bits stripped when valid base state remains
        assert_narrow(
            SyncScope::from_transition(
                STATE_RENDER_TARGET | 0x2000_0000, // PRESERVE_DCC
                STATE_PIXEL_SHADER_RESOURCE | 0x1000_0000, // PRESERVE_COMPRESSED_COLOR
            ),
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_WRITE,
            S::FRAGMENT_SHADER,
            SHADER_READS,
            "RTV|PRESERVE_DCC -> PS_SRV|PRESERVE_COMPRESSED_COLOR",
        );
    }

    #[test]
    fn depth_write_exit_and_unknown_states_stay_full() {
        // RX 580 OLDWOLF_DEPTH_HIZ=1 invariant: every barrier leaving DEPTH_WRITE stays FULL.
        for after in [
            STATE_PIXEL_SHADER_RESOURCE,
            STATE_NON_PIXEL_SHADER_RESOURCE,
            STATE_DEPTH_READ,
            STATE_COPY_SOURCE,
            STATE_DEPTH_WRITE,
        ] {
            assert_full(
                SyncScope::from_transition(STATE_DEPTH_WRITE, after),
                "leaving DEPTH_WRITE",
            );
        }

        // COMMON, ALIASING, STREAM_OUT, PRESENT, RT_AS, SHADING_RATE, VIDEO, unknown, preserve-only -> FULL.
        assert_full(SyncScope::from_aliasing(), "ALIASING");
        assert_full(SyncScope::from_transition(0, STATE_PIXEL_SHADER_RESOURCE), "COMMON -> SRV");
        assert_full(SyncScope::from_transition(STATE_RENDER_TARGET, 0), "RTV -> COMMON");
        assert_full(SyncScope::from_transition(0x1000_0000, STATE_PIXEL_SHADER_RESOURCE), "PRESERVE-only before");
        assert_full(SyncScope::from_transition(STATE_UNORDERED_ACCESS, 0x0100), "STREAM_OUT");
        assert_full(SyncScope::from_transition(STATE_RENDER_TARGET, 0x0010_0000), "PRESENT");
        assert_full(SyncScope::from_transition(STATE_UNORDERED_ACCESS, 0x0040_0000), "RT_AS");
        assert_full(SyncScope::from_transition(STATE_UNORDERED_ACCESS, 0x0100_0000), "SHADING_RATE_SOURCE");
        assert_full(SyncScope::from_transition(0x0001_0000, STATE_PIXEL_SHADER_RESOURCE), "VIDEO_DECODE_READ");
        assert_full(SyncScope::from_transition(0x0000_4000, STATE_PIXEL_SHADER_RESOURCE), "unknown bit before");
        assert_full(SyncScope::from_transition(STATE_UNORDERED_ACCESS, 0x8000_0000), "unknown bit after");
    }

    #[test]
    fn enhanced_barrier_mapped_and_full_cases() {
        assert_narrow(
            SyncScope::from_enhanced(
                BSYNC_COMPUTE_SHADING,
                BSYNC_PIXEL_SHADING,
                BACCESS_UNORDERED_ACCESS,
                BACCESS_SHADER_RESOURCE,
            ),
            S::COMPUTE_SHADER,
            SHADER_WRITES,
            S::FRAGMENT_SHADER,
            SHADER_READS,
            "enhanced CS UAV -> PS SRV",
        );

        assert_narrow(
            SyncScope::from_enhanced(
                BSYNC_COMPUTE_SHADING,
                BSYNC_EXECUTE_INDIRECT,
                BACCESS_UNORDERED_ACCESS,
                BACCESS_INDIRECT_ARGUMENT,
            ),
            S::COMPUTE_SHADER,
            SHADER_WRITES,
            S::DRAW_INDIRECT | S::COMPUTE_SHADER,
            A::INDIRECT_COMMAND_READ | SHADER_READS,
            "enhanced CS UAV -> EXECUTE_INDIRECT",
        );

        assert_narrow(
            SyncScope::from_enhanced(
                BSYNC_RENDER_TARGET,
                BSYNC_ALL_SHADING,
                BACCESS_RENDER_TARGET,
                BACCESS_SHADER_RESOURCE,
            ),
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_WRITE,
            ALL_SHADERS,
            SHADER_READS,
            "enhanced RTV -> ALL_SHADING SRV",
        );

        assert_narrow(
            SyncScope::from_enhanced(
                BSYNC_COPY,
                BSYNC_COMPUTE_SHADING,
                BACCESS_COPY_DEST,
                BACCESS_SHADER_RESOURCE,
            ),
            S::ALL_TRANSFER,
            A::TRANSFER_WRITE,
            S::COMPUTE_SHADER,
            SHADER_READS,
            "enhanced COPY -> CS SRV",
        );

        assert_narrow(
            SyncScope::from_enhanced(
                BSYNC_COMPUTE_SHADING,
                BSYNC_COMPUTE_SHADING,
                BACCESS_NO_ACCESS,
                BACCESS_NO_ACCESS,
            ),
            S::COMPUTE_SHADER,
            A::empty(),
            S::COMPUTE_SHADER,
            A::empty(),
            "enhanced NO_ACCESS execution barrier",
        );

        // Full fallbacks: SYNC_ALL, SYNC_NONE, SPLIT, DEPTH_STENCIL before, DRAW before,
        // ACCESS_DEPTH_STENCIL_WRITE before, ACCESS_COMMON, STREAM_OUTPUT, RAYTRACING, unknown.
        assert_full(SyncScope::from_enhanced(BSYNC_ALL, BSYNC_COMPUTE_SHADING, BACCESS_UNORDERED_ACCESS, BACCESS_SHADER_RESOURCE), "SYNC_ALL");
        assert_full(SyncScope::from_enhanced(0, BSYNC_COMPUTE_SHADING, BACCESS_NO_ACCESS, BACCESS_SHADER_RESOURCE), "SYNC_NONE");
        assert_full(SyncScope::from_enhanced(0x8000_0000, BSYNC_COMPUTE_SHADING, BACCESS_NO_ACCESS, BACCESS_SHADER_RESOURCE), "SYNC_SPLIT");
        assert_full(SyncScope::from_enhanced(BSYNC_DEPTH_STENCIL, BSYNC_PIXEL_SHADING, BACCESS_DEPTH_STENCIL_WRITE, BACCESS_SHADER_RESOURCE), "DEPTH_STENCIL before");
        assert_full(SyncScope::from_enhanced(BSYNC_DRAW, BSYNC_COMPUTE_SHADING, BACCESS_RENDER_TARGET, BACCESS_SHADER_RESOURCE), "SYNC_DRAW before");
        assert_full(SyncScope::from_enhanced(BSYNC_COMPUTE_SHADING, BSYNC_PIXEL_SHADING, 0, BACCESS_SHADER_RESOURCE), "ACCESS_COMMON before");
        assert_full(SyncScope::from_enhanced(BSYNC_COMPUTE_SHADING, BSYNC_PIXEL_SHADING, BACCESS_UNORDERED_ACCESS, 0), "ACCESS_COMMON after");
        assert_full(SyncScope::from_enhanced(BSYNC_COMPUTE_SHADING, BSYNC_PIXEL_SHADING, BACCESS_NO_ACCESS | BACCESS_SHADER_RESOURCE, BACCESS_SHADER_RESOURCE), "NO_ACCESS mixed");
        assert_full(SyncScope::from_enhanced(0x100, BSYNC_COMPUTE_SHADING, BACCESS_UNORDERED_ACCESS, BACCESS_SHADER_RESOURCE), "SYNC_RAYTRACING");
        assert_full(SyncScope::from_enhanced(BSYNC_COMPUTE_SHADING, BSYNC_PIXEL_SHADING, 0x100, BACCESS_SHADER_RESOURCE), "ACCESS_STREAM_OUTPUT");
    }

    #[test]
    fn xbox_sync_observed_packets_and_full_cases() {
        // Observed BOP 0x100000 (CS_PARTIAL_FLUSH)
        let cs = SyncScope::from_xbox_sync(0x0010_0000, 0, true);
        assert_narrow(
            cs,
            S::COMPUTE_SHADER,
            SHADER_WRITES,
            ALL_SHADERS | S::DRAW_INDIRECT,
            UAV_DST_ACCESS,
            "BOP CS_PARTIAL_FLUSH",
        );
        assert!(cs.bop_partial);

        // Observed BOP 0x700000 (CS|VS|PS_PARTIAL_FLUSH)
        let all_sh = SyncScope::from_xbox_sync(0x0070_0000, 0, true);
        assert_narrow(
            all_sh,
            ALL_SHADERS,
            SHADER_WRITES,
            ALL_SHADERS | S::DRAW_INDIRECT,
            UAV_DST_ACCESS,
            "BOP CS|VS|PS_PARTIAL_FLUSH",
        );

        // Observed TOP 0xc3c0, control=0x80020000 (GL2_WB|GL2_INV|GL1_INV|VCACHE_INV|KCACHE_INV|PFP_SYNC_ME)
        let top_pfp = SyncScope::from_xbox_sync(0x0000_c3c0, 0x8002_0000, false);
        assert_narrow(
            top_pfp,
            ALL_SHADERS | S::ALL_TRANSFER,
            SHADER_WRITES | A::TRANSFER_WRITE,
            ALL_SHADERS | S::DRAW_INDIRECT | S::VERTEX_INPUT | S::ALL_TRANSFER,
            UAV_DST_ACCESS | A::VERTEX_ATTRIBUTE_READ | A::INDEX_READ | TRANSFER_RW,
            "TOP 0xc3c0 standalone",
        );
        assert!(top_pfp.top_cache_only);
        assert!(!top_pfp.src_stage.contains(S::COLOR_ATTACHMENT_OUTPUT));
        assert!(!top_pfp.src_stage.intersects(DEPTH_STAGES));

        // Observed TOP 0xc380 & 0xc280, control=0x20000
        for flags in [0x0000_c380, 0x0000_c280] {
            let s = SyncScope::from_xbox_sync(flags, 0x0002_0000, false);
            assert_narrow(
                s,
                ALL_SHADERS | S::ALL_TRANSFER,
                SHADER_WRITES | A::TRANSFER_WRITE,
                ALL_SHADERS | S::DRAW_INDIRECT | S::ALL_TRANSFER,
                UAV_DST_ACCESS | TRANSFER_RW,
                "TOP 0xc380/0xc280",
            );
        }

        // CB flush + CB invalidate stay narrow (no DB flush!)
        let cb = SyncScope::from_xbox_sync(
            XSYNC_COLOR_BLOCK_DATA_FLUSH | XSYNC_COLOR_BLOCK_META_FLUSH | XSYNC_COLOR_BLOCK_INVALIDATE,
            0,
            true,
        );
        assert!(!cb.full);
        assert!(cb.src_stage.contains(S::COLOR_ATTACHMENT_OUTPUT));
        assert!(cb.dst_stage.contains(S::COLOR_ATTACHMENT_OUTPUT));
        assert!(!cb.src_stage.intersects(DEPTH_STAGES));

        // Must stay FULL: DEPTH_BLOCK_*, IDLE, BASE_COHERENCY, COLOR_BLOCK_COHERENCY,
        // STREAMOUT_FLUSH, SYNC_CPDMA, MCACHE_*, NONE, unknown sync/control bits.
        for (flags, ctrl, label) in [
            (0x0000_0000, 0, "NONE"),
            (0x0008_0000, 0, "DEPTH_BLOCK_DATA_FLUSH"),
            (0x1000_0000, 0, "DEPTH_BLOCK_META_FLUSH"),
            (0x2000_0000, 0, "DEPTH_BLOCK_COHERENCY"),
            (0x0400_0000, 0, "DEPTH_BLOCK_INVALIDATE"),
            (0x8000_0000, 0, "IDLE"),
            (0x0100_0000, 0, "BASE_COHERENCY"),
            (0x4000_0000, 0, "COLOR_BLOCK_COHERENCY"),
            (0x0080_0000, 0, "STREAMOUT_FLUSH"),
            (0x0002_0000, 0, "SYNC_CPDMA"),
            (0x0000_0010, 0, "MCACHE_WRITEBACK"),
            (0x0000_0020, 0, "MCACHE_INVALIDATE"),
            (0x0000_2000, 0, "unknown sync bit"),
            (0x0010_0000, 0x2000_0000, "IDLE_SELECT_ENGINE_PFP control"),
            (0x0010_0000, 0x0000_0001, "unknown control bit"),
        ] {
            assert_full(SyncScope::from_xbox_sync(flags, ctrl, true), label);
        }
    }

    #[test]
    fn folding_unions_and_bop_top_pairing() {
        let rtv_to_ps = SyncScope::from_transition(STATE_RENDER_TARGET, STATE_PIXEL_SHADER_RESOURCE);
        let copy_to_cs = SyncScope::from_transition(STATE_COPY_DEST, STATE_NON_PIXEL_SHADER_RESOURCE);
        let merged = rtv_to_ps.fold_next(copy_to_cs);
        assert_narrow(
            merged,
            S::COLOR_ATTACHMENT_OUTPUT | S::ALL_TRANSFER,
            A::COLOR_ATTACHMENT_WRITE | A::TRANSFER_WRITE,
            S::FRAGMENT_SHADER | NON_PIXEL_SHADERS,
            SHADER_READS,
            "union(RTV->PS, COPY->NON_PS)",
        );

        // Anything folded with FULL becomes FULL.
        assert_full(merged.fold_next(SyncScope::FULL), "narrow + FULL");
        assert_full(SyncScope::FULL.fold_next(merged), "FULL + narrow");

        // BOP CS_PARTIAL_FLUSH + TOP 0xc3c0 keeps pure COMPUTE_SHADER src_stage while
        // adding TOP's cache + PFP + L2 dst scopes.
        let bop_cs = SyncScope::from_xbox_sync(0x0010_0000, 0, true);
        let top_pfp = SyncScope::from_xbox_sync(0x0000_c3c0, 0x8002_0000, false);
        let paired = bop_cs.fold_next(top_pfp);
        assert_narrow(
            paired,
            S::COMPUTE_SHADER,
            SHADER_WRITES,
            ALL_SHADERS | S::DRAW_INDIRECT | S::VERTEX_INPUT | S::ALL_TRANSFER,
            UAV_DST_ACCESS | A::VERTEX_ATTRIBUTE_READ | A::INDEX_READ | TRANSFER_RW,
            "BOP CS_PARTIAL_FLUSH + TOP 0xc3c0",
        );

        // Consecutive UAV barriers stay `uav_only`, and narrow to COMPUTE_SHADER when
        // no graphics draws ran in the segment.
        let uav2 = SyncScope::from_uav().fold_next(SyncScope::from_uav());
        assert!(uav2.uav_only);
        assert_eq!(uav2.narrow_for_segment(false).src_stage, S::COMPUTE_SHADER);
        assert_eq!(uav2.narrow_for_segment(true).src_stage, ALL_SHADERS);

        // Folding UAV with a non-UAV transition drops `uav_only`.
        let uav_plus_rtv = SyncScope::from_uav().fold_next(rtv_to_ps);
        assert!(!uav_plus_rtv.uav_only);
        assert_eq!(
            uav_plus_rtv.narrow_for_segment(false).src_stage,
            ALL_SHADERS | S::COLOR_ATTACHMENT_OUTPUT
        );
    }

    #[test]
    fn table_uav_write_followed_by_indirect_keeps_draw_indirect_covered() {
        let cases = [
            ("UAV barrier", SyncScope::from_uav()),
            ("UAV barrier (compute-only segment)", SyncScope::from_uav().narrow_for_segment(false)),
            ("TRANSITION UAV -> INDIRECT_ARGUMENT", SyncScope::from_transition(STATE_UNORDERED_ACCESS, STATE_INDIRECT_ARGUMENT)),
            ("TRANSITION UAV -> UAV", SyncScope::from_transition(STATE_UNORDERED_ACCESS, STATE_UNORDERED_ACCESS)),
            (
                "ENHANCED CS UAV -> EXECUTE_INDIRECT",
                SyncScope::from_enhanced(
                    BSYNC_COMPUTE_SHADING,
                    BSYNC_EXECUTE_INDIRECT,
                    BACCESS_UNORDERED_ACCESS,
                    BACCESS_INDIRECT_ARGUMENT,
                ),
            ),
            ("BOP CS_PARTIAL_FLUSH", SyncScope::from_xbox_sync(0x0010_0000, 0, true)),
            (
                "BOP CS_PARTIAL_FLUSH + TOP 0xc3c0",
                SyncScope::from_xbox_sync(0x0010_0000, 0, true)
                    .fold_next(SyncScope::from_xbox_sync(0x0000_c3c0, 0x8002_0000, false)),
            ),
        ];
        for (label, scope) in cases {
            let b = scope.to_vk_barrier();
            assert!(
                b.src_stage_mask.contains(S::COMPUTE_SHADER),
                "{label}: must wait for COMPUTE_SHADER table write"
            );
            assert!(
                b.src_access_mask.contains(SHADER_WRITES),
                "{label}: must flush SHADER_WRITES"
            );
            assert!(
                b.dst_stage_mask.contains(S::DRAW_INDIRECT),
                "{label}: must cover DRAW_INDIRECT"
            );
            assert!(
                b.dst_access_mask.contains(A::INDIRECT_COMMAND_READ),
                "{label}: must cover INDIRECT_COMMAND_READ"
            );
            assert!(
                b.dst_stage_mask.contains(S::COMPUTE_SHADER)
                    && b.dst_access_mask.contains(A::SHADER_STORAGE_READ),
                "{label}: must cover indirect_guard compute read"
            );
        }
    }

    #[test]
    fn settles_transfers_and_covers_shader_writes_invariants() {
        // Narrow barriers that do NOT settle both color and depth targets from transfers.
        assert!(!SyncScope::from_uav().settles_transfers());
        assert!(!SyncScope::from_transition(STATE_RENDER_TARGET, STATE_PIXEL_SHADER_RESOURCE).settles_transfers());
        assert!(!SyncScope::from_transition(STATE_COPY_DEST, STATE_PIXEL_SHADER_RESOURCE).settles_transfers());
        assert!(!SyncScope::from_transition(STATE_COPY_DEST, STATE_RENDER_TARGET).settles_transfers());
        assert!(!SyncScope::from_xbox_sync(0x0010_0000, 0, true).settles_transfers());
        assert!(!SyncScope::from_xbox_sync(0x0000_c3c0, 0x8002_0000, false).settles_transfers());

        // FULL and transfer->(color+depth) DO settle transfers.
        assert!(SyncScope::FULL.settles_transfers());
        let both_targets = SyncScope::from_transition(STATE_COPY_DEST, STATE_RENDER_TARGET)
            .fold_next(SyncScope::from_transition(STATE_COPY_DEST, STATE_DEPTH_WRITE));
        assert!(both_targets.settles_transfers());

        // covers_shader_writes: narrow barriers missing COPY/VERTEX_INPUT or graphics src do NOT elide shader_writes.
        assert!(SyncScope::FULL.covers_shader_writes(true, true, false));
        assert!(SyncScope::FULL.covers_shader_writes(true, true, true));
        assert!(!SyncScope::from_uav().covers_shader_writes(true, false, false));
        assert!(!SyncScope::from_transition(STATE_COPY_DEST, STATE_PIXEL_SHADER_RESOURCE).covers_shader_writes(true, false, false));
        let cs_plus_pfp = SyncScope::from_xbox_sync(0x0010_0000, 0, true)
            .fold_next(SyncScope::from_xbox_sync(0x0000_c3c0, 0x8002_0000, false));
        assert!(cs_plus_pfp.covers_shader_writes(true, false, false));
        assert!(!cs_plus_pfp.covers_shader_writes(true, true, false));
        assert!(!cs_plus_pfp.covers_shader_writes(true, false, true));

        // Live switch is OFF by default and named NARROW_BARRIERS.
        assert_eq!(crate::live::def(crate::live::Id::NarrowBarriers).name, "NARROW_BARRIERS");
        assert_eq!(crate::live::default_value(crate::live::Id::NarrowBarriers), 0);
    }

    #[test]
    fn read_only_transition_invariants() {
        let rr1 = SyncScope::from_transition(STATE_PIXEL_SHADER_RESOURCE, STATE_NON_PIXEL_SHADER_RESOURCE);
        let rr2 = SyncScope::from_transition(STATE_DEPTH_READ, STATE_PIXEL_SHADER_RESOURCE);
        let rr3 = SyncScope::from_transition(STATE_COPY_SOURCE, STATE_VERTEX_AND_CONSTANT_BUFFER);
        assert!(rr1.is_read_only_transition());
        assert!(rr2.is_read_only_transition());
        assert!(rr3.is_read_only_transition());
        assert!(rr1.fold_next(rr2).is_read_only_transition());

        // WAR, RAW, WAW, COMMON, UAV, aliasing, and Xbox sync are NEVER read-only transitions.
        let war = SyncScope::from_transition(STATE_PIXEL_SHADER_RESOURCE, STATE_RENDER_TARGET);
        let raw = SyncScope::from_transition(STATE_RENDER_TARGET, STATE_PIXEL_SHADER_RESOURCE);
        let waw = SyncScope::from_transition(STATE_UNORDERED_ACCESS, STATE_COPY_DEST);
        assert!(!war.is_read_only_transition());
        assert!(!raw.is_read_only_transition());
        assert!(!waw.is_read_only_transition());
        assert!(!rr1.fold_next(war).is_read_only_transition());
        assert!(!rr1.fold_next(SyncScope::from_uav()).is_read_only_transition());
        assert!(!SyncScope::FULL.is_read_only_transition());
        assert!(!SyncScope::from_aliasing().is_read_only_transition());
        assert!(!SyncScope::from_xbox_sync(0x0010_0000, 0, true).is_read_only_transition());
    }
}
