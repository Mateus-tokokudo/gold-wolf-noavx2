//! Global binding validation mode (`OLDWOLF_VALIDATE_BINDINGS=1`) and GPU write
//! safety guard (`OLDWOLF_GUARD_GPU_WRITES=1`).
//!
//! Tracks live guest ranges explicitly handed to the GPU as resources (e.g.
//! `CreatePlacedResourceX` slot 133), classifies any GPU buffer address against
//! Vulkan-owned buffers, registered guest resources, and live XMem views, logs
//! every mismatch once with `(slot, expected, actual, shader)`, and ensures
//! stale/invalid/unregistered bindings resolve to a safe null buffer instead of
//! a previous occupant or ordinary title CPU memory.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::PathBuf,
    sync::{
        Arc, Mutex, OnceLock,
    },
    time::{Duration, Instant},
};

use crate::guest::{GuestRangeKind, classify_guest_range};

use super::Device;
pub(in crate::direct) use super::live_ranges::*;

fn setting(name: &str) -> bool {
    std::env::var_os(name)
        .or_else(|| std::env::var_os("OLDWOLF_STRICT_BINDINGS"))
        .is_some_and(|value| value == "1")
}

pub(in crate::direct) fn validate_bindings() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| setting("OLDWOLF_VALIDATE_BINDINGS") || skip_invalid_bindings())
}

pub(in crate::direct) fn skip_invalid_bindings() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_SKIP_INVALID_BINDINGS").is_some_and(|v| v == "1"))
}

pub(in crate::direct) fn guard_gpu_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| setting("OLDWOLF_GUARD_GPU_WRITES"))
}

pub(in crate::direct) fn refresh_buffer_records() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_REFRESH_BUFFER_RECORDS").is_some_and(|v| v == "1"))
}

/// An addressable span for raw roots without a writable logical resource.
const RAW_ROOT_BYTES: u64 = 256 << 10;
pub(super) const ROOT_COPY_WINDOW: u64 = 4 << 20;

pub(super) type RootRange = (u64, bool, u64, Option<(u64, u64)>);

pub(super) fn root_uav_range(device: &Device, shader: &str, slot: usize, address: u64) -> Option<RootRange> {
    let resource = device.live_guest_resources.find_covering(address, 4);
    let copies = crate::copy_backing::enabled();
    if let Some((kind, base, size, true)) = resource {
        let len = base + size - address;
        let guest = kind != "owned-buffer";
        let writable = !guest || if copies {
            crate::guest::root_range_access(address, len, true)
        } else {
            super::title_memory::access(address, len, true)
        };
        if writable {
            return Some((len, guest, base, None));
        }
    }
    static FALLBACK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !copies || !*FALLBACK.get_or_init(|| std::env::var_os("OLDWOLF_ROOT_FALLBACK").is_none_or(|v| v != "0")) {
        return None;
    }
    if let Some((base, size)) = device.owned_buffer_range_at(address, 4) {
        return Some((base + size - address, false, base, None));
    }
    let (base, size, kind, section, section_offset) = crate::guest::root_allocation(address)?;
    let stop = base + size;
    let limit = resource.map_or(address.saturating_add(RAW_ROOT_BYTES), |(_, start, bytes, _)|
        (start + bytes).min(address.saturating_add(ROOT_COPY_WINDOW)));
    let len = crate::guest::root_accessible_end(address, stop.min(limit), true)? - address;
    if len < 4 {
        return None;
    }
    static ROOTS: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());
    let mut roots = ROOTS.lock().unwrap_or_else(|e| e.into_inner());
    let log = roots.len() < 64 && roots.insert(address);
    drop(roots);
    if log {
        eprintln!("oldwolf root UAV backing | shader={shader} slot={slot} address={address:#x} span={len:#x} owner={kind} base={base:#x} section={section} section_offset={section_offset:#x} logical={resource:?}");
    }
    let start = ((address / ROOT_COPY_WINDOW) * ROOT_COPY_WINDOW).max(base);
    let end = (address / ROOT_COPY_WINDOW * ROOT_COPY_WINDOW + ROOT_COPY_WINDOW).min(stop);
    let window = if crate::guest::root_host::enabled()
        && crate::guest::root_host::copy_on_miss() && kind == "xmem-view" && len <= 64 << 10
    {
        // Small mapped roots may live in larger views. Seed at most the
        // covered 64 KiB footprint rather than refreshing a 4 MiB tile.
        let page = (address & !0xffff).max(base);
        let last = (page + (64 << 10)).min(stop);
        if address + len <= last { (page, last) } else { (address, address + len) }
    } else if address + len <= end {
        (start, end)
    } else {
        (address, address + len)
    };
    Some((len, true, address, Some(window)))
}

// ---- GPU address classification ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::direct) enum GpuAddressStatus {
    /// Vulkan-allocated buffer owned by the device (`CreateCommittedResource` / `CreatePlacedResource`).
    OwnedVkBuffer {
        base: u64,
        size: u64,
    },
    /// Guest address range explicitly handed to the GPU via a live `Resource` (e.g. slot 133).
    RegisteredResource {
        kind: &'static str,
        base: u64,
        size: u64,
        uav: bool,
    },
    /// Live XMem GPU virtual memory view (backing section still open).
    LiveXMem,
    /// Ordinary committed title CPU memory NOT handed to the GPU as a resource or XMem view.
    UnregisteredHostMemory,
    /// XMem view whose backing section has been closed/freed.
    DeadXMem,
    PartialXMem,
    ReadOnlyHostMemory,
    /// Unmapped, zero, or inaccessible address.
    Unmapped,
}

impl GpuAddressStatus {
    pub(in crate::direct) fn is_writable_gpu_resource(self) -> bool {
        matches!(
            self,
            Self::OwnedVkBuffer { .. } | Self::RegisteredResource { .. }
        )
    }

    pub(in crate::direct) fn is_storage_write(self) -> bool {
        matches!(
            self,
            Self::OwnedVkBuffer { .. } | Self::RegisteredResource { uav: true, .. }
        )
    }

    pub(in crate::direct) fn is_readable_gpu_address(self) -> bool {
        !matches!(self, Self::DeadXMem | Self::PartialXMem | Self::Unmapped)
    }

    pub(in crate::direct) fn reason(self) -> &'static str {
        match self {
            Self::OwnedVkBuffer { .. } => "owned_vk_buffer",
            Self::RegisteredResource { uav: false, .. } => "resource_without_uav_flag",
            Self::RegisteredResource { .. } => "registered_resource",
            Self::LiveXMem => "live_xmem",
            Self::UnregisteredHostMemory => "unregistered_host_memory",
            Self::DeadXMem => "dead_xmem",
            Self::PartialXMem => "partial_xmem",
            Self::ReadOnlyHostMemory => "readonly_host_memory",
            Self::Unmapped => "unmapped",
        }
    }
}

pub(in crate::direct) fn classify_gpu_address(
    device: &Device,
    address: u64,
    size: u64,
) -> GpuAddressStatus {
    if address == 0 || size == 0 || address.checked_add(size).is_none() {
        return GpuAddressStatus::Unmapped;
    }
    // 1. Vulkan-owned GPU buffer (`device.buffers`).
    if let Some((base, buf_size)) = device.owned_buffer_range_at(address, size) {
        return GpuAddressStatus::OwnedVkBuffer {
            base,
            size: buf_size,
        };
    }
    let unregistered = match classify_guest_range(address, size) {
        GuestRangeKind::DeadXMem => return GpuAddressStatus::DeadXMem,
        GuestRangeKind::PartialXMem => return GpuAddressStatus::PartialXMem,
        GuestRangeKind::Unmapped => return GpuAddressStatus::Unmapped,
        GuestRangeKind::HostReadOnly => return GpuAddressStatus::ReadOnlyHostMemory,
        GuestRangeKind::LiveXMem => GpuAddressStatus::LiveXMem,
        GuestRangeKind::HostCommitted => GpuAddressStatus::UnregisteredHostMemory,
    };
    device
        .live_guest_resources
        .find_covering(address, size)
        .map_or(unregistered, |(kind, base, size, uav)| {
            GpuAddressStatus::RegisteredResource {
                kind,
                base,
                size,
                uav,
            }
        })
}

#[derive(Default)]
pub(super) struct ValidationPass {
    ranges: HashMap<(u64, u64), GpuAddressStatus>,
    probed_tables: HashSet<(usize, TableSpan)>,
}

impl ValidationPass {
    pub(super) fn classify(
        &mut self,
        device: &Device,
        address: u64,
        size: u64,
    ) -> GpuAddressStatus {
        *self
            .ranges
            .entry((address, size))
            .or_insert_with(|| classify_gpu_address(device, address, size))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TableBinding {
    pub(super) base: u64,
    pub(super) root_slot: usize,
    pub(super) index: u32,
    pub(super) class: Option<super::root::Class>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct TableSpan {
    pub(super) base: u64,
    pub(super) root_slot: usize,
    pub(super) count: u32,
}

impl TableBinding {
    pub(super) fn check(
        self,
        device: &Device,
        views: &super::descriptors::Tables,
        shader: &str,
        pass: &mut ValidationPass,
        speculative: bool,
    ) -> bool {
        if let Some(handle) = views.table_handle(self.base, self.index) {
            return views.check_slot(
                device,
                handle,
                shader,
                || format!("root[{}][{}]", self.root_slot, self.index),
                self.class,
                speculative,
                pass,
            );
        }
        if speculative {
            return true;
        }
        log_mismatch(
            "table_slot",
            "outside_heap",
            shader,
            &format!("root[{}][{}]", self.root_slot, self.index),
            "descriptor inside the bound heap",
            &format!("base={:#x} offset={}", self.base, self.index),
            "skip-command",
        );
        false
    }
}

impl TableSpan {
    pub(super) fn check(
        self,
        device: &Device,
        views: &super::descriptors::Tables,
        shader: &str,
        pass: &mut ValidationPass,
        statics: &[TableBinding],
    ) {
        // The program owns the shader name throughout the submission.
        if !pass.probed_tables.insert((shader.as_ptr().addr(), self)) {
            return;
        }
        let mut static_slots = [false; super::bindless::DYNAMIC_SPAN as usize];
        for binding in statics {
            if binding.base == self.base
                && binding.root_slot == self.root_slot
                && let Some(slot) = static_slots.get_mut(binding.index as usize)
            {
                *slot = true;
            }
        }
        for index in 0..self.count {
            if static_slots[index as usize] {
                continue;
            }
            TableBinding {
                base: self.base,
                root_slot: self.root_slot,
                index,
                class: None,
            }
            .check(device, views, shader, pass, true);
        }
    }
}

pub(super) fn add_table_spans(
    root: &super::root::Bound,
    ranges: &[(u32, usize, u64)],
    dynamic: bool,
    spans: &mut Vec<TableSpan>,
) {
    for &(_, root_slot, base) in ranges {
        let count = root.validation_table_span(root_slot, dynamic, super::bindless::DYNAMIC_SPAN);
        let span = TableSpan {
            base,
            root_slot,
            count,
        };
        if count != 0 && !spans.contains(&span) {
            spans.push(span);
        }
    }
}

pub(super) fn check_buffer(
    device: &Device,
    resource: &super::Resource,
    offset: u64,
    size: u64,
    writable: bool,
    kind: &str,
    shader: &str,
    slot: &str,
) -> bool {
    if !validate_bindings() && !(writable && guard_gpu_writes()) {
        return true;
    }
    let expected = if writable {
        "live writable buffer range"
    } else {
        "live readable buffer range"
    };
    let range = resource.buffer_size();
    let guest = resource
        .guest_address()
        .and_then(|base| base.checked_add(offset));
    let status = guest.map(|address| classify_gpu_address(device, address, size));
    let reason = if !std::ptr::eq(&*resource.device, device) {
        "foreign_device"
    } else if !range.is_some_and(|len| offset.checked_add(size).is_some_and(|end| end <= len)) {
        "outside_resource"
    } else if let Some(status) = status
        && if writable {
            !status.is_writable_gpu_resource()
        } else {
            !status.is_readable_gpu_address()
        }
    {
        status.reason()
    } else if resource.buffer().is_some_and(|view| view.backing.is_dead()) {
        "dead_buffer_backing"
    } else {
        return true;
    };
    log_mismatch(
        kind,
        reason,
        shader,
        slot,
        expected,
        &format!(
            "guest={guest:#x?} offset={offset:#x} bytes={size:#x} resource_size={range:#x?} {status:?}"
        ),
        "skip-command",
    );
    false
}

pub(super) fn check_attachment(
    target: &super::descriptors::Attachment,
    shader: &str,
    slot: usize,
) -> bool {
    use ash::vk::ImageUsageFlags as Usage;
    let required = if target
        .range
        .aspect_mask
        .contains(ash::vk::ImageAspectFlags::COLOR)
    {
        Usage::COLOR_ATTACHMENT
    } else {
        Usage::DEPTH_STENCIL_ATTACHMENT
    };
    let image = target.image();
    if image.usage.contains(required) {
        return true;
    }
    log_mismatch(
        "image_binding",
        "missing_image_or_usage",
        shader,
        &format!("attachment[{slot}]"),
        &format!("{required:?}"),
        &format!("usage={:?} format={:?}", image.usage, image.format),
        "skip-command",
    );
    false
}

pub(super) fn check_image(
    resource: &super::Resource,
    required: ash::vk::ImageUsageFlags,
    shader: &str,
    slot: &str,
) -> bool {
    // Address-backed textures allocate private Vulkan images lazily.
    // Inspect their description without materializing the image.
    let (usage, guest) = match &resource.allocation {
        super::Allocation::Image(image) | super::Allocation::LoadedHandle { image, .. } => (Some(image.usage), None),
        super::Allocation::GuestImage { address, .. } => (
            resource
                .desc
                .image_meta(&resource.device.gpu)
                .ok()
                .map(|meta| meta.usage),
            Some(*address),
        ),
        super::Allocation::DeferredImage(_)
        | super::Allocation::LazyPlaced
        | super::Allocation::MipHandle(_) => (
            resource
                .desc
                .image_meta(&resource.device.gpu)
                .ok()
                .map(|meta| meta.usage),
            None,
        ),
        _ => (None, None),
    };
    // A depth image without transfer writes is written by drawing.
    let drawn = ash::vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    if usage.is_some_and(|usage| {
        usage.contains(required) || required == ash::vk::ImageUsageFlags::TRANSFER_DST && usage.contains(drawn)
    }) {
        return true;
    }
    log_mismatch(
        "image_binding",
        "missing_image_or_usage",
        shader,
        slot,
        &format!("{required:?}"),
        &format!(
            "guest={guest:#x?} allocation={:?} format={} {}x{}",
            usage, resource.desc.format, resource.desc.width, resource.desc.height
        ),
        "skip-command",
    );
    false
}

#[derive(Default)]
struct Mismatches {
    entries: BTreeMap<(String, String, String), u64>,
    total: u64,
    snapshot_total: Option<u64>,
    snapshot_at: Option<Instant>,
}

impl Mismatches {
    fn record(&mut self, shader: &str, slot: &str, reason: &str) -> bool {
        self.total += 1;
        let count = self
            .entries
            .entry((shader.to_owned(), slot.to_owned(), reason.to_owned()))
            .or_default();
        *count += 1;
        *count == 1
    }
}

static MISMATCHES: Mutex<Mismatches> = Mutex::new(Mismatches {
    entries: BTreeMap::new(),
    total: 0,
    snapshot_total: None,
    snapshot_at: None,
});

#[allow(clippy::too_many_arguments)]
pub(in crate::direct) fn log_mismatch(
    kind: &str,
    reason: &str,
    shader: &str,
    slot: &str,
    expected: &str,
    actual: &str,
    action: &str,
) {
    let mut mismatches = MISMATCHES.lock().unwrap_or_else(|e| e.into_inner());
    if mismatches.record(shader, slot, reason) {
        let action = if skip_invalid_bindings() {
            action
        } else {
            "log-only"
        };
        let actual = actual.replace(['\r', '\n', '\t'], " ");
        eprintln!(
            "oldwolf validate binding | kind={kind} reason={reason} shader=[{shader}] slot={slot} expected={expected} actual={actual} action={action}"
        );
    }
}

fn summary(mismatches: &Mismatches) -> String {
    use std::fmt::Write as _;
    let mut text = format!(
        "oldwolf binding summary | unique={} occurrences={}\nshader\tslot\treason\toccurrences\n",
        mismatches.entries.len(),
        mismatches.total,
    );
    for ((shader, slot, reason), count) in &mismatches.entries {
        let _ = writeln!(text, "{shader}\t{slot}\t{reason}\t{count}");
    }
    text
}

pub(crate) fn write_summary(final_report: bool) {
    if !validate_bindings() && !guard_gpu_writes() {
        return;
    }
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    let path =
        PATH.get_or_init(|| std::env::var_os("OLDWOLF_BINDING_SUMMARY_PATH").map(PathBuf::from));
    if path.is_none() && !final_report {
        return;
    }
    let mut mismatches = MISMATCHES.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if !final_report
        && (mismatches.snapshot_total == Some(mismatches.total)
            || mismatches
                .snapshot_at
                .is_some_and(|last| now.duration_since(last) < Duration::from_secs(5)))
    {
        return;
    }
    let report = summary(&mismatches);
    if let Some(path) = path {
        let temporary = path.with_extension("tsv.tmp");
        if let Err(error) =
            std::fs::write(&temporary, &report).and_then(|()| std::fs::rename(temporary, path))
        {
            eprintln!("oldwolf binding summary write failed | {error}");
        } else {
            mismatches.snapshot_total = Some(mismatches.total);
        }
        mismatches.snapshot_at = Some(now);
    }
    if final_report {
        eprint!("{report}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mismatch_summary_counts_repeats_by_shader_logical_slot_and_reason() {
        let mut mismatches = Mismatches::default();
        assert!(mismatches.record("vs=123 ps=456", "root[0][2]", "stale_record"));
        assert!(!mismatches.record("vs=123 ps=456", "root[0][2]", "stale_record"));
        assert!(mismatches.record("vs=123 ps=456", "root[0][3]", "stale_record"));
        assert!(mismatches.record("vs=123 ps=457", "root[0][2]", "stale_record"));
        assert!(mismatches.record("vs=123 ps=456", "root[0][2]", "outside_heap"));
        let table = summary(&mismatches);
        assert!(table.contains("unique=4 occurrences=5"));
        assert!(table.contains("vs=123 ps=456\troot[0][2]\tstale_record\t2"));
    }

    #[test]
    fn guest_resource_registry_tracks_live_lifetime() {
        let registry = Arc::new(LiveGuestResources::default());
        let mut backing = vec![0xA5u8; 4096];
        let ptr = backing.as_mut_ptr() as u64;

        assert_eq!(
            classify_guest_range(ptr, 256),
            GuestRangeKind::HostCommitted,
            "ordinary CPU heap must be classified as HostCommitted"
        );
        assert!(
            registry
                .find_covering(ptr + 64, 128)
                .is_none(),
            "unregistered CPU heap must not be in live_guest_resources"
        );

        let token = register_guest_resource(&registry, ptr, 4096, "slot133-buffer", true).unwrap();
        assert_eq!(
            registry.find_covering(ptr + 64, 128),
            Some(("slot133-buffer", ptr, 4096, true)),
            "registered slot133 resource must be found while alive"
        );
        assert!(
            registry
                .find_covering(ptr + 4000, 256)
                .is_none(),
            "out-of-bounds subrange must not match"
        );

        drop(token);
        assert!(
            registry
                .find_covering(ptr + 64, 128)
                .is_none(),
            "dropped resource must be unregistered immediately"
        );
    }
}
