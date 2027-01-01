//! Capture driver fault addresses and address ownership without logging during play.
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    io::{self, Write},
    path::PathBuf,
    sync::{
        LazyLock, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering::Relaxed},
    },
};

use ash::vk::{self, Handle};

const HISTORY: usize = 32_768;
type Key = (i32, u64);

#[derive(Clone, Copy)]
struct Stamp {
    frame: u64,
    batch: u64,
}

static FRAME: AtomicU64 = AtomicU64::new(0);
static SUBMISSION: AtomicU64 = AtomicU64::new(0);

fn now() -> Stamp {
    Stamp {
        frame: FRAME.load(Relaxed),
        batch: SUBMISSION.load(Relaxed),
    }
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_DEVICE_FAULT").is_none_or(|v| v != "0"))
}

pub(crate) fn strict_lifetime() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_GPU_LIFETIME").is_none_or(|v| v != "0"))
}

pub(crate) fn frame(frame: u64) {
    FRAME.store(frame, Relaxed);
}
pub(crate) fn submission_number() -> u64 {
    now().batch
}

pub(crate) fn begin_submission() {
    SUBMISSION.fetch_add(1, Relaxed);
}

fn key<T: Handle>(handle: T) -> Key {
    (T::TYPE.as_raw(), handle.as_raw())
}

struct Resource {
    object: Key,
    address: u64,
    size: u64,
    label: &'static str,
    created: Stamp,
    last_used: Stamp,
    retired: Option<(&'static str, Stamp)>,
    destroyed: Option<Stamp>,
    title: Option<(u64, u64)>,
    memory: Option<(Key, u64, u64)>,
}

#[derive(Clone, Copy)]
struct Binding {
    object: Key,
    address: u64,
    size: u64,
    when: Stamp,
    removed: Option<Stamp>,
}

#[derive(Default)]
struct State {
    live: BTreeMap<Key, Resource>,
    dead: VecDeque<Resource>,
    bound: BTreeMap<(Key, u64, u64), Binding>,
    unbound: VecDeque<Binding>,
}

/// What each binding of the native set was last written with, and what the
/// last writes replaced. The recorders write tens of thousands a frame, so
/// this has no lock: one word per slot, in pages made on first use.
struct Bound {
    kind: AtomicI32,
    pages: [OnceLock<Box<[AtomicU64]>>; BOUND_PAGES],
}

const BOUND_PAGE: usize = 1024;
const BOUND_PAGES: usize = 4096;
const BOUND_BINDINGS: usize = 8;

static BOUND: [Bound; BOUND_BINDINGS] =
    [const { Bound { kind: AtomicI32::new(0), pages: [const { OnceLock::new() }; BOUND_PAGES] } }; BOUND_BINDINGS];

/// `[binding << 32 | slot, handle, frame, batch]`.
static REPLACED: [[AtomicU64; 4]; HISTORY] = [const { [const { AtomicU64::new(0) }; 4] }; HISTORY];
static REPLACED_NEXT: AtomicU64 = AtomicU64::new(0);

/// `(binding, slot, object)` of everything the set holds.
fn bound_slots(mut each: impl FnMut(u32, u32, Key)) {
    for (binding, bound) in BOUND.iter().enumerate() {
        let kind = bound.kind.load(Relaxed);
        for (page, slots) in bound.pages.iter().enumerate() {
            for (index, handle) in slots.get().into_iter().flatten().enumerate() {
                let handle = handle.load(Relaxed);
                if handle != 0 {
                    each(binding as u32, (page * BOUND_PAGE + index) as u32, (kind, handle));
                }
            }
        }
    }
}

/// The writes that replaced something, oldest first.
fn replaced_slots(mut each: impl FnMut(u32, u32, Key, Stamp)) {
    let next = REPLACED_NEXT.load(Relaxed);
    for at in next.saturating_sub(HISTORY as u64)..next {
        let [slot, handle, frame, batch] = REPLACED[at as usize % HISTORY].each_ref().map(|word| word.load(Relaxed));
        let (binding, slot) = ((slot >> 32) as u32, slot as u32);
        let kind = BOUND[binding as usize % BOUND_BINDINGS].kind.load(Relaxed);
        each(binding, slot, (kind, handle), Stamp { frame, batch });
    }
}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| Mutex::new(State::default()));

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn remember<T>(items: &mut VecDeque<T>, value: T) {
    if items.len() == HISTORY {
        items.pop_front();
    }
    items.push_back(value);
}

pub(crate) fn created<T: Handle + Copy>(handle: T, address: u64, size: u64, label: &'static str) {
    if enabled() && handle.as_raw() != 0 {
        let now = now();
        let object = key(handle);
        state().live.insert(
            object,
            Resource {
                object,
                address,
                size,
                label,
                created: now,
                last_used: now,
                retired: None,
                destroyed: None,
                title: None,
                memory: None,
            },
        );
    }
}

pub(crate) fn title_range<T: Handle>(handle: T, address: u64, size: u64) {
    if enabled()
        && let Some(r) = state().live.get_mut(&key(handle))
    {
        r.title = Some((address, size));
    }
}

pub(crate) fn memory<T: Handle>(handle: T, memory: vk::DeviceMemory, offset: u64, bytes: u64) {
    if enabled()
        && let Some(resource) = state().live.get_mut(&key(handle))
    {
        resource.memory = Some((key(memory), offset, bytes));
    }
}

pub(crate) fn used<T: Handle>(handle: T) {
    if enabled()
        && let Some(r) = state().live.get_mut(&key(handle))
    {
        r.last_used = now();
    }
}

pub(crate) fn disposition<T: Handle>(handle: T, reason: &'static str) {
    if enabled()
        && let Some(r) = state().live.get_mut(&key(handle))
    {
        r.retired = Some((reason, now()));
    }
}

pub(crate) fn destroyed<T: Handle>(handle: T) {
    if enabled() {
        let mut s = state();
        if let Some(mut r) = s.live.remove(&key(handle)) {
            r.destroyed = Some(now());
            remember(&mut s.dead, r);
        }
    }
}

/// Bindless descriptor address/image correlation. A typed null removes the old link.
pub(crate) fn descriptor<T: Handle>(binding: u32, slot: u32, object: Option<T>) {
    descriptor_at(binding, slot, object, || REPLACED_NEXT.fetch_add(1, Relaxed) as usize);
}

/// The same from who writes slot after slot. A recorder takes a few places of
/// the history at a time: one each took the line from the others at every slot.
pub(crate) fn descriptor_in_a_row<T: Handle>(binding: u32, slot: u32, object: Option<T>) {
    const PLACES: u64 = 16;
    thread_local! {
        static OWN: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    }
    descriptor_at(binding, slot, object, || {
        let (mut next, mut end) = OWN.get();
        if next == end {
            next = REPLACED_NEXT.fetch_add(PLACES, Relaxed) as u64;
            end = next + PLACES;
        }
        OWN.set((next + 1, end));
        next as usize
    });
}

/// Asks for what is known of a slot that is written soon.
#[inline]
pub(crate) fn descriptor_ahead(binding: u32, slot: u32) {
    #[cfg(target_arch = "x86_64")]
    if let Some(held) = BOUND
        .get(binding as usize)
        .and_then(|bound| bound.pages.get(slot as usize / BOUND_PAGE)?.get()?.get(slot as usize % BOUND_PAGE))
    {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // SAFETY: a hint, which reads nothing the program can see.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(held).cast()) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (binding, slot);
}

fn descriptor_at<T: Handle>(binding: u32, slot: u32, object: Option<T>, place: impl FnOnce() -> usize) {
    if !enabled() {
        return;
    }
    let (page, index) = (slot as usize / BOUND_PAGE, slot as usize % BOUND_PAGE);
    let Some(bound) = BOUND.get(binding as usize) else { return };
    let Some(page) = bound.pages.get(page) else { return };
    let next = object.map_or(0, |object| object.as_raw());
    if page.get().is_none() && next == 0 {
        return;
    }
    let held = &page.get_or_init(|| (0..BOUND_PAGE).map(|_| AtomicU64::new(0)).collect())[index];
    // Nobody else writes this slot now: its writer has it to itself.
    let previous = held.load(Relaxed);
    if previous == next {
        return;
    }
    held.store(next, Relaxed);
    if next != 0 && bound.kind.load(Relaxed) != T::TYPE.as_raw() {
        bound.kind.store(T::TYPE.as_raw(), Relaxed);
    }
    if previous != 0 {
        let when = now();
        let at = place() % HISTORY;
        let words = [u64::from(binding) << 32 | u64::from(slot), previous, when.frame, when.batch];
        for (word, value) in REPLACED[at].iter().zip(words) {
            word.store(value, Relaxed);
        }
    }
}

/// No Vulkan calls or I/O from the driver's address-binding callback.
unsafe extern "system" fn address_callback(
    _: vk::DebugUtilsMessageSeverityFlagsEXT,
    types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _: *mut std::ffi::c_void,
) -> vk::Bool32 {
    if !types.contains(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING) {
        return vk::FALSE;
    }
    let Some(data) = (unsafe { data.as_ref() }) else {
        return vk::FALSE;
    };
    let mut next = data.p_next.cast::<vk::BaseInStructure<'_>>();
    while let Some(header) = unsafe { next.as_ref() } {
        if header.s_type == vk::StructureType::DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT {
            let binding = unsafe { &*next.cast::<vk::DeviceAddressBindingCallbackDataEXT<'_>>() };
            if data.object_count == 0 || data.p_objects.is_null() {
                break;
            }
            let objects =
                unsafe { std::slice::from_raw_parts(data.p_objects, data.object_count as usize) };
            let mut s = state();
            for object in objects {
                let key = (object.object_type.as_raw(), object.object_handle);
                let id = (key, binding.base_address, binding.size);
                if binding.binding_type == vk::DeviceAddressBindingTypeEXT::BIND {
                    s.bound.insert(
                        id,
                        Binding {
                            object: key,
                            address: binding.base_address,
                            size: binding.size,
                            when: now(),
                            removed: None,
                        },
                    );
                } else if let Some(mut previous) = s.bound.remove(&id) {
                    previous.removed = Some(now());
                    remember(&mut s.unbound, previous);
                }
            }
            break;
        }
        next = header.p_next;
    }
    vk::FALSE
}

pub(crate) struct Messenger {
    ext: ash::ext::debug_utils::Instance,
    handle: vk::DebugUtilsMessengerEXT,
}

impl Messenger {
    pub(crate) fn new(entry: &ash::Entry, instance: &ash::Instance) -> Option<Self> {
        let ext = ash::ext::debug_utils::Instance::new(entry, instance);
        let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::INFO)
            .message_type(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING)
            .pfn_user_callback(Some(address_callback));
        let handle = unsafe { ext.create_debug_utils_messenger(&info, None) }.ok()?;
        Some(Self { ext, handle })
    }
}

impl Drop for Messenger {
    fn drop(&mut self) {
        unsafe { self.ext.destroy_debug_utils_messenger(self.handle, None) };
    }
}

#[derive(Default)]
pub(crate) struct Reporter {
    pub(crate) extension: Option<ash::ext::device_fault::Device>,
    once: AtomicBool,
}

/// Report header plus the last live switch changes, so a fault names the
/// switches that moved just before it.
fn write_head(file: &mut dyn Write, operation: &str, frame: u64, batch: u64) {
    let _ = writeln!(file, "oldwolf device lost | operation={operation} frame={frame} batch={batch}");
    crate::live::write_trail(file);
}

/// The one line for the log: the call that was told first, and what the card
/// had not finished then.
fn first_line(operation: &str, at: Stamp, unfinished: &str) -> String {
    format!("oldwolf device lost first | call={operation} frame={} submission={} | {unfinished}", at.frame, at.batch)
}

fn path() -> PathBuf {
    std::env::var_os("OLDWOLF_DEVICE_FAULT_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("oldwolf.gpu-fault.txt"))
}

impl Reporter {
    /// Query immediately on loss, before the submission and descriptor owners unwind.
    pub(crate) fn report(&self, operation: &str, context: impl FnOnce(&mut dyn Write)) {
        // Whoever hears of the loss first says so, before anything here can take long.
        static FIRST: AtomicBool = AtomicBool::new(true);
        if FIRST.swap(false, Relaxed) {
            eprintln!("{}", first_line(operation, now(), &crate::direct::unfinished_batch()));
        }
        crate::hud::note_alert("DEVICE_LOST", crate::copy_backing::frame_number(), operation);
        eprint!("oldwolf device lost {}", crate::live::trail_text());
        // Every device-lost path comes here: name the draw the GPU stopped in.
        crate::direct::draw_markers::report(&format!("device lost op={operation}"));
        if !enabled() || self.once.swap(true, Relaxed) {
            return;
        }
        let output = path();
        let mut file: Box<dyn Write> = match std::fs::File::create(&output) {
            Ok(file) => Box::new(io::BufWriter::new(file)),
            Err(error) => {
                eprintln!(
                    "oldwolf device fault file unavailable | {} | {error}",
                    output.display()
                );
                Box::new(io::stderr())
            }
        };
        let stamp = now();
        write_head(&mut *file, operation, stamp.frame, stamp.batch);
        context(&mut *file);
        let addresses = match &self.extension {
            Some(ext) => query(ext, &mut *file, &output),
            None => {
                let _ = writeln!(
                    file,
                    "VK_EXT_device_fault unavailable. Address matching needs a driver-reported address."
                );
                Vec::new()
            }
        };
        dump_owners(&mut *file, &addresses);
        let _ = file.flush();
        eprintln!("oldwolf device fault report | {}", output.display());
    }
}

fn query(
    ext: &ash::ext::device_fault::Device,
    out: &mut dyn Write,
    file: &std::path::Path,
) -> Vec<vk::DeviceFaultAddressInfoEXT> {
    let get = ext.fp().get_device_fault_info_ext;
    let mut counts = vk::DeviceFaultCountsEXT::default();
    let status = unsafe { get(ext.device(), &mut counts, std::ptr::null_mut()) };
    let _ = writeln!(
        out,
        "vkGetDeviceFaultInfoEXT counts={status:?} addresses={} vendors={} binary={}",
        counts.address_info_count, counts.vendor_info_count, counts.vendor_binary_size
    );
    if status != vk::Result::SUCCESS {
        return Vec::new();
    }
    counts.address_info_count = counts.address_info_count.min(16_384);
    counts.vendor_info_count = counts.vendor_info_count.min(4_096);
    counts.vendor_binary_size = counts.vendor_binary_size.min(32 << 20);
    let mut addresses =
        vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
    let mut vendors =
        vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
    let mut binary = vec![0u8; counts.vendor_binary_size as usize];
    let mut info = vk::DeviceFaultInfoEXT::default();
    if !addresses.is_empty() {
        info.p_address_infos = addresses.as_mut_ptr();
    }
    if !vendors.is_empty() {
        info.p_vendor_infos = vendors.as_mut_ptr();
    }
    if !binary.is_empty() {
        info.p_vendor_binary_data = binary.as_mut_ptr().cast();
    }
    let status = unsafe { get(ext.device(), &mut counts, &mut info) };
    let _ = writeln!(
        out,
        "vkGetDeviceFaultInfoEXT data={status:?} description={:?}",
        info.description_as_c_str()
    );
    if !matches!(status, vk::Result::SUCCESS | vk::Result::INCOMPLETE) {
        return Vec::new();
    }
    vendors.truncate(counts.vendor_info_count as usize);
    for vendor in vendors {
        let _ = writeln!(
            out,
            "vendor fault code={:#x} data={:#x} description={:?}",
            vendor.vendor_fault_code,
            vendor.vendor_fault_data,
            vendor.description_as_c_str()
        );
    }
    binary.truncate(counts.vendor_binary_size as usize);
    if !binary.is_empty() {
        let sidecar = file.with_extension("bin");
        let _ = writeln!(
            out,
            "vendor binary {} result={:?}",
            sidecar.display(),
            std::fs::write(&sidecar, &binary)
        );
    }
    addresses.truncate(counts.address_info_count as usize);
    addresses
}

fn dump_owners(out: &mut dyn Write, addresses: &[vk::DeviceFaultAddressInfoEXT]) {
    let state = state();
    let mut matched = BTreeSet::new();
    for fault in addresses {
        let low = fault.reported_address;
        let precision = fault.address_precision.max(1);
        let start = low & !(precision - 1);
        let end = start.saturating_add(precision);
        let _ = writeln!(
            out,
            "fault address={low:#x} precision={precision} range={start:#x}..{end:#x} type={:?}",
            fault.address_type
        );
        let hits = |at: u64, size: u64| at != 0 && at < end && start < at.saturating_add(size);
        let mut found = false;
        for b in state
            .bound
            .values()
            .chain(state.unbound.iter())
            .filter(|b| hits(b.address, b.size))
        {
            found = true;
            matched.insert(b.object);
            let _ = writeln!(
                out,
                "  driver binding object={:?} va={:#x}+{:#x} bound_frame={} bound_batch={} unbound={:?}",
                b.object,
                b.address,
                b.size,
                b.when.frame,
                b.when.batch,
                b.removed.map(|at| (at.frame, at.batch))
            );
        }
        for r in state
            .live
            .values()
            .chain(state.dead.iter())
            .filter(|r| hits(r.address, r.size))
        {
            found = true;
            matched.insert(r.object);
        }
        if !found {
            let _ = writeln!(out, "  owner none in captured address ranges");
        }
        // Memory-only reports can identify a pooled allocation without
        // identifying its suballocation. Label these possible owners.
        let memory_type = vk::ObjectType::DEVICE_MEMORY.as_raw();
        for r in state.live.values().chain(state.dead.iter()) {
            if let Some((memory, offset, bytes)) = r.memory
                && memory.0 == memory_type
                && matched.contains(&memory)
                && !matched.contains(&r.object)
            {
                let _ = writeln!(
                    out,
                    "  allocation candidate object={:?} memory={memory:?}+{offset:#x} size={bytes:#x}",
                    r.object
                );
                matched.insert(r.object);
            }
        }
    }
    let _ = writeln!(
        out,
        "resource inventory | live={} history={} driver_bindings={} slots={}",
        state.live.len(),
        state.dead.len(),
        state.bound.len(),
        {
            let mut slots = 0;
            bound_slots(|_, _, _| slots += 1);
            slots
        }
    );
    if matched.is_empty() {
        let current = now();
        matched.extend(
            state
                .live
                .values()
                .filter(|r| r.last_used.batch == current.batch)
                .map(|r| r.object),
        );
        let _ = writeln!(
            out,
            "no address match. Listed owners were referenced in the active batch."
        );
    }
    for r in state
        .live
        .values()
        .chain(state.dead.iter())
        .filter(|r| matched.contains(&r.object))
    {
        let _ = writeln!(
            out,
            "resource object={:?} kind={} bda={:#x}+{:#x} guest={:?} created={} last_used={} last_batch={} memory={:?} state={} retired={:?} destroyed={:?}",
            r.object,
            r.label,
            r.address,
            r.size,
            r.title,
            r.created.frame,
            r.last_used.frame,
            r.last_used.batch,
            r.memory,
            if r.destroyed.is_none() {
                "live"
            } else {
                "freed"
            },
            r.retired.map(|(reason, at)| (reason, at.frame, at.batch)),
            r.destroyed.map(|at| (at.frame, at.batch))
        );
    }
    bound_slots(|binding, slot, object| {
        if matched.contains(&object) {
            let _ = writeln!(out, "descriptor binding={binding} slot={slot} object={object:?}");
        }
    });
    replaced_slots(|binding, slot, object, when| {
        if matched.contains(&object) {
            let _ = writeln!(
                out,
                "previous descriptor binding={binding} slot={slot} object={object:?} replaced_frame={} batch={}",
                when.frame, when.batch
            );
        }
    });
}

#[cfg(test)]
mod bound_tests {
    use ash::vk::{self, Handle};

    #[test]
    fn the_set_is_known_without_a_lock() {
        if !super::enabled() {
            return;
        }
        let (a, b) = (vk::Image::from_raw(0x51), vk::Image::from_raw(0x52));
        let slot = 3_000_001;
        let held = || {
            let mut found = Vec::new();
            super::bound_slots(|binding, at, object| {
                if (binding, at) == (7, slot) {
                    found.push(object);
                }
            });
            found
        };
        super::descriptor(7, slot, Some(a));
        super::descriptor(7, slot, Some(a));
        assert_eq!(held(), [super::key(a)]);
        super::descriptor(7, slot, Some(b));
        assert_eq!(held(), [super::key(b)]);
        super::descriptor::<vk::Image>(7, slot, None);
        assert!(held().is_empty());
        let mut old = Vec::new();
        super::replaced_slots(|binding, at, object, _| {
            if (binding, at) == (7, slot) {
                old.push(object);
            }
        });
        assert_eq!(old, [super::key(a), super::key(b)]);
    }
}

#[cfg(test)]
mod live_trail_tests {
    use crate::live::{self, Id, Source};

    #[test]
    fn the_first_loss_is_one_line_with_the_call_and_the_batch() {
        let line = super::first_line("vkQueuePresentKHR", super::Stamp { frame: 9, batch: 4 }, &crate::direct::unfinished_batch());
        assert!(line.starts_with("oldwolf device lost first | call=vkQueuePresentKHR frame=9 submission=4 | "), "{line}");
        assert!(!line.contains('\n'));
    }

    #[test]
    fn live_trail_in_forced_fault_report() {
        let before = live::int(Id::CoalesceMetWaits);
        live::request(Id::CoalesceMetWaits, 1 - before, Source::Menu).unwrap();
        live::frame_boundary();
        let mut report = Vec::new();
        super::write_head(&mut report, "queue_submit", 77, 3);
        let text = String::from_utf8(report).unwrap();
        assert!(text.starts_with("oldwolf device lost | operation=queue_submit frame=77 batch=3"));
        assert!(text.contains("live switch trail"));
        assert!(text.contains(&format!("COALESCE_MET_WAITS = {}", 1 - before)), "{text}");
        assert!(text.contains("source=menu"), "{text}");
        live::request(Id::CoalesceMetWaits, before, Source::Menu).unwrap();
        live::frame_boundary();
    }
}
