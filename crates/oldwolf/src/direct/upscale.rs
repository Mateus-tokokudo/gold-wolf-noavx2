//! The title's calls of its FidelityFX upscaler, done by [`crate::fsr3`].
//!
//! The title has two upscalers: its own, and one that hands a frame to
//! `amd_fidelityfx_loader_xbox.dll`. It can change between them while it runs
//! (see `title_look`). The library in its folder has only FSR 4, which this
//! card cannot run, so its five functions are ours: a dispatch becomes one
//! command in the title's list, in the place where the title's own passes
//! would be, and the rest is a few numbers.
//!
//! The descriptions are those of the FidelityFX API (MIT): chains, each with
//! its type and the address of the next.

use std::{
    collections::BTreeMap,
    ffi::c_void,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed},
    },
    time::Instant,
};

use anyhow::{Context as _, Result, anyhow, ensure};
use ash::vk;
use victory_hle::{HleExport, HleModule};

use super::{Command, List, Resource, core2};
use crate::{
    com::{Ref, This},
    fsr3::{Frame, Fsr3, Numbers, Pictures, Shape, jitter_phases},
    gpu::Gpu,
    image::Image,
    title_look,
};

const OK: u32 = 0;
const UNKNOWN_TYPE: u32 = 2;
const FAILED: u32 = 3;
const PARAMETER: u32 = 6;

const CREATE: u64 = 0x1_0000;
const DISPATCH: u64 = 0x1_0001;
const RATIO: u64 = 0x1_0002;
const RENDER_SIZE: u64 = 0x1_0003;
const JITTER_PHASES: u64 = 0x1_0004;
const JITTER: u64 = 0x1_0005;
const MEMORY: u64 = 0x1_0008;

/// Bits of the flags of a context.
const DEPTH_INVERTED: u32 = 1 << 3;
const DEPTH_ENDLESS: u32 = 1 << 4;
const OWN_EXPOSURE: u32 = 1 << 5;
/// What `fsr3`'s shaders are not made for: motion of the shown size or with
/// the jitter in it, and colours that are not linear.
const NOT_MADE_FOR: u32 = 1 << 1 | 1 << 2 | 1 << 8;

#[repr(C)]
#[derive(Clone, Copy)]
struct Head {
    kind: u64,
    next: *const Head,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Create {
    head: Head,
    flags: u32,
    most_drawn: [u32; 2],
    most_shown: [u32; 2],
    message: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Texture {
    resource: This,
    description: [u32; 8],
    state: u32,
}

/// Colour, depth, motion, exposure, reactive and transparency mask, output.
#[repr(C)]
#[derive(Clone, Copy)]
struct Dispatch {
    head: Head,
    list: This,
    textures: [Texture; 7],
    jitter: [f32; 2],
    motion_scale: [f32; 2],
    drawn: [u32; 2],
    shown: [u32; 2],
    /// Two of the words are flags of one byte.
    sharpen: u8,
    sharpness: f32,
    frame_ms: f32,
    pre_exposure: f32,
    reset: u8,
    planes: [f32; 2],
    fov: f32,
    to_meters: f32,
    flags: u32,
}

const _: () = assert!(size_of::<Create>() == 0x30 && size_of::<Texture>() == 0x30 && size_of::<Dispatch>() == 0x1b0);

/// R9G9B9E5, what the title wants the picture as.
const PACKED: u32 = 67;

/// One of the title's contexts. What it takes on the card is made at its first
/// frame, when the title's device and the output's format are known.
pub(super) struct Upscaler {
    shape: Shape,
    made: OnceLock<Option<Made>>,
    frames: AtomicU32,
}

struct Made {
    fsr: Fsr3,
    /// Whether the output is R9G9B9E5.
    packed: bool,
    /// Goes after `fsr`.
    _gpu: Arc<Gpu>,
}

// SAFETY: Vulkan handles and plain numbers; what changes is behind a lock.
unsafe impl Send for Made {}
// SAFETY: as above.
unsafe impl Sync for Made {}

impl Upscaler {
    /// With its first output, which decides what the last pass writes.
    fn made(&self, gpu: &Arc<Gpu>, output: &Resource) -> Option<&Made> {
        let made = self.made.get_or_init(|| {
            let started = Instant::now();
            first_frames_begin(gpu);
            match make(gpu, Shape { packed: output.desc.format == PACKED, ..self.shape }) {
                Ok(made) => {
                    let ([w, h], [sw, sh]) = (self.shape.drawn, self.shape.shown);
                    println!(
                        "oldwolf fsr | FSR 3.1 made for {w}x{h} -> {sw}x{sh} in {} ms, output of format {} packed={}",
                        started.elapsed().as_millis(), output.desc.format, made.packed
                    );
                    Some(made)
                }
                Err(error) => {
                    first_frames_over();
                    title_look::fsr_failed(&format!("{error:#}"));
                    None
                }
            }
        });
        made.as_ref()
    }
}

fn make(gpu: &Arc<Gpu>, shape: Shape) -> Result<Made> {
    ensure!(!fails_on_purpose("2"), "OLDWOLF_FSR_FAILS=2");
    let push = gpu.push_descriptors.as_ref().context("the driver has no push descriptors")?;
    // SAFETY: the device of `gpu`, which is kept with what is made; it has
    // every feature its driver offers.
    let fsr = unsafe {
        let memory = gpu.instance.get_physical_device_memory_properties(gpu.physical);
        Fsr3::new(&gpu.device, push, &memory, vk::PipelineCache::null(), shape)?
    };
    Ok(Made { fsr, packed: shape.packed, _gpu: gpu.clone() })
}

/// Tries all of FSR on a small picture, before the title is told to use it: a
/// title whose upscaler or picture cannot be made does not start.
/// `OLDWOLF_FSR_FAILS=1` lets this fail, `2` the first frame.
pub(crate) fn try_out(gpu: &Gpu) -> Result<()> {
    ensure!(!fails_on_purpose("1"), "OLDWOLF_FSR_FAILS=1");
    ensure!(core2::enabled(), "it needs OLDWOLF_CORE2=1");
    let push = gpu.push_descriptors.as_ref().context("the driver has no push descriptors")?;
    crate::image::shared_exponent_target(gpu)?;
    if let Some(file) = first_frames_file() {
        ensure!(
            !stands(file, &whose(gpu)),
            "an earlier start ended in its first frames; {} away or UPSCALER=0 for one start tries it again", file.display()
        );
    }
    first_frames_begin(gpu);
    let shape = Shape { drawn: [64; 2], shown: [96; 2], endless: true, own_exposure: true, packed: true };
    // SAFETY: the device of `gpu`, which outlives it; nothing was recorded.
    let made = unsafe {
        let memory = gpu.instance.get_physical_device_memory_properties(gpu.physical);
        Fsr3::new(&gpu.device, push, &memory, vk::PipelineCache::null(), shape)
    };
    first_frames_over();
    made.map(drop)
}

fn fails_on_purpose(where_: &str) -> bool {
    std::env::var_os("OLDWOLF_FSR_FAILS").is_some_and(|v| v == where_)
}

/// A file that stands while the driver meets FSR: while it makes the pipelines,
/// and from the first frame to the [`KNOWN`]th. A start that finds it ended in
/// a crash or stood still right there. It names the driver and our program:
/// another of either tries again.
fn first_frames_file() -> Option<&'static Path> {
    static FILE: OnceLock<Option<PathBuf>> = OnceLock::new();
    FILE.get_or_init(|| Some(super::pipeline::shader_cache_directory().ok()?.join("native").join("fsr-first-frames.txt")))
        .as_deref()
}

/// The card has shown one by then: the title does not go so far ahead of it.
const KNOWN: u32 = 10;

fn whose(gpu: &Gpu) -> String {
    let p = &gpu.properties;
    let ours = std::env::current_exe().and_then(std::fs::metadata).and_then(|m| m.modified()).ok()
        .and_then(|at| at.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |at| at.as_secs());
    format!("card={:x}:{:x} driver={:x} program={ours}", p.vendor_id, p.device_id, p.driver_version)
}

fn stands(file: &Path, whose: &str) -> bool {
    std::fs::read_to_string(file).is_ok_and(|text| text.trim() == whose)
}

fn first_frames_begin(gpu: &Gpu) {
    if let Some(file) = first_frames_file() {
        // Without it only the look at the next start is missing.
        let _ = std::fs::write(file, whose(gpu));
    }
}

/// Also for a start without FSR, so that the next one with it tries.
pub(crate) fn first_frames_over() {
    if let Some(file) = first_frames_file() {
        let _ = std::fs::remove_file(file);
    }
}

/// One frame to scale up, in a command list.
pub(super) struct Upscale {
    /// Goes before the upscaler and the images.
    views: Mutex<Vec<Views>>,
    upscaler: Arc<Upscaler>,
    frame: Frame,
    /// In the order of [`Dispatch::textures`].
    inputs: [Option<Ref<Resource>>; 6],
    pub(super) output: Ref<Resource>,
}

/// Views of the title's images, until the card is done with the list.
struct Views {
    gpu: Arc<Gpu>,
    views: Vec<vk::ImageView>,
    _images: Vec<Arc<Image>>,
}

impl Drop for Views {
    fn drop(&mut self) {
        for &view in &self.views {
            // SAFETY: made below on this device; the list is done.
            unsafe { self.gpu.device.destroy_image_view(view, None) };
        }
    }
}

impl Views {
    fn add(&mut self, resource: &Resource, usage: vk::ImageUsageFlags) -> Result<vk::ImageView> {
        let image = resource.try_image()?.context("no image")?;
        ensure!(image.usage.contains(usage), "a {:?} image of {:?}", image.format, image.usage);
        let depth = vk::ImageAspectFlags::DEPTH;
        let aspect = if image.aspect.contains(depth) { depth } else { image.aspect };
        let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1);
        // The bits of R9G9B9E5: see `Shape::packed`.
        let bits = usage == vk::ImageUsageFlags::STORAGE && image.format == vk::Format::E5B9G9R9_UFLOAT_PACK32;
        ensure!(!bits || image.alias_mutable, "no other view of a {:?} image", image.format);
        let mut only = vk::ImageViewUsageCreateInfo::default().usage(usage);
        let info = vk::ImageViewCreateInfo::default()
            .image(image.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(if bits { vk::Format::R32_UINT } else { image.format })
            .subresource_range(range)
            .push_next(&mut only);
        // SAFETY: a live image of this device, kept with the view.
        let view = unsafe { self.gpu.device.create_image_view(&info, None) }?;
        self.views.push(view);
        self._images.push(image);
        Ok(view)
    }
}

impl Upscale {
    /// The title's images it reads.
    pub(super) fn reads(&self) -> impl Iterator<Item = &Ref<Resource>> {
        self.inputs.iter().flatten()
    }

    fn pictures(&self, gpu: &Arc<Gpu>) -> Result<(Pictures, Views)> {
        let mut views = Views { gpu: gpu.clone(), views: Vec::new(), _images: Vec::new() };
        let mut of = |at: usize| {
            let input = self.inputs[at].as_ref();
            input.map(|input| views.add(input, vk::ImageUsageFlags::SAMPLED).with_context(|| format!("input {at}"))).transpose()
        };
        let [color, depth, motion, exposure, reactive, transparency] = [of(0)?, of(1)?, of(2)?, of(3)?, of(4)?, of(5)?];
        let output = views.add(&self.output, vk::ImageUsageFlags::STORAGE).context("output")?;
        let pictures = Pictures {
            color: color.context("no colour")?,
            depth: depth.context("no depth")?,
            motion: motion.context("no motion")?,
            exposure,
            reactive,
            transparency,
            output,
        };
        Ok((pictures, views))
    }

    /// Whether it was recorded; if not, the output stays as it was. `after`:
    /// see [`Fsr3::record`].
    ///
    /// # Safety
    /// `cmd` is open outside a render pass, and the images are in the general
    /// layout when it runs.
    pub(super) unsafe fn record(
        &self, gpu: &Arc<Gpu>, cmd: vk::CommandBuffer, after: &mut dyn FnMut(vk::CommandBuffer, &'static str),
    ) -> bool {
        let Some(made) = self.upscaler.made(gpu, &self.output) else { return false };
        let pictures = if (self.output.desc.format == PACKED) == made.packed {
            self.pictures(gpu)
        } else {
            Err(anyhow!("an output of format {}, not as the first", self.output.desc.format))
        };
        let (pictures, views) = match pictures {
            Ok(made) => made,
            Err(error) => {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| println!("oldwolf fsr | a frame was left out: {error:#}"));
                return false;
            }
        };
        // SAFETY: the caller's; the views live as long as the command.
        unsafe { made.fsr.record(cmd, &self.frame, &pictures, after) };
        self.views.lock().unwrap_or_else(PoisonError::into_inner).push(views);
        true
    }
}

static CONTEXTS: Mutex<BTreeMap<usize, Arc<Upscaler>>> = Mutex::new(BTreeMap::new());

fn context_of(context: *const usize) -> Option<Arc<Upscaler>> {
    // SAFETY: null, or where the title keeps the context.
    let context = unsafe { context.as_ref() }?;
    CONTEXTS.lock().unwrap_or_else(PoisonError::into_inner).get(context).cloned()
}

unsafe extern "C" fn create(context: *mut usize, description: *const Head, _memory: *const c_void) -> u32 {
    // SAFETY: a chain of the title's.
    let (Some(context), Some(head)) = (unsafe { context.as_mut() }, unsafe { description.as_ref() }) else {
        return PARAMETER;
    };
    if head.kind != CREATE {
        return UNKNOWN_TYPE;
    }
    // SAFETY: what it is, by its type.
    let new = unsafe { description.cast::<Create>().read_unaligned() };
    if new.flags & DEPTH_INVERTED == 0 || new.flags & NOT_MADE_FOR != 0 || [new.most_drawn, new.most_shown].concat().contains(&0) {
        title_look::fsr_failed(&format!("a context it is not made for: flags {:#x}", new.flags));
        return PARAMETER;
    }
    let shape = Shape {
        drawn: new.most_drawn,
        shown: new.most_shown,
        endless: new.flags & DEPTH_ENDLESS != 0,
        own_exposure: new.flags & OWN_EXPOSURE != 0,
        packed: false,
    };
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    *context = NEXT.fetch_add(1, Relaxed);
    let made = Arc::new(Upscaler { shape, made: OnceLock::new(), frames: AtomicU32::new(0) });
    CONTEXTS.lock().unwrap_or_else(PoisonError::into_inner).insert(*context, made);
    OK
}

/// The lists that use it keep it until the card is done with them.
unsafe extern "C" fn destroy(context: *mut usize, _memory: *const c_void) -> u32 {
    // SAFETY: null, or where the title keeps the context.
    let Some(context) = (unsafe { context.as_mut() }) else { return PARAMETER };
    let old = CONTEXTS.lock().unwrap_or_else(PoisonError::into_inner).remove(context);
    *context = 0;
    if old.as_ref().is_some_and(|old| (1..=KNOWN).contains(&old.frames.load(Relaxed))) {
        first_frames_over();
    }
    drop(old);
    OK
}

unsafe extern "C" fn configure(_context: *mut usize, _description: *const Head) -> u32 {
    OK
}

/// The Halton sequence.
fn halton(mut index: i32, base: i32) -> f32 {
    let (mut part, mut sum) = (1.0, 0.0);
    while index > 0 {
        part /= base as f32;
        sum += part * (index % base) as f32;
        index /= base;
    }
    sum
}

unsafe extern "C" fn query(_context: *mut usize, description: *const Head) -> u32 {
    #[repr(C)]
    struct Sizes {
        head: Head,
        shown: [u32; 2],
        quality: u32,
        out: [*mut u32; 2],
    }
    #[repr(C)]
    struct Two<A, B> {
        head: Head,
        a: [A; 2],
        out: [*mut B; 2],
    }
    #[repr(C)]
    struct One<A, B> {
        head: Head,
        a: A,
        out: *mut B,
    }
    // SAFETY: a description of the title's; each is read as its type says, and
    // written where it points to.
    unsafe {
        let Some(head) = description.as_ref() else { return PARAMETER };
        let put = |to: *mut f32, value: f32| {
            if let Some(to) = to.as_mut() {
                *to = value;
            }
        };
        let ratio = |quality: u32| [1.0f32, 1.5, 1.7, 2.0, 3.0].get(quality as usize).copied();
        match head.kind {
            RATIO => {
                let q = &*description.cast::<One<u32, f32>>();
                let Some(ratio) = ratio(q.a) else { return PARAMETER };
                put(q.out, ratio);
            }
            RENDER_SIZE => {
                let q = &*description.cast::<Sizes>();
                let Some(ratio) = ratio(q.quality) else { return PARAMETER };
                for (out, shown) in q.out.iter().zip(q.shown) {
                    if let Some(out) = out.as_mut() {
                        *out = (shown as f32 / ratio) as u32;
                    }
                }
            }
            JITTER_PHASES => {
                let q = &*description.cast::<One<[u32; 2], i32>>();
                if let Some(out) = q.out.as_mut() {
                    *out = jitter_phases(q.a[0], q.a[1]);
                }
            }
            JITTER => {
                let q = &*description.cast::<Two<i32, f32>>();
                let [index, phases] = q.a;
                let index = index.rem_euclid(phases.max(1)) + 1;
                put(q.out[0], halton(index, 2) - 0.5);
                put(q.out[1], halton(index, 3) - 0.5);
            }
            MEMORY => {
                // Used, and of that what others could share. The title adds
                // the first to what it says it uses.
                let q = &*description.cast::<One<*mut [u64; 2], u8>>();
                if let Some(out) = q.a.as_mut() {
                    *out = [0; 2];
                }
            }
            _ => return UNKNOWN_TYPE,
        }
    }
    OK
}

unsafe extern "C" fn dispatch(context: *mut usize, description: *const Head) -> u32 {
    // SAFETY: a chain of the title's.
    let (Some(upscaler), Some(head)) = (context_of(context), unsafe { description.as_ref() }) else {
        return PARAMETER;
    };
    if head.kind != DISPATCH {
        return UNKNOWN_TYPE;
    }
    // SAFETY: what it is, by its type; the title's own objects.
    let (d, list, output) = unsafe {
        let d = description.cast::<Dispatch>().read_unaligned();
        (d, Ref::<List>::borrow_raw(d.list), Ref::<Resource>::borrow_raw(d.textures[6].resource))
    };
    let (Some(list), Some(output)) = (list, output) else { return PARAMETER };
    let shape = upscaler.shape;
    let shown = if d.shown.contains(&0) { shape.shown } else { d.shown };
    let fits = |size: [u32; 2], most: [u32; 2]| size[0] <= most[0] && size[1] <= most[1];
    if d.drawn.contains(&0) || !fits(d.drawn, shape.drawn) || !fits(shown, shape.shown) {
        return PARAMETER;
    }
    let Some(made) = upscaler.made(&list.device.gpu, &output) else { return FAILED };
    let numbers = Numbers {
        jitter: d.jitter,
        motion_scale: d.motion_scale,
        drawn: d.drawn,
        shown,
        frame_ms: d.frame_ms,
        pre_exposure: d.pre_exposure,
        planes: d.planes,
        fov: d.fov,
        to_meters: d.to_meters,
        sharpness: (d.sharpen != 0).then_some(d.sharpness),
        reset: d.reset != 0,
    };
    // The first frame's numbers are not those of a running game.
    let frame = upscaler.frames.fetch_add(1, Relaxed);
    if frame == KNOWN {
        first_frames_over();
    }
    if matches!(frame, 0 | 60 | 61 | 600) {
        println!(
            "oldwolf fsr | frame {frame}: {numbers:?} flags {:#x}, formats {:?}",
            d.flags,
            d.textures.map(|t| t.description[1])
        );
    }
    // SAFETY: null, or an object of the title's.
    let inputs = std::array::from_fn(|n| unsafe { Ref::<Resource>::borrow_raw(d.textures[n].resource) });
    let mut state = list.state.lock().unwrap_or_else(PoisonError::into_inner);
    if state.closed {
        return PARAMETER;
    }
    let frame = made.fsr.next(&numbers);
    state.commands.push(Command::Upscale(Box::new(Upscale { views: Mutex::default(), upscaler: upscaler.clone(), frame, inputs, output })));
    OK
}

/// Whether the title may be told to use it on this card.
pub(crate) fn can(gpu: &Gpu) -> bool {
    core2::enabled() && gpu.push_descriptors.is_some()
}

pub(crate) fn module() -> HleModule {
    let export = |name, address| HleExport { name, address };
    HleModule {
        name: "oldwolf-upscaler",
        dlls: &["amd_fidelityfx_loader_xbox.dll"],
        exports: vec![
            export("ffxCreateContext", create as *const () as usize),
            export("ffxDestroyContext", destroy as *const () as usize),
            export("ffxConfigure", configure as *const () as usize),
            export("ffxQuery", query as *const () as usize),
            export("ffxDispatch", dispatch as *const () as usize),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A start that ended while the driver met FSR is known to the next one,
    /// until the driver or the program is another.
    #[test]
    fn a_start_that_ended_in_the_first_frames_is_known() {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("fsr-first-frames.txt");
        assert!(!stands(&file, "a card"));
        std::fs::write(&file, "a card\n").unwrap();
        assert!(stands(&file, "a card"));
        assert!(!stands(&file, "a card with a new driver"));
        std::fs::remove_file(&file).unwrap();
        assert!(!stands(&file, "a card"));
    }

    /// The small FSR of a start: a card that can have it must not be told no.
    #[test]
    fn rx580_fsr_is_tried_before_the_title_is_told() {
        if !core2::enabled() {
            return;
        }
        let device = crate::direct::record_bench::make_bench_device();
        let started = Instant::now();
        try_out(&device.gpu).unwrap();
        println!("tried in {} ms", started.elapsed().as_millis());
        let file = first_frames_file().unwrap();
        assert!(!file.exists(), "it came out well");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        first_frames_begin(&device.gpu);
        let why = try_out(&device.gpu).unwrap_err();
        assert!(format!("{why:#}").contains("first frames"), "{why:#}");
        first_frames_over();
        try_out(&device.gpu).unwrap();
    }

    /// Asks as the title does, with its layouts.
    #[test]
    fn upscale_answers_the_title() {
        let mut context = 0usize;
        // HDR, own exposure, inverted depth: the title's.
        let new = Create {
            head: Head { kind: CREATE, next: std::ptr::null() },
            flags: 1 | OWN_EXPOSURE | DEPTH_INVERTED,
            most_drawn: [1280, 720],
            most_shown: [1920, 1080],
            message: 0,
        };
        let ask = |words: &mut [u64]| unsafe { query(std::ptr::null_mut(), words.as_ptr().cast()) };
        unsafe {
            assert_eq!(create(&mut context, &new.head, std::ptr::null()), OK);
            assert!(context != 0 && context_of(&context).is_some());
            let wrong = Create { flags: 1, ..new };
            let mut other = 0usize;
            assert_eq!((create(&mut other, &wrong.head, std::ptr::null()), other), (PARAMETER, 0));
        }
        let (mut phases, mut jitter, mut memory) = (-1i32, [9f32; 2], [9u64; 2]);
        // The title divides by it.
        assert_eq!(ask(&mut [JITTER_PHASES, 0, 1280 | 1920 << 32, (&raw mut phases) as u64]), OK);
        assert_eq!(phases, 18);
        let [x, y] = jitter.each_mut().map(|v| std::ptr::from_mut(v) as u64);
        assert_eq!(ask(&mut [JITTER, 0, 1 | 18 << 32, x, y]), OK);
        assert!((jitter[0] + 0.25).abs() < 1e-6 && (jitter[1] - 1.0 / 6.0).abs() < 1e-6, "{jitter:?}");
        assert_eq!(ask(&mut [MEMORY, 0, (&raw mut memory) as u64, 0]), OK);
        assert_eq!(memory, [0; 2]);
        assert_eq!(ask(&mut [0x77, 0, 0, 0]), UNKNOWN_TYPE);
        unsafe { assert_eq!(destroy(&mut context, std::ptr::null()), OK) };
        assert_eq!(context, 0);
    }
}
