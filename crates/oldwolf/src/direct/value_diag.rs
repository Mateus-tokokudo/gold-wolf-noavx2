//! What chosen compute programs read and wrote, as raw images on disk
//! (`OLDWOLF_VALUE_DIAG=<hash>[,<hash>...]` + live `VALUE_DIAG`).
//!
//! Off without the variable. Each new number of `VALUE_DIAG` takes the next
//! dispatches of each listed program, `PER_PROGRAM` at most, and copies all mips
//! of its images: `value-<number>.txt` names them, `value-<number>-<n>.raw`
//! holds the texels, both next to the live file. For an offline look at NaN,
//! infinity and wrong numbers.
//!
//! Two names stand for pictures instead of programs: `present-planes`, what goes
//! to the screen (the scene, then the interface), and `full-image-copy`, the
//! source of a screen-sized 10-bit image copy (the title's finished scene).

use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;

use crate::{gpu::Gpu, image::Image, memory::{Buffer, Placement}};

const PER_PROGRAM: u32 = 2;
const IMAGE_MAX: u64 = 34 << 20;
const ASK_MAX: u64 = 400 << 20;
const SENTINEL: u32 = 0x55AA_55AA;

fn keys() -> &'static [String] {
    static KEYS: OnceLock<Vec<String>> = OnceLock::new();
    KEYS.get_or_init(|| {
        std::env::var("OLDWOLF_VALUE_DIAG")
            .unwrap_or_default()
            .split(',')
            .map(|k| k.trim().to_ascii_lowercase())
            .filter(|k| k.len() >= 8)
            .collect()
    })
}

#[derive(Default)]
struct Asked {
    number: i64,
    bytes: u64,
    taken: std::collections::HashMap<String, u32>,
    images: u32,
}

struct Waiting {
    number: i64,
    name: String,
    line: String,
    host: Buffer,
    bytes: usize,
    _image: Arc<Image>,
}

static ASKED: Mutex<Option<Asked>> = Mutex::new(None);
static WAITING: Mutex<Vec<Waiting>> = Mutex::new(Vec::new());

/// Whether the setting names this program.
pub(super) fn listed(program: &str) -> bool {
    keys().iter().any(|k| program.starts_with(k.as_str()))
}

/// Whether this dispatch is one of those asked for.
pub(crate) fn wants(program: &str) -> bool {
    if keys().is_empty() {
        return false;
    }
    let number = crate::live::int(crate::live::Id::ValueDiag);
    if number == 0 || !keys().iter().any(|k| program.starts_with(k.as_str())) {
        return false;
    }
    let mut asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
    let asked = asked.get_or_insert_default();
    if asked.number != number {
        *asked = Asked { number, ..Default::default() };
    }
    let taken = asked.taken.entry(program.to_owned()).or_default();
    *taken += 1;
    *taken <= PER_PROGRAM
}

fn texel_bytes(format: vk::Format) -> Option<u64> {
    super::graphics::native::color_format_bpp(format).map(|b| b as u64)
}

pub(crate) unsafe fn record(
    gpu: &Arc<Gpu>,
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    program: &str,
    frame: u64,
    images: Vec<(bool, Arc<Image>)>,
) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let barrier = |from: (S, A), to: (S, A)| unsafe {
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(from.0)
            .src_access_mask(from.1)
            .dst_stage_mask(to.0)
            .dst_access_mask(to.1)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
    };
    barrier((S::ALL_COMMANDS, A::MEMORY_WRITE), (S::COPY, A::TRANSFER_READ | A::TRANSFER_WRITE));
    let mut waiting = Vec::new();
    for (written, image) in images {
        let depth = u64::from(image.depth.max(1));
        let way = if written { "wrote" } else { "read" };
        let head = format!(
            "{} {way} {:?} {}x{}x{} levels={} layers={} frame={frame}",
            &program[..program.len().min(16)], image.format, image.extent.width, image.extent.height, depth, image.levels, image.layers,
        );
        let mut asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
        let Some(asked) = asked.as_mut() else { return };
        // A depth image gives its depth part: 4 bytes a texel, 2 for D16.
        let depth_part = image.aspect.contains(vk::ImageAspectFlags::DEPTH);
        let aspect = if depth_part { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        let texel = if depth_part {
            Some(if matches!(image.format, vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT) { 2 } else { 4 })
        } else {
            texel_bytes(image.format)
        };
        // Every level, one behind the other.
        let mut size = 0;
        let regions: Vec<vk::BufferImageCopy> = (0..image.levels.max(1))
            .map(|level| {
                let side = |full: u32| (full >> level).max(1);
                let (w, h, z) = (side(image.extent.width), side(image.extent.height), side(depth as u32));
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(size)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).mip_level(level).layer_count(1))
                    .image_extent(vk::Extent3D { width: w, height: h, depth: z });
                size = (size + texel.unwrap_or(0) * u64::from(w) * u64::from(h) * u64::from(z)).next_multiple_of(16);
                region
            })
            .collect();
        let bytes = texel
            .filter(|_| image.samples == vk::SampleCountFlags::TYPE_1 && image.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC))
            .map(|_| size)
            .filter(|&b| b <= IMAGE_MAX && asked.bytes + b <= ASK_MAX);
        let Some((bytes, host)) = bytes.and_then(|b| Some((b, Buffer::new(gpu, b.next_multiple_of(16) + 16, Placement::Mapped).ok()?))) else {
            eprintln!("oldwolf value diag | {} not taken: {head}", asked.number);
            continue;
        };
        let Some(mapped) = host.mapping() else { continue };
        let end = bytes.next_multiple_of(16);
        unsafe { mapped.as_ptr().cast::<u8>().add(end as usize).cast::<u32>().write_volatile(0) };
        asked.bytes += bytes;
        let name = format!("value-{}-{}", asked.number, asked.images);
        asked.images += 1;
        unsafe { d.cmd_copy_image_to_buffer(cmd, image.image, vk::ImageLayout::GENERAL, host.handle, &regions) };
        waiting.push((end, Waiting { number: asked.number, line: format!("{name} {head}"), name, host, bytes: bytes as usize, _image: image.clone() }));
    }
    barrier((S::COPY, A::TRANSFER_WRITE), (S::ALL_TRANSFER, A::TRANSFER_WRITE));
    for (end, w) in &waiting {
        unsafe { d.cmd_fill_buffer(cmd, w.host.handle, *end, 4, SENTINEL) };
    }
    barrier((S::ALL_TRANSFER, A::TRANSFER_READ | A::TRANSFER_WRITE), (S::ALL_COMMANDS | S::HOST, A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ));
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).extend(waiting.into_iter().map(|(_, w)| w));
}

/// Writes what the card has finished. Called with the other recorders' logs.
pub(super) fn flush() {
    if keys().is_empty() {
        return;
    }
    let done: Vec<Waiting> = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        waiting
            .extract_if(.., |w| {
                w.host.mapping().is_some_and(|p| unsafe {
                    p.as_ptr().cast::<u8>().add(w.bytes.next_multiple_of(16)).cast::<u32>().read_volatile() == SENTINEL
                })
            })
            .collect()
    };
    if done.is_empty() {
        return;
    }
    std::thread::spawn(move || {
        use std::io::Write;
        let folder = crate::live::live_file_path().and_then(|p| p.parent().map(std::path::Path::to_path_buf)).unwrap_or_default();
        for w in done {
            let Some(p) = w.host.mapping() else { continue };
            let texels = unsafe { std::slice::from_raw_parts(p.as_ptr().cast::<u8>().cast_const(), w.bytes) };
            let list = std::fs::OpenOptions::new().create(true).append(true).open(folder.join(format!("value-{}.txt", w.number)));
            let result = std::fs::write(folder.join(format!("{}.raw", w.name)), texels).and_then(|()| writeln!(list?, "{}", w.line));
            if let Err(e) = result {
                eprintln!("oldwolf value diag | {}: {e}", w.name);
            }
        }
    });
}
