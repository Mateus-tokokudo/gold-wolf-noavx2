//! `OLDWOLF_TRACE_TABLE_IMAGE`: who writes the 3D images and typed light-list
//! buffers a consumer shader reads, and whether the consumer read one before
//! anything produced it.
//!
//! `OLDWOLF_TRACE_DESC_RACE=1`: detects `SAMPLED` / `TEXEL_SAMPLED` global
//! descriptor slot overwrites while a submitted, unfinished GPU batch uses
//! that slot (counts all, prints the first 32 plus bounded power-of-two
//! totals, no drains).
//!
//! Value of `OLDWOLF_TRACE_TABLE_IMAGE`: a comma list of 16-hex shader hash
//! prefixes (the consumers), or `1` for:
//! - shadow mask passes `5cf00dc39042edaf` / `0a5ecfee6b79e13b` and header
//!   writer `e76fe40f0f5d8729`,
//! - `7b2c3c1db2298f44` (`CS_ShadowTileBalanceRTCost`, `push[5]+13`),
//! - `6f225b641c5b0708` (`CS_TransmissionVolumetrics_Tiled_LocalLights`,
//!   `push[4]+6` and `push[4]+22`),
//! - `e7bdd8b081286a92` (pixel shader light-list reader).
//! Log only: it changes no binding, barrier, clear or result.
use std::collections::{HashMap, HashSet};
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use ash::vk::{self, Handle};

use crate::image::Image;

const DEFAULT: [&str; 6] = [
    "5cf00dc39042edaf",
    "0a5ecfee6b79e13b",
    "e76fe40f0f5d8729",
    "7b2c3c1db2298f44",
    "6f225b641c5b0708",
    "e7bdd8b081286a92",
];

fn watched_kind(image: &Image) -> bool {
    image.kind == vk::ImageType::TYPE_3D
        || (image.kind == vk::ImageType::TYPE_2D && image.format == vk::Format::R32_UINT)
}
const LINES: u64 = 4000;
const DESC_RACE_PRINT_LIMIT: u64 = 32;

fn consumers() -> Option<&'static [String]> {
    static LIST: OnceLock<Option<Vec<String>>> = OnceLock::new();
    LIST.get_or_init(|| {
        let raw = std::env::var("OLDWOLF_TRACE_TABLE_IMAGE").ok()?;
        let raw = raw.trim();
        if raw.is_empty() || raw == "0" {
            return None;
        }
        if raw == "1" {
            return Some(DEFAULT.iter().map(|s| (*s).to_owned()).collect());
        }
        let list: Vec<String> = raw
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| s.len() >= 8 && s.chars().all(|c| c.is_ascii_hexdigit()))
            .collect();
        (!list.is_empty()).then_some(list)
    })
    .as_deref()
}

pub(super) fn enabled() -> bool {
    consumers().is_some()
}

pub(super) fn desc_race_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_TRACE_DESC_RACE").is_some_and(|v| v == "1"))
}

static HAS_WATCHED: AtomicBool = AtomicBool::new(false);
static HAS_WATCHED_BUFFERS: AtomicBool = AtomicBool::new(false);

pub(super) fn has_watched() -> bool {
    HAS_WATCHED.load(Ordering::Relaxed)
}

pub(super) fn has_watched_buffers() -> bool {
    HAS_WATCHED_BUFFERS.load(Ordering::Relaxed)
}

/// Whether a hash in `shader` (`<hash>`, `vs=<hash>+ps=<hash>`) starts with
/// `prefix`. Asked once per dispatch.
fn shader_matches(shader: &str, prefix: &str) -> bool {
    let (name, prefix) = (shader.as_bytes(), prefix.as_bytes());
    name.windows(prefix.len()).enumerate().any(|(i, part)| {
        part[0].eq_ignore_ascii_case(&prefix[0])
            && (i == 0 || !name[i - 1].is_ascii_hexdigit())
            && part.eq_ignore_ascii_case(prefix)
    })
}

pub(super) fn is_consumer(shader: &str) -> bool {
    let Some(list) = consumers() else { return false };
    list.iter().any(|c| shader_matches(shader, c))
}

pub(super) fn matches_hash(shader: &str, prefix: &str) -> bool {
    shader_matches(shader, prefix)
}

#[derive(Default)]
struct Watched {
    /// image -> (last consumer state, writer lines logged)
    images: HashMap<u64, (&'static str, u64)>,
    /// image handle -> (last writer hash, frame)
    last_image_writer: HashMap<u64, (String, u64)>,
    /// watched buffer key (guest addr or vk::Buffer raw) -> writer lines logged
    buffers: HashMap<u64, u64>,
    /// buffer key -> (last writer hash, frame)
    last_buffer_writer: HashMap<u64, (String, u64)>,
    /// deduplicated slot report keys already printed
    slot_seen: HashSet<(String, String, u32, u64, u64, String)>,
    lines: u64,
}

fn watched() -> &'static Mutex<Watched> {
    static W: OnceLock<Mutex<Watched>> = OnceLock::new();
    W.get_or_init(|| Mutex::new(Watched::default()))
}

fn short(shader: &str) -> &str {
    shader.get(..16).unwrap_or(shader)
}

/// Called after `Images::prepare` for a native compute dispatch.
/// `read` / `written` are (image, placed) of the views; `cleared` and
/// `transitioned` are the images prepare cleared or moved out of UNDEFINED
/// without a clear in this dispatch.
pub(super) fn note(
    shader: &str,
    frame: u64,
    read: &[(Arc<Image>, bool)],
    written: &[(Arc<Image>, bool)],
    cleared: &[Arc<Image>],
    transitioned: &[Arc<Image>],
) {
    let Some(list) = consumers() else { return };
    let hash = short(shader);
    let consumer = list.iter().any(|c| shader_matches(shader, c));
    let mut w = watched().lock().unwrap_or_else(|e| e.into_inner());
    if consumer {
        for (image, placed) in read.iter().filter(|(i, _)| watched_kind(i)) {
            let raw = image.image.as_raw();
            let state = if transitioned.iter().any(|t| t.image == image.image) {
                "read-without-producer"
            } else if cleared.iter().any(|c| c.image == image.image) {
                "cleared-at-first-read"
            } else {
                "produced"
            };
            let last_writer = w
                .last_image_writer
                .get(&raw)
                .map_or_else(|| "none".to_owned(), |(wh, wf)| format!("{wh}@f{wf}"));
            let entry = w.images.entry(raw).or_insert(("", 0));
            HAS_WATCHED.store(true, Ordering::Relaxed);
            let changed = entry.0 != state;
            entry.0 = state;
            if changed && w.lines < LINES {
                w.lines += 1;
                eprintln!(
                    "oldwolf table image trace | consumer={hash} frame={frame} image={raw:#x} {:?} {}x{}x{} placed={placed} state={state} last_writer={last_writer}",
                    image.format, image.extent.width, image.extent.height, image.depth,
                );
            }
        }
    }
    for (image, placed) in written {
        let raw = image.image.as_raw();
        if w.last_image_writer.len() < 4096 || w.last_image_writer.contains_key(&raw) {
            w.last_image_writer.insert(raw, (hash.to_owned(), frame));
        }
        let Some(entry) = w.images.get_mut(&raw) else { continue };
        entry.1 += 1;
        let n = entry.1;
        if (n <= 32 || n.is_power_of_two()) && w.lines < LINES {
            w.lines += 1;
            eprintln!(
                "oldwolf table image trace | writer={hash} frame={frame} image={raw:#x} n={n} placed={placed}"
            );
        }
    }
}

/// Record a specific watched consumer's bound slot (image or typed buffer):
/// resource address, format, size, and last recorded writer.
#[allow(clippy::too_many_arguments)]
pub(super) fn note_slot_read(
    shader: &str,
    frame: u64,
    tag: &str,
    slot: u32,
    addr: u64,
    handle: u64,
    fmt: &str,
    size: &str,
    is_buffer: bool,
) {
    if !enabled() {
        return;
    }
    let hash = short(shader);
    let mut w = watched().lock().unwrap_or_else(|e| e.into_inner());
    let last_writer = if is_buffer {
        let key = if addr != 0 { addr } else { handle };
        if key != 0 {
            w.buffers.entry(key).or_insert(0);
            HAS_WATCHED_BUFFERS.store(true, Ordering::Relaxed);
        }
        w.last_buffer_writer
            .get(&key)
            .map_or_else(|| "none".to_owned(), |(wh, wf)| format!("{wh}@f{wf}"))
    } else {
        if handle != 0 {
            w.images.entry(handle).or_insert(("", 0));
            HAS_WATCHED.store(true, Ordering::Relaxed);
        }
        w.last_image_writer
            .get(&handle)
            .map_or_else(|| "none".to_owned(), |(wh, wf)| format!("{wh}@f{wf}"))
    };
    let key = (
        hash.to_owned(),
        tag.to_owned(),
        slot,
        addr,
        handle,
        last_writer.clone(),
    );
    if w.slot_seen.len() < 512 && w.slot_seen.insert(key) && w.lines < LINES {
        w.lines += 1;
        eprintln!(
            "oldwolf table image trace | slot consumer={hash} frame={frame} tag={tag} slot={slot} addr={addr:#x} handle={handle:#x} fmt={fmt} size={size} last_writer={last_writer}"
        );
    }
}

/// Record a compute dispatch writing to a buffer (tracks last writer for any
/// watched light-list / typed buffer).
pub(super) fn note_buffer_write(shader: &str, frame: u64, addr: u64, handle: u64, size: u64) {
    if !has_watched_buffers() {
        return;
    }
    let hash = short(shader);
    let mut w = watched().lock().unwrap_or_else(|e| e.into_inner());
    let key = if addr != 0 { addr } else { handle };
    if key == 0 || !w.buffers.contains_key(&key) {
        return;
    }
    w.last_buffer_writer.insert(key, (hash.to_owned(), frame));
    let n = {
        let entry = w.buffers.entry(key).or_insert(0);
        *entry += 1;
        *entry
    };
    if (n <= 32 || n.is_power_of_two()) && w.lines < LINES {
        w.lines += 1;
        eprintln!(
            "oldwolf table image trace | buf_writer={hash} frame={frame} addr={addr:#x} buf={handle:#x} bytes={size} n={n}"
        );
    }
}

/// Queued slot use of one recorded dispatch or render pass, activated when its
/// batch is submitted (`Images::publish_layout_state`).
pub(super) struct PendingBatchUse {
    shader: String,
    slots: Vec<u32>,
}

impl PendingBatchUse {
    pub(super) fn new(shader: &str, slots: Vec<u32>) -> Self {
        Self { shader: short(shader).to_owned(), slots }
    }
}

/// RAII token attached to a submitted batch's retired list (`Keep::DescRace`).
/// Dropping it removes the batch's slots from the active in-flight map once
/// the GPU fence completes.
pub(super) struct ActiveBatchUse {
    batch: u64,
    slots: Vec<u32>,
}

impl Drop for ActiveBatchUse {
    fn drop(&mut self) {
        if self.slots.is_empty() {
            return;
        }
        let mut st = desc_race().lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &self.slots {
            if let Some(uses) = st.active.get_mut(&slot) {
                uses.retain(|(b, _)| *b != self.batch);
                if uses.is_empty() {
                    st.active.remove(&slot);
                }
            }
        }
    }
}

#[derive(Default)]
struct DescRaceState {
    /// global slot -> active submitted, unfinished (batch_id, shader) list
    active: HashMap<u32, Vec<(u64, String)>>,
    total: u64,
    printed: u64,
}

static NEXT_DESC_BATCH: AtomicU64 = AtomicU64::new(1);

fn desc_race() -> &'static Mutex<DescRaceState> {
    static STATE: OnceLock<Mutex<DescRaceState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(DescRaceState::default()))
}

pub(super) fn activate_batch_use(pending: PendingBatchUse) -> Option<ActiveBatchUse> {
    if pending.slots.is_empty() {
        return None;
    }
    let batch = NEXT_DESC_BATCH.fetch_add(1, Ordering::Relaxed);
    let mut st = desc_race().lock().unwrap_or_else(|e| e.into_inner());
    for &slot in &pending.slots {
        let list = st.active.entry(slot).or_default();
        if list.len() < 16 {
            list.push((batch, pending.shader.clone()));
        }
    }
    Some(ActiveBatchUse { batch, slots: pending.slots })
}

fn check_desc_race_in(
    st: &mut DescRaceState,
    slot: u32,
    binding: &'static str,
    old_res: &str,
    new_res: &str,
    writer: &'static str,
) -> Option<String> {
    let uses = st.active.get(&slot)?;
    let (batch, shader) = uses.first()?;
    st.total += 1;
    let n = st.total;
    if st.printed < DESC_RACE_PRINT_LIMIT {
        st.printed += 1;
        return Some(format!(
            "oldwolf desc race | n={n} slot={slot} binding={binding} batch={batch} shader={shader} writer={writer} old={old_res} new={new_res}"
        ));
    }
    if n.is_power_of_two() && n <= (1 << 24) {
        return Some(format!(
            "oldwolf desc race | total={n} slot={slot} binding={binding} batch={batch} shader={shader} writer={writer} old={old_res} new={new_res}"
        ));
    }
    None
}

/// Called when a `SAMPLED` or `TEXEL_SAMPLED` descriptor slot gets a different
/// view. Counts all races against submitted, unfinished batches and prints the
/// first 32 (plus bounded power-of-two totals).
pub(super) fn note_desc_overwrite(
    slot: u32,
    binding: &'static str,
    old_res: &str,
    new_res: &str,
    writer: &'static str,
) {
    if !desc_race_enabled() {
        return;
    }
    let line = {
        let mut st = desc_race().lock().unwrap_or_else(|e| e.into_inner());
        check_desc_race_in(&mut st, slot, binding, old_res, new_res, writer)
    };
    if let Some(line) = line {
        eprintln!("{line}");
    }
}

use std::sync::Arc;

/// One sampled copy of a consumer's 3D R32_UINT table, read back once the
/// GPU is done with it (8 frames later).
struct Pending {
    frame: u64,
    hash: String,
    image: Arc<Image>,
    buffer: crate::memory::Buffer,
}

#[derive(Default)]
struct Copies {
    pending: Vec<Pending>,
    made: u64,
}

fn copies() -> &'static Mutex<Copies> {
    static C: OnceLock<Mutex<Copies>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(Copies::default()))
}

/// Log only: copy the 3D R32_UINT tables a consumer reads (first 16 dispatches,
/// then one every 120 frames, 400 at most) into a host buffer before the
/// dispatch, and print header/mask statistics once the copy has retired:
/// `oldwolf table image trace | copy consumer=<hash> frame=<f> image=<handle> tiles=<n>
/// empty=<-1 headers> lo_gt_hi=<n> hi_out_of_range=<n> max_hi=<n> first_bad=<x,y,header>
/// max_words=<n> max_lights=<n> avg_lights=<n>`.
/// A header is `lo | hi << 16` (word indices, masks at z = word + 1), so
/// hi must stay below depth - 1.
///
/// SAFETY: `cmd` is open outside a render pass; the images are in GENERAL.
pub(super) unsafe fn copy_tables(
    gpu: &Arc<crate::gpu::Gpu>,
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    shader: &str,
    frame: u64,
    read: &[(Arc<Image>, bool)],
) {
    let Some(list) = consumers() else { return };
    let hash = short(shader);
    if !list.iter().any(|c| shader_matches(shader, c)) {
        return;
    }
    let mut c = copies().lock().unwrap_or_else(|e| e.into_inner());
    report(&mut c, frame);
    for (image, _) in read {
        let plane_only = image.kind == vk::ImageType::TYPE_2D;
        if image.format != vk::Format::R32_UINT
            || !(plane_only || (image.kind == vk::ImageType::TYPE_3D && image.depth >= 2))
        {
            continue;
        }
        if !(c.made < 16 || (frame % 120 == 0 && c.made < 400)) {
            continue;
        }
        if c.pending.iter().any(|p| p.frame == frame && p.image.image == image.image) {
            continue;
        }
        let (w, h, depth) = (image.extent.width, image.extent.height, if plane_only { 1 } else { image.depth });
        let bytes = u64::from(w) * u64::from(h) * u64::from(depth) * 4;
        let Ok(buffer) = crate::memory::Buffer::new(gpu, bytes, crate::memory::Placement::Mapped) else { continue };
        let before = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before)) };
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D { width: w, height: h, depth });
        unsafe { d.cmd_copy_image_to_buffer(cmd, image.image, vk::ImageLayout::GENERAL, buffer.handle, &[region]) };
        let after = [
            vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ),
            vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER),
        ];
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after)) };
        c.made += 1;
        c.pending.push(Pending { frame, hash: hash.to_owned(), image: image.clone(), buffer });
    }
}

fn report(c: &mut Copies, frame: u64) {
    let (ready, rest): (Vec<Pending>, Vec<Pending>) =
        std::mem::take(&mut c.pending).into_iter().partition(|p| frame >= p.frame + 8);
    c.pending = rest;
    for p in ready {
        let Some(ptr) = p.buffer.mapping() else { continue };
        let plane_only = p.image.kind == vk::ImageType::TYPE_2D;
        let (w, h) = (p.image.extent.width as usize, p.image.extent.height as usize);
        let depth = if plane_only { 1 } else { p.image.depth as usize };
        let plane = w * h;
        let words = unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u32>(), plane * depth) };
        let line = if plane_only { plane_stats(words, w, h) } else { stats(words, w, plane, depth) };
        eprintln!(
            "oldwolf table image trace | copy consumer={} frame={} image={:#x} {line}",
            p.hash,
            p.frame,
            p.image.image.as_raw(),
        );
    }
}

/// A 2D R32_UINT table: `plane=WxH nonzero=<n> all_ones=<n> or=<bits> max_pop=<n> first_nonzero=<x,y,v>`.
fn plane_stats(words: &[u32], w: usize, h: usize) -> String {
    let (mut nonzero, mut ones, mut or, mut max_pop) = (0u64, 0u64, 0u32, 0u32);
    let mut first = None;
    for (i, &v) in words.iter().enumerate() {
        if v == 0 {
            continue;
        }
        nonzero += 1;
        ones += u64::from(v == u32::MAX);
        or |= v;
        max_pop = max_pop.max(v.count_ones());
        first.get_or_insert((i % w, i / w, v));
    }
    let first = first.map_or("none".to_owned(), |(x, y, v)| format!("{x},{y},{v:#x}"));
    format!("plane={w}x{h} nonzero={nonzero} all_ones={ones} or={or:#x} max_pop={max_pop} first_nonzero={first}")
}

fn stats(words: &[u32], w: usize, plane: usize, depth: usize) -> String {
    let (mut empty, mut lo_gt_hi, mut out, mut max_hi, mut max_words, mut max_lights, mut total) =
        (0u64, 0u64, 0u64, 0u32, 0u32, 0u32, 0u64);
    let mut first_bad = None;
    let mut lit = 0u64;
    for t in 0..plane {
        let header = words[t];
        if header == u32::MAX {
            empty += 1;
            continue;
        }
        let (lo, hi) = (header & 0xFFFF, header >> 16);
        if lo > hi {
            lo_gt_hi += 1;
            continue;
        }
        if hi as usize + 2 > depth {
            out += 1;
            max_hi = max_hi.max(hi);
            first_bad.get_or_insert((t % w, t / w, header));
            continue;
        }
        max_words = max_words.max(hi - lo + 1);
        let lights: u32 = (lo..=hi).map(|word| words[(word as usize + 1) * plane + t].count_ones()).sum();
        max_lights = max_lights.max(lights);
        total += u64::from(lights);
        lit += 1;
    }
    let bad = first_bad.map_or("none".to_owned(), |(x, y, hd)| format!("{x},{y},{hd:#x}"));
    format!(
        "tiles={plane} empty={empty} lo_gt_hi={lo_gt_hi} hi_out_of_range={out} max_hi={max_hi} first_bad={bad} max_words={max_words} max_lights={max_lights} avg_lights={}",
        if lit == 0 { 0 } else { total / lit },
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn table_stats_flags_out_of_range_headers() {
        // 2x1 tiles, depth 4: tile 0 lo=0 hi=1 with 3 + 1 lights, tile 1 hi=5 (out of range).
        let (w, plane, depth) = (2usize, 2usize, 4usize);
        let mut words = vec![0u32; plane * depth];
        words[0] = 1 << 16;
        words[1] = 5 << 16;
        words[plane] = 0b111;
        words[2 * plane] = 0b1;
        let line = super::stats(&words, w, plane, depth);
        assert!(line.contains("hi_out_of_range=1"), "{line}");
        assert!(line.contains("first_bad=1,0,0x50000"), "{line}");
        assert!(line.contains("max_lights=4"), "{line}");
        assert!(line.contains("max_words=2"), "{line}");
    }

    #[test]
    fn plane_stats_counts_nonzero_tiles() {
        let words = [0u32, 0b101, 0, u32::MAX, 0, 0];
        let line = super::plane_stats(&words, 3, 2);
        assert!(line.contains("plane=3x2 nonzero=2 all_ones=1"), "{line}");
        assert!(line.contains("first_nonzero=1,0,0x5"), "{line}");
        assert!(line.contains("max_pop=32"), "{line}");
    }

    #[test]
    fn default_consumers_cover_shadow_water_and_ps() {
        for key in ["7b2c3c1db2298f44", "6f225b641c5b0708", "e7bdd8b081286a92"] {
            assert!(super::DEFAULT.contains(&key), "missing {key}");
            assert!(super::shader_matches(&format!("vs=deadbeef12345678+ps={key}00112233"), key));
            assert!(super::shader_matches(&key.to_ascii_uppercase(), key));
            // Inside a hash, cut short, or of another program.
            assert!(!super::shader_matches(&format!("0{key}"), key));
            assert!(!super::shader_matches(&key[..15], key));
            assert!(!super::shader_matches("vs=deadbeef12345678+ps=0011223344556677", key));
        }
    }

    #[test]
    fn desc_race_tracks_active_batches_and_bounds_output() {
        let mut st = super::DescRaceState::default();
        st.active.insert(42, vec![(7, "7b2c3c1db2298f44".to_owned())]);
        let mut printed = 0u64;
        for i in 0..70u64 {
            let line = super::check_desc_race_in(
                &mut st,
                42,
                "sampled",
                "img=0x10",
                &format!("img={:#x}", 0x20 + i),
                "sync_record",
            );
            if i < 32 {
                let text = line.expect("first 32 must print");
                assert!(text.contains("slot=42 binding=sampled batch=7 shader=7b2c3c1db2298f44 writer=sync_record"), "{text}");
                printed += 1;
            } else if i + 1 == 64 {
                let text = line.expect("power-of-two summary must print");
                assert!(text.contains("total=64"), "{text}");
            } else {
                assert!(line.is_none(), "unexpected line at i={i}: {line:?}");
            }
        }
        assert_eq!(printed, 32);
        assert_eq!(st.total, 70);
        // Once removed (retired), further overwrites do not fire.
        st.active.remove(&42);
        assert!(super::check_desc_race_in(&mut st, 42, "sampled", "img=0x1", "img=0x2", "put_entry").is_none());
    }

    #[test]
    fn active_batch_use_drop_clears_slot() {
        let pending = super::PendingBatchUse::new("6f225b641c5b0708abcdef", vec![900_001]);
        let token = super::activate_batch_use(pending).expect("token");
        {
            let st = super::desc_race().lock().unwrap();
            assert!(st.active.contains_key(&900_001));
        }
        drop(token);
        let st = super::desc_race().lock().unwrap();
        assert!(!st.active.contains_key(&900_001));
    }
}
