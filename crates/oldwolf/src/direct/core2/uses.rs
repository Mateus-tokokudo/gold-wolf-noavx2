//! What every job of a dumped frame reads and writes (`FRAME_USES`).
//!
//! The dump of [`world_profile`] says how long a job took. This says, in
//! `oldwolf-frame-uses-N.tsv` next to it, which memory and which images the
//! job may touch, so that somebody can work out which jobs need not wait for
//! each other. Rows of one segment are in the order they were recorded, and
//! `batch` is the same number as in the dump.
//!
//! `i<image>.<first mip>+<mips>.<first layer>+<layers>` is an image,
//! `b<address>+<bytes>` title memory. A texture made from title memory has
//! both. `indexed` holds what a program may pick by an index of its own: more
//! than it uses. Flags: `heap` it reaches the whole descriptor heap, `raw` it
//! follows addresses, `queue` the title sent it on a compute queue.
//!
//! [`world_profile`]: super::super::world_profile

use std::{
    collections::HashMap,
    fmt::Write,
    ops::Range,
};

use ash::vk::{self, Handle};

use super::super::{
    Command, Device, Resource, Written,
    descriptors::{self, Slot},
    world_profile,
};

/// What a program does with what it is given.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::direct) struct Effects {
    pub(in crate::direct) buffers: bool,
    pub(in crate::direct) images: bool,
    pub(in crate::direct) heap: bool,
    pub(in crate::direct) raw: bool,
}

pub(in crate::direct) const HEAD: &str = "batch\tcommand\tlane\tkind\tname\tflags\twrites\treads\tindexed\thomes\n";

fn image(out: &mut String, image: vk::Image, range: vk::ImageSubresourceRange) {
    let _ = write!(
        out,
        "i{:x}.{}+{}.{}+{} ",
        image.as_raw(),
        range.base_mip_level,
        // "The rest" is not a number anybody wants to read.
        range.level_count.min(99),
        range.base_array_layer,
        range.layer_count.min(9999),
    );
}

fn memory(out: &mut String, range: Range<u64>) {
    if range.start != 0 && !range.is_empty() {
        let _ = write!(out, "b{:x}+{:x} ", range.start, range.end - range.start);
    }
}

fn memory_home_tag(address: u64, size: u64, ring_ok: bool) -> &'static str {
    if ring_ok && size > 0 && size <= u64::from(u32::MAX) && super::super::ring::has(address, size as u32) {
        return "ring";
    }
    let hot = crate::guest::core_memory::hot::page_home(address);
    if hot != "sys" {
        return hot;
    }
    if crate::copy_backing::overlaps_live_copy(address, size) {
        return "copy";
    }
    "sys"
}

fn buffer_home(out: &mut String, kind: &str, range: Range<u64>, ring_ok: bool) {
    if range.start != 0 && !range.is_empty() {
        let size = range.end - range.start;
        let home = memory_home_tag(range.start, size, ring_ok);
        let _ = write!(out, "b{:x}+{:x}={kind}:{home} ", range.start, size);
    }
}

fn image_home_fields(
    out: &mut String,
    handle: vk::Image,
    local: bool,
    rests: bool,
    general: bool,
    init: bool,
    alias_mutable: bool,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
) {
    let _ = write!(
        out,
        "i{:x}={},{},{},{},{},fmt{},use{:x} ",
        handle.as_raw(),
        if local { "local" } else { "sys" },
        if rests { "rest" } else { "wake" },
        if general { "gen" } else { "pre" },
        if init { "init" } else { "new" },
        if alias_mutable { "mut" } else { "fix" },
        format.as_raw(),
        usage.as_raw(),
    );
}

fn image_home(out: &mut String, held: &crate::image::Image) {
    image_home_fields(
        out,
        held.image,
        held.is_device_local(),
        held.rests(),
        held.is_in_general(),
        held.is_initialized(),
        held.alias_mutable,
        held.format,
        held.usage,
    );
}

fn resource(out: &mut String, homes: &mut String, resource: &Resource) {
    match resource.image() {
        Some(held) => {
            image(out, held.image, whole());
            image_home(homes, &held);
        }
        None => out.push_str("i? "),
    }
}

fn whole() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().level_count(vk::REMAINING_MIP_LEVELS).layer_count(vk::REMAINING_ARRAY_LAYERS)
}

/// A descriptor: whether shaders may write through it, whether to an image,
/// what it names, and its memory home/state summary for the `homes` column.
type Named = (bool, bool, String, String);

fn named(device: &Device, at: u64) -> Named {
    let mut text = String::new();
    let mut home = String::new();
    match descriptors::slot_at(device, at) {
        Some(Slot::Constant { address, size }) => {
            let range = address..address + u64::from(size);
            memory(&mut text, range.clone());
            buffer_home(&mut home, "cbv", range, true);
        }
        Some(Slot::Plain { address, size, .. }) => {
            let range = address..address + u64::from(size);
            memory(&mut text, range.clone());
            buffer_home(&mut home, "plain", range, false);
        }
        Some(Slot::Buffer(view)) => {
            let writable = view.may_be_written();
            if let Some(address) = view.guest_address() {
                let range = address..address.saturating_add(view.byte_len());
                memory(&mut text, range.clone());
                buffer_home(&mut home, if writable { "uav" } else { "buf" }, range, false);
            }
            return (writable, false, text, home);
        }
        Some(Slot::Image(view)) => {
            if let Some(range) = view.placed.as_ref().and_then(|texture| texture.guest_range()) {
                memory(&mut text, range.clone());
                buffer_home(&mut home, "texmem", range, false);
            }
            if let Some(held) = view.resident_image() {
                image(&mut text, held.image, view.range());
                image_home(&mut home, &held);
            }
            return (view.writable, true, text, home);
        }
        Some(Slot::Address { address }) => {
            let _ = write!(text, "a{address:x} ");
            if address != 0 {
                let h = memory_home_tag(address, 4, false);
                let _ = write!(home, "a{address:x}=addr:{h} ");
            }
        }
        Some(Slot::Sampler(_) | Slot::Null) | None => {}
    }
    (false, false, text, home)
}

/// The rows of a segment, for the dump.
pub(super) fn rows(device: &Device, number: u64, lane: usize, queue: bool, commands: &[&Command]) -> String {
    let mut out = String::new();
    let mut seen: HashMap<u64, Named> = HashMap::new();
    let mut before = String::new();
    for (at, &command) in commands.iter().enumerate() {
        let (mut writes, mut reads, mut indexed, mut homes) =
            (String::new(), String::new(), String::new(), String::new());
        let mut effects = Effects::default();
        let mut name = String::new();
        let mut slot = |at: u64, effects: Effects, reads: &mut String, writes: &mut String, homes: Option<&mut String>| {
            let (writable, picture, text, home) = seen.entry(at).or_insert_with(|| named(device, at));
            reads.push_str(text);
            if *writable && if *picture { effects.images } else { effects.buffers } {
                writes.push_str(text);
            }
            if let Some(homes) = homes {
                homes.push_str(home);
            }
        };
        let kind = match command {
            Command::NativeDispatch(dispatch) => {
                effects = dispatch.effects();
                name.push_str(dispatch.shader_name());
                dispatch.visit_uses(|range, write| {
                    memory(if write { &mut writes } else { &mut reads }, range.clone());
                    buffer_home(&mut homes, if write { "wmem" } else { "rmem" }, range, false);
                });
                for &at in dispatch.static_sync_handles() {
                    slot(at, effects, &mut reads, &mut writes, Some(&mut homes));
                }
                for at in dispatch.dynamic_sync_handles().iter() {
                    slot(at, effects, &mut indexed, &mut writes, None);
                }
                "dispatch"
            }
            Command::NativeDraw(draw) => {
                effects = draw.effects();
                name.push_str(draw.shader_name());
                for target in draw.targets() {
                    let text = if target.read_only != 0 { &mut reads } else { &mut writes };
                    image(text, target.image().image, target.range);
                    image_home(&mut homes, target.image());
                }
                draw.visit_guest_reads(|range| match range {
                    Some(range) => {
                        memory(&mut reads, range.clone());
                        buffer_home(&mut homes, "vbuf", range, false);
                    }
                    None => reads.push_str("b? "),
                });
                draw.visit_uses(|range, write| {
                    memory(if write { &mut writes } else { &mut reads }, range.clone());
                    buffer_home(&mut homes, if write { "wmem" } else { "rmem" }, range, false);
                });
                for &at in draw.static_sync_handles() {
                    slot(at, effects, &mut reads, &mut writes, Some(&mut homes));
                }
                for at in draw.dynamic_sync_handles().iter() {
                    slot(at, effects, &mut indexed, &mut writes, None);
                }
                "draw"
            }
            Command::PipelineSync(scope) => {
                let _ = write!(name, "{:?}/{:?} full={}", scope.src_stage, scope.dst_stage, scope.full);
                "barrier"
            }
            Command::Copy(copy) => {
                let place = |of: &Resource, offset: u64| {
                    of.guest_address().map_or(0..0, |base| base + offset..base + offset + copy.size)
                };
                let src = place(&copy.src, copy.src_offset);
                let dst = place(&copy.dst, copy.dst_offset);
                memory(&mut reads, src.clone());
                memory(&mut writes, dst.clone());
                buffer_home(&mut homes, "csrc", src, false);
                buffer_home(&mut homes, "cdst", dst, false);
                "copy"
            }
            Command::ImageCopy(copy) => {
                resource(&mut reads, &mut homes, &copy.src);
                resource(&mut writes, &mut homes, &copy.dst);
                "image copy"
            }
            Command::TextureTransfer(transfer) => {
                let (from, to) = if transfer.upload { (&mut reads, &mut writes) } else { (&mut writes, &mut reads) };
                let range = transfer.guest_buffer_range().unwrap_or_default();
                memory(from, range.clone());
                buffer_home(&mut homes, if transfer.upload { "tsrc" } else { "tdst" }, range, false);
                resource(to, &mut homes, &transfer.image);
                "transfer"
            }
            Command::Clear { target, .. } | Command::ClearDepth { target, .. } => {
                image(&mut writes, target.image().image, target.range);
                image_home(&mut homes, target.image());
                "clear"
            }
            Command::Write { address, value, bytes, .. } => {
                let range = *address..*address + *bytes as u64;
                memory(&mut writes, range.clone());
                buffer_home(&mut homes, "wmem", range, false);
                match value {
                    Written::Value(value) => {
                        let _ = write!(name, "{value:#x}");
                    }
                    _ => name.push_str("time"),
                }
                "store"
            }
            Command::CopyMemory { dst, src, bytes, .. } => {
                let sr = *src..*src + *bytes as u64;
                let dr = *dst..*dst + *bytes as u64;
                memory(&mut reads, sr.clone());
                memory(&mut writes, dr.clone());
                buffer_home(&mut homes, "csrc", sr, false);
                buffer_home(&mut homes, "cdst", dr, false);
                "store copy"
            }
            Command::Own(_) => "own",
            Command::Upscale(upscale) => {
                for input in upscale.reads() {
                    resource(&mut reads, &mut homes, input);
                }
                resource(&mut writes, &mut homes, &upscale.output);
                "fsr"
            }
            Command::WaitValue { address, reference, .. } => {
                memory(&mut reads, *address..*address + 8);
                let _ = write!(name, "{reference:#x}");
                "wait"
            }
            Command::ResolveQueries(query) => {
                if let Some(address) = query.dst.guest_address() {
                    let range = address + query.offset..address + query.offset + query.bytes();
                    memory(&mut writes, range.clone());
                    buffer_home(&mut homes, "qdst", range, false);
                }
                "query"
            }
            Command::Dispatch(_) | Command::Draw(_) | Command::DeferredDraw(_) => "built in",
        };
        // A hundred draws in a row have the same tables.
        let same = !indexed.is_empty() && indexed == before;
        let _ = writeln!(
            out,
            "{number}\t{at}\t{lane:x}\t{kind}\t{name}\t{}{}{}\t{}\t{}\t{}\t{}",
            if effects.heap { "heap " } else { "" },
            if effects.raw { "raw " } else { "" },
            if queue { "queue" } else { "" },
            writes.trim_end(),
            reads.trim_end(),
            if same { "=" } else { indexed.trim_end() },
            homes.trim_end(),
        );
        if !same {
            before = indexed;
        }
    }
    out
}

/// Whether the frame being recorded wants its uses written.
pub(super) fn wanted(profile: Option<&world_profile::BatchRecorder>) -> bool {
    crate::live::on(crate::live::Id::FrameUses) && profile.is_some_and(world_profile::BatchRecorder::dumps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_job_uses_reads_back() {
        let mut out = String::new();
        memory(&mut out, 0x1000..0x1800);
        memory(&mut out, 0..64);
        memory(&mut out, 5..5);
        image(&mut out, vk::Image::from_raw(0xab), whole());
        assert_eq!(out, "b1000+800 iab.0+99.0+9999 ");
        assert_eq!(HEAD.matches('\t').count(), 9);
        assert!(HEAD.ends_with("\thomes\n"));
    }

    #[test]
    fn homes_format_buffer_and_image_states() {
        let mut homes = String::new();
        buffer_home(&mut homes, "cbv", 0x1000_0000..0x1000_0010, true);
        buffer_home(&mut homes, "plain", 0x1000_0000..0x1000_0010, false);
        buffer_home(&mut homes, "cbv", 0..16, true);
        image_home_fields(
            &mut homes,
            vk::Image::from_raw(0xcd),
            true,
            false,
            true,
            true,
            false,
            vk::Format::D32_SFLOAT,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        );
        image_home_fields(
            &mut homes,
            vk::Image::from_raw(0xef),
            false,
            true,
            false,
            false,
            true,
            vk::Format::R16_SFLOAT,
            vk::ImageUsageFlags::STORAGE,
        );
        assert_eq!(
            homes,
            format!(
                "b10000000+10=cbv:sys b10000000+10=plain:sys icd=local,wake,gen,init,fix,fmt{},use{:x} ief=sys,rest,pre,new,mut,fmt{},use{:x} ",
                vk::Format::D32_SFLOAT.as_raw(),
                (vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT).as_raw(),
                vk::Format::R16_SFLOAT.as_raw(),
                vk::ImageUsageFlags::STORAGE.as_raw(),
            )
        );
    }
}