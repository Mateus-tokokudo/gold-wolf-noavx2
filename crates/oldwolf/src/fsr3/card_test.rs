//! What each pass costs the card, and that the shorter ways leave the same picture.

use super::*;
use anyhow::ensure;
use crate::gpu::Gpu;
use crate::live::{self, Id};
use crate::memory::{Buffer, Placement};
use std::collections::BTreeMap;
use std::sync::Arc;

const DRAWN: [u32; 2] = [1280, 720];
const SHOWN: [u32; 2] = [1920, 1080];
const FRAMES: usize = 10;
/// Every way runs this often without a pause; the first time warms the card up.
const ROUNDS: usize = 9;
/// `FSR_TILE`, `FSR_SHORT`; the first is what the others are held against.
const WAYS: [(&str, [i64; 2]); 4] = [("plain", [0, 0]), ("tile", [1, 0]), ("short", [0, 1]), ("tile + short", [1, 1])];

/// A way with all switches on and, of one not yet in the program, modules from
/// a folder of `OW_FSR_TRY`: `<way>/<pass>.spv`.
struct Way {
    name: String,
    switches: [i64; 2],
    modules: Vec<(usize, Vec<u8>)>,
}

fn all_ways() -> Result<Vec<Way>> {
    let mut all: Vec<_> = WAYS.iter().map(|&(name, switches)| Way { name: name.into(), switches, modules: Vec::new() }).collect();
    if let Some(folder) = std::env::var_os("OW_FSR_TRY") {
        for way in std::fs::read_dir(folder)? {
            let way = way?.path();
            let modules = (0..PASSES)
                .filter_map(|i| Some((i, std::fs::read(way.join(PASS[i].name.trim_start_matches("fsr ")).with_extension("spv")).ok()?)))
                .collect();
            let name = way.file_name().unwrap_or_default().to_string_lossy().into_owned();
            all.push(Way { name, switches: [1; 2], modules });
        }
    }
    Ok(all)
}

fn half(v: f32) -> u16 {
    let bits = v.to_bits();
    let (sign, e) = ((bits >> 16) as u16 & 0x8000, (bits >> 23 & 255) as i32 - 112);
    match e {
        ..=0 => sign,
        1..=30 => sign | (e as u16) << 10 | (bits >> 13 & 0x3ff) as u16,
        _ => sign | 0x7bff,
    }
}

fn mixed(a: i32, b: i32) -> u32 {
    let h = (a as u32).wrapping_mul(0x9E37_79B1) ^ (b as u32).wrapping_mul(0x85EB_CA77);
    let h = (h ^ h >> 15).wrapping_mul(0x2C1B_3C6D);
    h ^ h >> 13
}

/// Colour, depth and motion of a frame: tiles and thin lines of very different
/// light that pass by, a near disc that goes the other way, and still sky.
fn drawn(frame: usize) -> (Vec<u16>, Vec<f32>, Vec<u16>) {
    let n = (DRAWN[0] * DRAWN[1]) as usize;
    let (mut color, mut depth, mut motion) = (Vec::with_capacity(4 * n), Vec::with_capacity(n), Vec::with_capacity(2 * n));
    let (pan, own) = (3.25f32, -5.5f32);
    let t = frame as f32;
    for y in 0..DRAWN[1] as i32 {
        for x in 0..DRAWN[0] as i32 {
            let (dx, dy) = (x as f32 - 900.0 - own * t, y as f32 - 380.0);
            let (h, z, moved) = if dx * dx + dy * dy < 22_500.0 {
                (mixed((dx / 9.0).floor() as i32, y / 4), 0.031, -own)
            } else if y < 160 {
                (mixed(x / 90, y / 60) & 0x3f3f3f, 0.0, 0.0)
            } else {
                let wx = x as f32 + pan * t;
                (mixed((wx / 7.0).floor() as i32, y / 5), 0.0004 + (y / 40) as f32 * 0.0005, pan)
            };
            let light = match h >> 24 {
                0..=2 => 900.0,
                3..=5 => 0.0,
                6..=40 => 6.0,
                _ => 0.7,
            };
            let line = if (x + y * 3) % 61 == 0 { 4.0 } else { 1.0 };
            for shift in [0, 8, 16] {
                color.push(half((h >> shift & 255) as f32 / 255.0 * light * line));
            }
            color.push(half(1.0));
            depth.push(z);
            motion.extend([half(moved), half(0.0)]);
        }
    }
    (color, depth, motion)
}

fn bytes<T>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers without gaps.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

struct Picture {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

unsafe fn picture(gpu: &Gpu, format: Format, size: [u32; 2]) -> Result<Picture> {
    let d = &gpu.device;
    unsafe {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: size[0], height: size[1], depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
        let image = d.create_image(&info, None)?;
        let needs = d.get_image_memory_requirements(image);
        let memory = allocate(d, &gpu.memory, needs.size, needs.memory_type_bits)?;
        d.bind_image_memory(image, memory, 0)?;
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        let view = d.create_image_view(
            &vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(range),
            None,
        )?;
        Ok(Picture { image, memory, view })
    }
}

fn region(at: u64, [width, height]: [u32; 2]) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(at)
        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
        .image_extent(vk::Extent3D { width, height, depth: 1 })
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
#[ignore = "GPU card test: under a minute of upscaling, no window"]
fn gpu_fsr_shorter_ways_leave_the_same_picture() -> Result<()> {
    let gpu: Arc<Gpu> = Gpu::open()?;
    let d = &gpu.device;
    let push = gpu.push_descriptors.as_ref().context("the driver has no push descriptors")?;
    let general = vk::ImageLayout::GENERAL;
    let before = [Id::FsrTile, Id::FsrShort].map(|id| (id, live::int(id)));
    let ways = all_ways()?;
    let (color_bytes, depth_bytes) = (u64::from(DRAWN[0] * DRAWN[1]) * 8, u64::from(DRAWN[0] * DRAWN[1]) * 4);
    let mut wrong = 0;
    // SAFETY: Vulkan objects of the test, each waited for before it is written or goes.
    unsafe {
        let mut up = Buffer::with_usage(&gpu, color_bytes + 2 * depth_bytes, Placement::Mapped, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let out_bytes = u64::from(SHOWN[0] * SHOWN[1]) * 8;
        let mut down = Buffer::with_usage(&gpu, out_bytes, Placement::Mapped, vk::BufferUsageFlags::TRANSFER_DST)?;
        let mut inputs = Vec::new();
        for _ in 0..FRAMES {
            inputs.push([
                picture(&gpu, Format::R16G16B16A16_SFLOAT, DRAWN)?, picture(&gpu, Format::R32_SFLOAT, DRAWN)?, picture(&gpu, Format::R16G16_SFLOAT, DRAWN)?,
            ]);
        }
        let outputs = [picture(&gpu, Format::R32_UINT, SHOWN)?, picture(&gpu, Format::R16G16B16A16_SFLOAT, SHOWN)?];
        let pool = d.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None,
        )?;
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
        const MARKS: u32 = 16;
        let count = MARKS * FRAMES as u32;
        let queries = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(count), None)?;
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        let full = |cmd| {
            let all = [vk::MemoryBarrier2::default()
                .src_stage_mask(Stage::ALL_COMMANDS)
                .src_access_mask(Access::MEMORY_WRITE)
                .dst_stage_mask(Stage::ALL_COMMANDS)
                .dst_access_mask(Access::MEMORY_READ | Access::MEMORY_WRITE)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&all));
        };
        let run = |record: &mut dyn FnMut(vk::CommandBuffer)| -> Result<()> {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            record(cmd);
            d.end_command_buffer(cmd)?;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&commands)], fence)?;
            d.wait_for_fences(&[fence], true, 10_000_000_000)?;
            d.reset_fences(&[fence])?;
            Ok(())
        };
        run(&mut |cmd| {
            let born: Vec<_> = inputs.iter().flatten().chain(&outputs)
                .map(|p| {
                    vk::ImageMemoryBarrier2::default()
                        .image(p.image)
                        .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1))
                        .new_layout(general)
                        .dst_stage_mask(Stage::ALL_COMMANDS)
                        .dst_access_mask(Access::MEMORY_WRITE)
                })
                .collect();
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&born));
        })?;
        for (f, input) in inputs.iter().enumerate() {
            let (c, z, m) = drawn(f);
            let to = up.host_words().as_mut_ptr().cast::<u8>();
            let mut at = 0;
            for part in [bytes(&c), bytes(&z), bytes(&m)] {
                std::ptr::copy_nonoverlapping(part.as_ptr(), to.add(at), part.len());
                at += part.len();
            }
            run(&mut |cmd| {
                for (picture, at) in input.iter().zip([0, color_bytes, color_bytes + depth_bytes]) {
                    d.cmd_copy_buffer_to_image(cmd, up.handle, picture.image, general, &[region(at, DRAWN)]);
                }
                full(cmd);
            })?;
        }

        // As the game has it; then every bit of what the next frame reads; then with sharpening.
        for (what, packed, sharpness) in [("R9G9B9E5", true, None), ("16 bit", false, None), ("16 bit, sharpened", false, Some(0.5))] {
            let shape = Shape { drawn: DRAWN, shown: SHOWN, endless: true, own_exposure: false, packed };
            let output = &outputs[usize::from(!packed)];
            let mut made = Vec::new();
            for way in &ways {
                let mut fsr = Fsr3::new(d, push, &gpu.memory, vk::PipelineCache::null(), shape)?;
                for (index, code) in &way.modules {
                    let pass = &PASS[*index];
                    fsr.make_pipe(*index, pass, code, vk::PipelineCache::null())?;
                    let mut new = fsr.pipes.pop().context("just made")?;
                    // In the place of all ways of the pass.
                    for pipeline in &mut new.ways[1..] {
                        d.destroy_pipeline(std::mem::take(pipeline), None);
                    }
                    let old = std::mem::replace(&mut fsr.pipes[*index], new);
                    for pipeline in old.ways {
                        d.destroy_pipeline(pipeline, None);
                    }
                    d.destroy_pipeline_layout(old.layout, None);
                    d.destroy_descriptor_set_layout(old.set, None);
                }
                made.push(fsr);
            }
            let switch = |way: &Way| {
                live::set_for_test(Id::FsrTile, way.switches[0]);
                live::set_for_test(Id::FsrShort, way.switches[1]);
            };
            if packed && let Some(info) = &gpu.shader_info {
                for (w, (way, fsr)) in ways.iter().zip(&made).enumerate() {
                    for (index, pipe) in fsr.pipes.iter().enumerate() {
                        // What is the same in each is said once.
                        let own = pipe.ways[1..].iter().any(|p| *p != vk::Pipeline::null()) || way.modules.iter().any(|(i, _)| *i == index);
                        if w > 0 && !own {
                            continue;
                        }
                        let pipeline = pipe.way((way.switches[0] + 2 * way.switches[1]) as usize);
                        let stage = vk::ShaderStageFlags::COMPUTE;
                        let s = info.get_shader_info_statistics(pipeline, stage)?.resource_usage;
                        let code = info.get_shader_info_disassembly(pipeline, stage).unwrap_or_default();
                        let code = String::from_utf8_lossy(&code);
                        if std::env::var_os("OW_FSR_TRY").is_some() {
                            std::fs::write(format!("isa {} {}.txt", way.name, PASS[index].name), code.as_bytes())?;
                        }
                        let count = |what: &str| code.matches(what).count();
                        println!(
                            "isa | {} | {} | vgpr {} sgpr {} lds {} scratch {} | sin {} rcp {} log {} exp {} movrel {} readlane {} | v_ {} s_ {} image_ {}",
                            way.name, PASS[index].name, s.num_used_vgprs, s.num_used_sgprs, s.lds_usage_size_in_bytes, s.scratch_mem_usage_in_bytes,
                            count("v_sin_f32"), count("v_rcp_f32"), count("v_log_f32"), count("v_exp_f32"), count("v_movrel"),
                            count("v_readfirstlane"), count("\n  v_"), count("\n  s_"), count("image_"),
                        );
                    }
                }
            }
            let numbers = |f: usize| Numbers {
                jitter: [[0.0, -0.28, 0.23, -0.11][f % 4], [0.17, 0.0, -0.36, 0.39][f % 4]],
                motion_scale: [1.0, 1.0],
                drawn: DRAWN,
                shown: SHOWN,
                frame_ms: 40.0,
                pre_exposure: 1.0,
                planes: [10_000.0, 0.15],
                fov: 0.86,
                to_meters: 1.0,
                sharpness,
                reset: f == 0,
            };
            let pictures = |f: usize| {
                let [color, depth, motion] = &inputs[f];
                Pictures { color: color.view, depth: depth.view, motion: motion.view, exposure: None, reactive: None, transparency: None, output: output.view }
            };
            let mut shown: Vec<Vec<u32>> = Vec::new();
            for (w, (way, fsr)) in ways.iter().zip(&made).enumerate() {
                switch(way);
                for f in 0..FRAMES {
                    let frame = fsr.next(&numbers(f));
                    run(&mut |cmd| {
                        fsr.record(cmd, &frame, &pictures(f), &mut |_, _| ());
                        full(cmd);
                        d.cmd_copy_image_to_buffer(cmd, output.image, general, down.handle, &[region(0, SHOWN)]);
                        full(cmd);
                    })?;
                    let got = &down.host_words()[..(SHOWN[0] * SHOWN[1]) as usize * if packed { 1 } else { 2 }];
                    if w == 0 {
                        ensure!(got.iter().any(|&v| v != got[0]), "an empty picture");
                        shown.push(got.to_vec());
                    } else {
                        let other = got.iter().zip(&shown[f]).filter(|(a, b)| a != b).count();
                        if other > 0 {
                            println!("{what} | {} | frame {f}: {other} of {} words are not the same", way.name, got.len());
                            wrong += other;
                        }
                    }
                }
            }
            // All frames in one go, so that the card stays at its full clock.
            let mut took: BTreeMap<(usize, usize, &str), Vec<f64>> = BTreeMap::new();
            for round in 0..ROUNDS {
                for (w, (way, fsr)) in ways.iter().zip(&made).enumerate() {
                    switch(way);
                    let mut names = Vec::new();
                    run(&mut |cmd| {
                        d.cmd_reset_query_pool(cmd, queries, 0, count);
                        for f in 0..FRAMES {
                            let first = MARKS * f as u32;
                            names.clear();
                            d.cmd_write_timestamp2(cmd, Stage::ALL_COMMANDS, queries, first);
                            fsr.record(cmd, &fsr.next(&numbers(f)), &pictures(f), &mut |cmd, name| {
                                names.push(name);
                                d.cmd_write_timestamp2(cmd, Stage::ALL_COMMANDS, queries, first + names.len() as u32);
                            });
                        }
                    })?;
                    for f in 3..FRAMES {
                        let mut times = vec![0u64; names.len() + 1];
                        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
                        d.get_query_pool_results(queries, MARKS * f as u32, &mut times, flags)?;
                        let ms = |a: u64, b: u64| (b - a) as f64 * f64::from(gpu.timestamp_period) / 1e6;
                        if round > 0 {
                            for (n, name) in names.iter().enumerate() {
                                took.entry((w, n, name)).or_default().push(ms(times[n], times[n + 1]));
                            }
                            took.entry((w, 99, "all of it")).or_default().push(ms(times[0], times[names.len()]));
                        }
                    }
                }
            }
            for ((w, _, name), mut ms) in took {
                println!("{what} | {} | {name} | {:.3} ms (least {:.3})", ways[w].name, median(&mut ms), ms[0]);
            }
        }
        for (id, value) in before {
            live::set_for_test(id, value);
        }
        d.destroy_fence(fence, None);
        d.destroy_query_pool(queries, None);
        d.destroy_command_pool(pool, None);
        for p in inputs.into_iter().flatten().chain(outputs) {
            d.destroy_image_view(p.view, None);
            d.destroy_image(p.image, None);
            d.free_memory(p.memory, None);
        }
    }
    ensure!(wrong == 0, "{wrong} words are not the same");
    Ok(())
}
