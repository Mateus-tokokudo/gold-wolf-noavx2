//! Which call stands in the driver behind a page bind that waits for unfinished
//! work: in a window, over the whole screen and shared, and with the screen alone.
//! In the game such a submit stands for up to a frame in the first two, and never
//! in the third (2026-12-31). A frame here is twelve batches of about 3.5 ms, the
//! card is most of a frame behind, and every fourth frame has one bind.

use super::*;
use crate::live::{self, Id};
use crate::memory::{Buffer, Placement};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DestroyWindow, DispatchMessageW, GetSystemMetrics, MSG, PM_REMOVE, PeekMessageW, SM_CXSCREEN,
    SM_CYSCREEN, SetForegroundWindow, TranslateMessage, WS_POPUP, WS_VISIBLE,
};

const PAGE: u64 = 64 << 10;
const BATCHES: usize = 12;
const FRAMES: usize = 48;

struct Way {
    name: &'static str,
    covers: bool,
    shared: i64,
    at_once: i64,
    batch: i64,
    images: i64,
    /// The batch of the frame with the bind in front. 0 is the first after the present.
    at: usize,
    waits: bool,
}

const fn way(name: &'static str, at: usize) -> Way {
    Way { name, covers: false, shared: 0, at_once: 0, batch: 0, images: 0, at, waits: true }
}

const WAYS: [Way; 16] = [
    way("window, no bind", usize::MAX),
    Way { waits: false, ..way("window, bind that waits for nothing", 0) },
    way("window", 0),
    way("window", 6),
    way("window", 11),
    Way { at_once: 1, ..way("window, WINDOW_AT_ONCE", 0) },
    Way { at_once: 1, ..way("window, WINDOW_AT_ONCE", 6) },
    Way { batch: 1, ..way("window, BATCH_AFTER_PRESENT", 0) },
    Way { batch: 1, ..way("window, BATCH_AFTER_PRESENT", 6) },
    Way { images: 3, ..way("window, 3 pictures", 0) },
    Way { covers: true, shared: 1, ..way("whole screen, shared", 0) },
    Way { covers: true, shared: 1, ..way("whole screen, shared", 6) },
    Way { covers: true, shared: 1, batch: 1, ..way("whole screen, shared, BATCH_AFTER_PRESENT", 0) },
    Way { covers: true, ..way("whole screen, alone", 0) },
    Way { covers: true, ..way("whole screen, alone", 6) },
    Way { covers: true, ..way("whole screen, alone, no bind", usize::MAX) },
];

/// How often a call was made, how many took 1 ms or more, and the longest.
#[derive(Default, Clone, Copy)]
struct Stood {
    calls: u32,
    long: u32,
    longest: f64,
    sum: f64,
}

impl Stood {
    fn add(&mut self, from: Instant) {
        let ms = from.elapsed().as_secs_f64() * 1e3;
        self.calls += 1;
        self.long += u32::from(ms >= 1.0);
        self.longest = self.longest.max(ms);
        self.sum += ms;
    }
    fn say(&self) -> String {
        format!("{}/{} max {:.1} mean {:.2}", self.long, self.calls, self.longest, self.sum / f64::from(self.calls.max(1)))
    }
}

#[test]
#[ignore = "GPU card test: opens a window for half a minute, some seconds of it over the whole screen"]
fn gpu_a_waiting_bind_and_the_window() -> Result<()> {
    let gpu = Gpu::open()?;
    let d = &gpu.device;
    let stage = vk::PipelineStageFlags2::ALL_COMMANDS;
    let switches = [Id::FrameGen, Id::ScreenShared, Id::WindowAtOnce, Id::BatchAfterPresent, Id::SwapchainImages];
    let before = switches.map(|id| (id, live::int(id)));
    // SAFETY: a window and Vulkan objects of the test, on this thread alone, which are
    // gone or idle before it ends.
    unsafe {
        let sparse = Buffer::sparse(&gpu, 64 * PAGE, true)?;
        let req = d.get_buffer_memory_requirements(sparse.handle);
        let kind = (0..32).find(|i| req.memory_type_bits >> i & 1 != 0).context("no memory for a sparse buffer")?;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let memory = d.allocate_memory(
            &vk::MemoryAllocateInfo::default().allocation_size(128 * PAGE).memory_type_index(kind).push_next(&mut flags),
            None,
        )?;
        let timeline = || {
            let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None)
        };
        let (work, bound) = (timeline()?, timeline()?);
        let wait = |semaphore: vk::Semaphore, value: u64| {
            d.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[semaphore]).values(&[value]), 10_000_000_000)
        };

        // One batch of work, as many fills as take about 3.5 ms.
        const FILLED: u64 = 64 << 20;
        let filled = Buffer::with_usage(&gpu, FILLED, Placement::Local, vk::BufferUsageFlags::TRANSFER_DST)?;
        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
        let record = |fills: u32| -> Result<vk::CommandBuffer> {
            let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
            let cmd = d.allocate_command_buffers(&info)?[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE))?;
            for n in 0..fills {
                d.cmd_fill_buffer(cmd, filled.handle, 0, FILLED, n);
                let written = [vk::MemoryBarrier2::default()
                    .src_stage_mask(stage)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(stage)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_WRITE)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&written));
            }
            d.end_command_buffer(cmd)?;
            Ok(cmd)
        };
        let (mut done, mut binds) = (0u64, 0u64);
        let submit = |cmd: vk::CommandBuffer, after: Option<u64>, value: u64| {
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let waits = [vk::SemaphoreSubmitInfo::default().semaphore(bound).value(after.unwrap_or(0)).stage_mask(stage)];
            let signals = [vk::SemaphoreSubmitInfo::default().semaphore(work).value(value).stage_mask(stage)];
            let info = vk::SubmitInfo2::default()
                .command_buffer_infos(&commands)
                .wait_semaphore_infos(&waits[..usize::from(after.is_some())])
                .signal_semaphore_infos(&signals);
            d.queue_submit2(gpu.queue, &[info], vk::Fence::null())
        };
        let bind = |after: u64, value: u64| {
            let page = value % 64;
            let pieces = [vk::SparseMemoryBind::default()
                .resource_offset(page * PAGE)
                .size(PAGE)
                .memory(memory)
                .memory_offset((page + 64 * (value / 64 % 2)) * PAGE)];
            let buffers = [vk::SparseBufferMemoryBindInfo::default().buffer(sparse.handle).binds(&pieces)];
            let (after, value) = ([after], [value]);
            let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&after).signal_semaphore_values(&value);
            let (waits, signals) = ([work], [bound]);
            let info = vk::BindSparseInfo::default()
                .wait_semaphores(&waits)
                .buffer_binds(&buffers)
                .signal_semaphores(&signals)
                .push_next(&mut values);
            d.queue_bind_sparse(gpu.queue, &[info], vk::Fence::null())
        };
        let trial = record(16)?;
        done += 1;
        submit(trial, None, done)?;
        wait(work, done)?;
        let clock = Instant::now();
        done += 1;
        submit(trial, None, done)?;
        wait(work, done)?;
        let ms = clock.elapsed().as_secs_f64() * 1e3;
        let fills = (16.0 * 3.5 / ms).round().max(1.0) as u32;
        let load = record(fills)?;
        println!("16 fills {ms:.2} ms, a batch has {fills}");

        let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
        let nobody = std::ptr::null_mut();
        live::set_for_test(Id::FrameGen, 0);
        for way in &WAYS {
            live::set_for_test(Id::ScreenShared, way.shared);
            live::set_for_test(Id::WindowAtOnce, way.at_once);
            live::set_for_test(Id::BatchAfterPresent, way.batch);
            live::set_for_test(Id::SwapchainImages, way.images);
            let (width, height) = if way.covers { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) } else { (960, 540) };
            let hwnd = CreateWindowExW(
                0, class.as_ptr(), class.as_ptr(), WS_POPUP | WS_VISIBLE, 0, 0, width, height, nobody, nobody, nobody, std::ptr::null(),
            );
            SetForegroundWindow(hwnd);
            let mut presenter = Presenter::new(gpu.clone(), hwnd)?;
            let [mut binding, mut behind, mut next, mut other, mut presenting] = [Stood::default(); 5];
            let clock = Instant::now();
            for frame in 0..FRAMES {
                let mut message: MSG = std::mem::zeroed();
                while PeekMessageW(&mut message, nobody, 0, 0, PM_REMOVE) != 0 {
                    TranslateMessage(&message);
                    DispatchMessageW(&message);
                }
                for batch in 0..BATCHES {
                    let mut after = None;
                    if frame % 4 == 3 && batch == way.at {
                        binds += 1;
                        let at = Instant::now();
                        bind(if way.waits { done } else { 0 }, binds)?;
                        binding.add(at);
                        after = Some(binds);
                    }
                    done += 1;
                    let at = Instant::now();
                    submit(load, after, done)?;
                    match (after, frame % 4 == 3 && way.at != usize::MAX && batch == way.at + 1) {
                        (Some(_), _) => behind.add(at),
                        (None, true) => next.add(at),
                        (None, false) => other.add(at),
                    }
                }
                let at = Instant::now();
                presenter.black()?;
                presenting.add(at);
                // The card is in this frame's second batch when the next one starts.
                wait(work, done - BATCHES as u64 + 1)?;
            }
            let frame_ms = clock.elapsed().as_secs_f64() * 1e3 / FRAMES as f64;
            wait(work, done)?;
            println!(
                "{} | bind at {} | frame {frame_ms:.1} ms | screen {} | long/calls: bind {} | behind it {} | the next {} | others {} | present {}",
                way.name, way.at as isize, screen_now(), binding.say(), behind.say(), next.say(), other.say(), presenting.say(),
            );
            d.device_wait_idle()?;
            drop(presenter);
            DestroyWindow(hwnd);
        }
        for (id, value) in before {
            live::set_for_test(id, value);
        }
        d.destroy_command_pool(pool, None);
        d.destroy_semaphore(work, None);
        d.destroy_semaphore(bound, None);
        drop(sparse);
        d.free_memory(memory, None);
    }
    Ok(())
}
