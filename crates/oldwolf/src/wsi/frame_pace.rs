//! Standalone reproduction and verification of city double frames without the
//! game: drives the real `Presenter` (`blit`, `WINDOW_PACED`, `WINDOW_AT_ONCE`)
//! and the real 20 ms `frame::Clock` with calibrated 40, 47, 55, and 66 ms GPU
//! frames and periodic waiting sparse binds in both windowed (`IMMEDIATE/2`)
//! and shared fullscreen (`FIFO/2`) modes, comparing frame cadence, average
//! frame time, and end-to-end input delay before and after `PRESENT_READY`.

use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use super::*;
use crate::frame::Clock;
use crate::live::{self, Id};
use crate::memory::{Buffer, Placement};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DestroyWindow, DispatchMessageW, GetSystemMetrics, MSG, PM_REMOVE,
    PeekMessageW, SM_CXSCREEN, SM_CYSCREEN, SetForegroundWindow, TranslateMessage, WS_POPUP,
    WS_VISIBLE,
};

const PAGE: u64 = 64 << 10;
const BATCHES: usize = 16;
const WARMUP: usize = 7;
const HALF_SAMPLES: usize = 30;
const WORKLOADS_MS: [u32; 4] = [40, 47, 55, 66];
const TITLE_CPU_MS: u64 = 12;
const CPU_BOUND_MS: [u64; 3] = [40, 60, 80];

#[derive(Clone, Copy)]
struct CaseConfig {
    covers: bool,
    shared: i64,
    at_once: i64,
    paced: i64,
    present_ready: i64,
    with_binds: bool,
    target_ms: u32,
    cpu_ms: u64,
}

fn wait_until(deadline: Instant) {
    loop {
        let now = Instant::now();
        if now >= deadline {
            return;
        }
        let rem = deadline - now;
        if rem > Duration::from_millis(3) {
            thread::sleep(Duration::from_millis(1));
        } else {
            std::hint::spin_loop();
        }
    }
}

#[derive(Debug, Clone)]
struct CaseRaw {
    screen: &'static str,
    frame_dts_ms: Vec<f64>,
    input_delays_ms: Vec<f64>,
    gpu_ms: f64,
    present_wait_ms: f64,
    wsi_acquire_ms: f64,
    wsi_present_ms: f64,
    submit_ms: f64,
}

#[derive(Debug, Clone)]
struct CaseStats {
    screen: &'static str,
    samples: usize,
    avg_ms: f64,
    gpu_ms: f64,
    median_ms: f64,
    p95_ms: f64,
    max_ms: f64,
    double_frames: usize,
    present_wait_ms: f64,
    wsi_acquire_ms: f64,
    wsi_present_ms: f64,
    submit_ms: f64,
    input_delay_avg_ms: f64,
    input_delay_p95_ms: f64,
}

impl CaseStats {
    fn from_runs(runs: &[CaseRaw]) -> Self {
        let screen = runs.first().map_or("none", |r| r.screen);
        let mut frame_dts_ms = Vec::new();
        let mut input_delays = Vec::new();
        let mut gpu_ms = 0.0;
        let mut present_wait_ms = 0.0;
        let mut wsi_acquire_ms = 0.0;
        let mut wsi_present_ms = 0.0;
        let mut submit_ms = 0.0;
        for r in runs {
            frame_dts_ms.extend_from_slice(&r.frame_dts_ms);
            input_delays.extend_from_slice(&r.input_delays_ms);
            gpu_ms += r.gpu_ms;
            present_wait_ms += r.present_wait_ms;
            wsi_acquire_ms += r.wsi_acquire_ms;
            wsi_present_ms += r.wsi_present_ms;
            submit_ms += r.submit_ms;
        }
        let n = frame_dts_ms.len().max(1);
        let avg_ms = frame_dts_ms.iter().sum::<f64>() / n as f64;
        let mut sorted = frame_dts_ms.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let median_ms = 0.5 * (sorted[(n - 1) / 2] + sorted[n / 2]);
        let p95_ms = sorted[(n * 95 / 100).saturating_sub(1)];
        let max_ms = sorted[n - 1];
        let double_frames = frame_dts_ms.iter().filter(|&&ms| ms > 1.6 * median_ms).count();

        input_delays.sort_by(|a, b| a.total_cmp(b));
        let id_n = input_delays.len().max(1);
        let input_delay_avg_ms = input_delays.iter().sum::<f64>() / id_n as f64;
        let input_delay_p95_ms = input_delays
            .get((id_n * 95 / 100).saturating_sub(1))
            .copied()
            .unwrap_or(0.0);

        Self {
            screen,
            samples: n,
            avg_ms,
            gpu_ms: gpu_ms / n as f64,
            median_ms,
            p95_ms,
            max_ms,
            double_frames,
            present_wait_ms: present_wait_ms / n as f64,
            wsi_acquire_ms: wsi_acquire_ms / n as f64,
            wsi_present_ms: wsi_present_ms / n as f64,
            submit_ms: submit_ms / n as f64,
            input_delay_avg_ms,
            input_delay_p95_ms,
        }
    }

    fn print(&self, label: &str, target_ms: u32) {
        let ovh = self.avg_ms - self.gpu_ms;
        println!(
            "{label} ({target_ms} ms, screen={}) | avg={:.2} gpu={:.2} ovh={ovh:+.2} med={:.2} p95={:.2} max={:.2} doubles={}/{} | wait={:.2} acq={:.2} pres={:.2} sub={:.2} | input_delay avg={:.2} p95={:.2} ms",
            self.screen,
            self.avg_ms,
            self.gpu_ms,
            self.median_ms,
            self.p95_ms,
            self.max_ms,
            self.double_frames,
            self.samples,
            self.present_wait_ms,
            self.wsi_acquire_ms,
            self.wsi_present_ms,
            self.submit_ms,
            self.input_delay_avg_ms,
            self.input_delay_p95_ms,
        );
    }
}

struct CalibratedWork {
    gpu: Arc<Gpu>,
    filled: Buffer,
    sparse: Buffer,
    sparse_mem: vk::DeviceMemory,
    pool: vk::CommandPool,
    work_sem: vk::Semaphore,
    bind_sem: vk::Semaphore,
    fills_per_ms: f64,
    work_val: u64,
    bind_val: u64,
}

impl CalibratedWork {
    /// # Safety
    /// Caller owns `gpu.queue` exclusively during setup.
    unsafe fn new(gpu: Arc<Gpu>) -> Result<Self> {
        let d = &gpu.device;
        let sparse = Buffer::sparse(&gpu, 64 * PAGE, true)?;
        let req = unsafe { d.get_buffer_memory_requirements(sparse.handle) };
        let kind = (0..32)
            .find(|i| (req.memory_type_bits >> i) & 1 != 0)
            .context("no memory type for sparse buffer")?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let sparse_mem = unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(128 * PAGE)
                    .memory_type_index(kind)
                    .push_next(&mut flags),
                None,
            )?
        };
        let make_timeline = || unsafe {
            let mut kind = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE);
            d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None)
        };
        let work_sem = make_timeline()?;
        let bind_sem = make_timeline()?;

        const FILLED: u64 = 64 << 20;
        let filled = Buffer::with_usage(
            &gpu,
            FILLED,
            Placement::Local,
            vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                None,
            )?
        };

        let mut this = Self {
            gpu,
            filled,
            sparse,
            sparse_mem,
            pool,
            work_sem,
            bind_sem,
            fills_per_ms: 1.0,
            work_val: 0,
            bind_val: 0,
        };
        // Warm up GPU clocks to steady thermal state (~2 s) before calibrating.
        let trial = unsafe { this.record_fills(32)? };
        unsafe {
            let warm_start = Instant::now();
            while warm_start.elapsed() < Duration::from_millis(2000) {
                for _ in 0..4 {
                    this.work_val += 1;
                    this.submit_raw(trial, None, this.work_val)?;
                }
                this.wait_work(this.work_val)?;
            }
            let t0 = Instant::now();
            for _ in 0..8 {
                this.work_val += 1;
                this.submit_raw(trial, None, this.work_val)?;
            }
            this.wait_work(this.work_val)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            // Scale slightly (0.95) for swapchain blit overhead so 40, 47, 55, 66 ms
            // targets land closely on 40, 47, 55, 66 ms on RX 580.
            this.fills_per_ms = ((8.0 * 32.0) / elapsed_ms.max(0.1)) * 0.95;
            println!(
                "frame_pace calibration | 256 fills = {elapsed_ms:.2} ms -> {:.2} fills/ms",
                this.fills_per_ms
            );
        }
        Ok(this)
    }

    unsafe fn record_fills(&self, fills: u32) -> Result<vk::CommandBuffer> {
        let d = &self.gpu.device;
        let stage = vk::PipelineStageFlags2::ALL_COMMANDS;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .command_buffer_count(1);
        let cmd = unsafe { d.allocate_command_buffers(&info)?[0] };
        unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE),
            )?;
            let bytes = self.filled.size;
            for n in 0..fills {
                d.cmd_fill_buffer(cmd, self.filled.handle, 0, bytes, n);
                let written = [vk::MemoryBarrier2::default()
                    .src_stage_mask(stage)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(stage)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_WRITE)];
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&written),
                );
            }
            d.end_command_buffer(cmd)?;
        }
        Ok(cmd)
    }

    unsafe fn submit_work(
        &self,
        cmd: vk::CommandBuffer,
        after_bind: Option<u64>,
    ) -> std::result::Result<(vk::Semaphore, u64), vk::Result> {
        let stage = vk::PipelineStageFlags2::ALL_COMMANDS;
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let waits = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.bind_sem)
            .value(after_bind.unwrap_or(0))
            .stage_mask(stage)];
        // Signal ONLY core_memory's own WORK timeline (via submit_infos) — matching
        // the real engine's single timeline signal per submit without double-signaling.
        let info = vk::SubmitInfo2::default()
            .command_buffer_infos(&commands)
            .wait_semaphore_infos(&waits[..usize::from(after_bind.is_some())]);
        unsafe { crate::copy_backing::submit_infos(&self.gpu, &[info], vk::Fence::null())? };
        Ok(crate::guest::core_memory::last_work(&self.gpu)
            .expect("core_memory work timeline signaled"))
    }

    unsafe fn submit_raw(
        &self,
        cmd: vk::CommandBuffer,
        after_bind: Option<u64>,
        signal_work: u64,
    ) -> std::result::Result<(), vk::Result> {
        let d = &self.gpu.device;
        let stage = vk::PipelineStageFlags2::ALL_COMMANDS;
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let waits = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.bind_sem)
            .value(after_bind.unwrap_or(0))
            .stage_mask(stage)];
        let signals = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.work_sem)
            .value(signal_work)
            .stage_mask(stage)];
        let info = vk::SubmitInfo2::default()
            .command_buffer_infos(&commands)
            .wait_semaphore_infos(&waits[..usize::from(after_bind.is_some())])
            .signal_semaphore_infos(&signals);
        let _lock = crate::guest::core_memory::submit_lock();
        unsafe { d.queue_submit2(self.gpu.queue, &[info], vk::Fence::null()) }
    }

    unsafe fn bind_waiting(&mut self) -> std::result::Result<u64, vk::Result> {
        let d = &self.gpu.device;
        let (wait_sem, wait_val) = crate::guest::core_memory::last_work(&self.gpu)
            .unwrap_or((self.work_sem, self.work_val));
        self.bind_val += 1;
        let value = self.bind_val;
        let page = value % 64;
        let pieces = [vk::SparseMemoryBind::default()
            .resource_offset(page * PAGE)
            .size(PAGE)
            .memory(self.sparse_mem)
            .memory_offset((page + 64 * ((value / 64) % 2)) * PAGE)];
        let buffers = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(self.sparse.handle)
            .binds(&pieces)];
        let wait_vals = [wait_val];
        let sig_vals = [value];
        let mut values = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_vals)
            .signal_semaphore_values(&sig_vals);
        let waits = [wait_sem];
        let signals = [self.bind_sem];
        let info = vk::BindSparseInfo::default()
            .wait_semaphores(&waits)
            .buffer_binds(&buffers)
            .signal_semaphores(&signals)
            .push_next(&mut values);
        let _lock = crate::guest::core_memory::submit_lock();
        unsafe { d.queue_bind_sparse(self.gpu.queue, &[info], vk::Fence::null())? };
        crate::copy_backing::note_bind([true, false, false, false, false]);
        Ok(value)
    }

    unsafe fn wait_work(&self, value: u64) -> std::result::Result<(), vk::Result> {
        unsafe {
            self.gpu.device.wait_semaphores(
                &vk::SemaphoreWaitInfo::default()
                    .semaphores(&[self.work_sem])
                    .values(&[value]),
                10_000_000_000,
            )
        }
    }
}

impl Drop for CalibratedWork {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        unsafe {
            let _ = d.device_wait_idle();
            d.destroy_command_pool(self.pool, None);
            d.destroy_semaphore(self.work_sem, None);
            d.destroy_semaphore(self.bind_sem, None);
            d.free_memory(self.sparse_mem, None);
        }
    }
}

unsafe fn make_source_image(gpu: &Arc<Gpu>, pool: vk::CommandPool) -> Result<crate::image::Image> {
    let extent = vk::Extent3D { width: 1280, height: 720, depth: 1 };
    let img = crate::image::Image::new(gpu, 28, vk::ImageType::TYPE_2D, extent, 1, 1, 1)?;
    let d = &gpu.device;
    unsafe {
        let cmd = d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1),
        )?[0];
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
        img.clear(cmd, [0.15, 0.25, 0.35, 1.0], false);
        d.end_command_buffer(cmd)?;
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let _lock = crate::guest::core_memory::submit_lock();
        d.queue_submit2(
            gpu.queue,
            &[vk::SubmitInfo2::default().command_buffer_infos(&cmds)],
            fence,
        )?;
        drop(_lock);
        d.wait_for_fences(&[fence], true, 5_000_000_000)?;
        d.destroy_fence(fence, None);
    }
    img.initialize();
    Ok(img)
}

unsafe fn run_case(
    work: &mut CalibratedWork,
    source: &crate::image::Image,
    cfg: CaseConfig,
    samples: usize,
) -> Result<CaseRaw> {
    let gpu = work.gpu.clone();
    live::set_for_test(Id::FrameGen, 0);
    live::set_for_test(Id::ScreenShared, cfg.shared);
    live::set_for_test(Id::WindowAtOnce, cfg.at_once);
    live::set_for_test(Id::WindowPaced, cfg.paced);
    live::set_for_test(Id::PresentReady, cfg.present_ready);
    live::set_for_test(Id::BatchAfterPresent, 0);
    live::set_for_test(Id::SwapchainImages, 0);
    live::set_for_test(Id::CoreHostBarrier, 0);

    let total_fills = (f64::from(cfg.target_ms) * work.fills_per_ms)
        .round()
        .max(BATCHES as f64) as u32;
    let base_fills = (total_fills / BATCHES as u32).max(1);
    let extra_batches = (total_fills as usize).saturating_sub(base_fills as usize * BATCHES);
    let batch_cmd_base = unsafe { work.record_fills(base_fills)? };
    let batch_cmd_plus = if extra_batches > 0 {
        unsafe { work.record_fills(base_fills + 1)? }
    } else {
        batch_cmd_base
    };

    let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
    let nobody = std::ptr::null_mut();
    let (width, height) = unsafe {
        if cfg.covers {
            (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN))
        } else {
            (960, 540)
        }
    };
    let hwnd = unsafe {
        CreateWindowExW(
            0,
            class.as_ptr(),
            class.as_ptr(),
            WS_POPUP | WS_VISIBLE,
            0,
            0,
            width,
            height,
            nobody,
            nobody,
            nobody,
            std::ptr::null(),
        )
    };
    ensure!(!hwnd.is_null(), "CreateWindowExW failed");
    unsafe { SetForegroundWindow(hwnd) };
    let mut presenter = unsafe { Presenter::new(gpu.clone(), hwnd)? };
    let screen = screen_now();

    let total_frames = WARMUP + samples;
    let d = &gpu.device;
    let ts_pool = unsafe {
        d.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count((samples * 2) as u32),
            None,
        )?
    };
    let ts_cmd_pool = unsafe {
        d.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
            None,
        )?
    };
    let ts_cmds = unsafe {
        d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(ts_cmd_pool)
                .command_buffer_count((samples * 2) as u32),
        )?
    };
    unsafe {
        let stage = vk::PipelineStageFlags2::ALL_COMMANDS;
        for i in 0..samples {
            let q = (i * 2) as u32;
            let c_start = ts_cmds[i * 2];
            d.begin_command_buffer(c_start, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_reset_query_pool(c_start, ts_pool, q, 2);
            d.cmd_write_timestamp2(c_start, stage, ts_pool, q);
            d.end_command_buffer(c_start)?;

            let c_end = ts_cmds[i * 2 + 1];
            d.begin_command_buffer(c_end, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_write_timestamp2(c_end, stage, ts_pool, q + 1);
            d.end_command_buffer(c_end)?;
        }
    }
    let (tx, rx) = mpsc::sync_channel::<(usize, Instant)>(1);
    let clock = Arc::new(Clock::new());
    clock.set_interval(20_000); // 20 ms console clock (50 Hz)
    let title_clock = clock.clone();
    let title = thread::spawn(move || {
        for frame in 0..total_frames {
            let _ = title_clock.wait(0, u32::MAX, 0);
            let t_in = Instant::now();
            if tx.send((frame, t_in)).is_err() {
                break;
            }
        }
    });

    // Observer thread records the exact instant each frame's GPU work completes
    // so end-to-end input-to-screen delay (t_in -> max(t_gpu_done, t_present))
    // is measured identically for both PRESENT_READY=0 and PRESENT_READY=1.
    let (obs_tx, obs_rx) = mpsc::channel::<(usize, vk::Semaphore, u64, Instant, Instant)>();
    let (done_tx, done_rx) = mpsc::channel::<(usize, f64)>();
    let obs_gpu = gpu.clone();
    let observer = thread::spawn(move || {
        while let Ok((frame, obs_sem, work_val, t_in, t_present)) = obs_rx.recv() {
            let wait_res = unsafe {
                obs_gpu.device.wait_semaphores(
                    &vk::SemaphoreWaitInfo::default()
                        .semaphores(&[obs_sem])
                        .values(&[work_val]),
                    10_000_000_000,
                )
            };
            if wait_res.is_ok() {
                let t_gpu_done = Instant::now();
                let t_visible = t_gpu_done.max(t_present);
                let delay_ms = t_visible.saturating_duration_since(t_in).as_secs_f64() * 1e3;
                let _ = done_tx.send((frame, delay_ms));
            }
        }
    });

    let mut frame_dts_ms = Vec::with_capacity(samples);
    let mut last_present = Instant::now();
    let mut start_totals = presenter.totals;
    let mut start_acquire = presenter.acquire_wall;
    let mut start_present = presenter.present_wall;
    let mut submit_wall = Duration::ZERO;

    for _ in 0..total_frames {
        unsafe {
            let mut message: MSG = std::mem::zeroed();
            while PeekMessageW(&mut message, nobody, 0, 0, PM_REMOVE) != 0 {
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
        }
        let (frame, t_in) = rx.recv().context("title thread exited early")?;
        let frame_cpu_start = Instant::now();
        let cpu_ns = cfg.cpu_ms * 1_000_000;
        if frame >= WARMUP {
            let i = frame - WARMUP;
            work.work_val += 1;
            unsafe { work.submit_raw(ts_cmds[i * 2], None, work.work_val)? };
        }
        let mut last_work_sig = (work.work_sem, work.work_val);
        for batch in 0..BATCHES {
            if cpu_ns > 0 {
                let target_ns = (cpu_ns * (batch as u64 + 1)) / BATCHES as u64;
                wait_until(frame_cpu_start + Duration::from_nanos(target_ns));
            }
            let mut after = None;
            if cfg.with_binds && frame % 3 == 2 && batch == BATCHES / 2 {
                after = Some(unsafe { work.bind_waiting()? });
            }
            let cmd = if batch < extra_batches {
                batch_cmd_plus
            } else {
                batch_cmd_base
            };
            let t_sub = Instant::now();
            last_work_sig = unsafe { work.submit_work(cmd, after)? };
            if frame >= WARMUP {
                submit_wall += t_sub.elapsed();
            }
        }
        if frame >= WARMUP {
            let i = frame - WARMUP;
            work.work_val += 1;
            unsafe { work.submit_raw(ts_cmds[i * 2 + 1], None, work.work_val)? };
        }
        let (frame_work_sem, frame_work_val) = last_work_sig;
        unsafe { presenter.blit(source, false)? };
        let now = Instant::now();
        if frame + 1 == WARMUP {
            // Capture exact phase boundary at the end of the last warmup frame
            // (a post-bind catch-up frame, so `HALF_SAMPLES` = 30 covers 10 exact
            // 3-frame cycles with identical start and end phases).
            last_present = now;
            start_totals = presenter.totals;
            start_acquire = presenter.acquire_wall;
            start_present = presenter.present_wall;
            submit_wall = Duration::ZERO;
        } else if frame >= WARMUP {
            frame_dts_ms.push(now.duration_since(last_present).as_secs_f64() * 1e3);
            last_present = now;
            let _ = obs_tx.send((frame, frame_work_sem, frame_work_val, t_in, now));
        }
    }

    drop(obs_tx);
    let _ = title.join();
    let _ = observer.join();
    let input_delays_ms: Vec<f64> = done_rx.into_iter().map(|(_, ms)| ms).collect();

    let end_totals = presenter.totals;
    let end_acquire = presenter.acquire_wall;
    let end_present = presenter.present_wall;

    let mut gpu_ms = 0.0;
    unsafe {
        let _ = gpu.device.device_wait_idle();
        let mut raw_ts = vec![0u64; samples * 2];
        if d.get_query_pool_results(
            ts_pool,
            0,
            &mut raw_ts,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        )
        .is_ok()
        {
            for pair in raw_ts.chunks_exact(2) {
                gpu_ms += crate::metrics::gpu_span(&gpu, [pair[0], pair[1]]).as_secs_f64() * 1e3;
            }
        }
        d.destroy_query_pool(ts_pool, None);
        d.destroy_command_pool(ts_cmd_pool, None);
        drop(presenter);
        DestroyWindow(hwnd);
    }

    Ok(CaseRaw {
        screen,
        frame_dts_ms,
        input_delays_ms,
        gpu_ms,
        present_wait_ms: end_totals
            .submit_wait
            .saturating_sub(start_totals.submit_wait)
            .as_secs_f64()
            * 1e3,
        wsi_acquire_ms: end_acquire
            .saturating_sub(start_acquire)
            .as_secs_f64()
            * 1e3,
        wsi_present_ms: end_present
            .saturating_sub(start_present)
            .as_secs_f64()
            * 1e3,
        submit_ms: submit_wall.as_secs_f64() * 1e3,
    })
}

unsafe fn run_abba(
    work: &mut CalibratedWork,
    source: &crate::image::Image,
    covers: bool,
    shared: i64,
    at_once: i64,
    with_binds: bool,
    target_ms: u32,
    cpu_ms: u64,
) -> Result<(CaseStats, CaseStats)> {
    let cfg = |present_ready| CaseConfig {
        covers,
        shared,
        at_once,
        paced: 1,
        present_ready,
        with_binds,
        target_ms,
        cpu_ms,
    };
    let a1 = unsafe { run_case(work, source, cfg(0), HALF_SAMPLES)? };
    let b1 = unsafe { run_case(work, source, cfg(1), HALF_SAMPLES)? };
    let b2 = unsafe { run_case(work, source, cfg(1), HALF_SAMPLES)? };
    let a2 = unsafe { run_case(work, source, cfg(0), HALF_SAMPLES)? };
    Ok((CaseStats::from_runs(&[a1, a2]), CaseStats::from_runs(&[b1, b2])))
}

#[test]
#[ignore = "GPU card test: verifies double frames before vs after PRESENT_READY at 40, 47, 55, 66 ms"]
fn gpu_frame_pace_before_and_after() -> Result<()> {
    let gpu = Gpu::open()?;
    let switches = [
        Id::FrameGen,
        Id::ScreenShared,
        Id::WindowAtOnce,
        Id::WindowPaced,
        Id::PresentReady,
        Id::BatchAfterPresent,
        Id::SwapchainImages,
        Id::CoreHostBarrier,
    ];
    let saved = switches.map(|id| (id, live::int(id)));
    let mut failures: Vec<String> = Vec::new();
    unsafe {
        let mut work = CalibratedWork::new(gpu.clone())?;
        let source = make_source_image(&gpu, work.pool)?;

        let modes = [
            ("windowed_immediate_binds", false, 0, 1, true),
            ("shared_fullscreen_binds", true, 1, 1, true),
        ];

        for (mode_name, covers, shared, at_once, with_binds) in modes {
            println!(
                "=== {mode_name} (cpu={TITLE_CPU_MS} ms spread, ABBA, {} samples each) ===",
                HALF_SAMPLES * 2
            );
            for target_ms in WORKLOADS_MS {
                let (before, after) = run_abba(
                    &mut work,
                    &source,
                    covers,
                    shared,
                    at_once,
                    with_binds,
                    target_ms,
                    TITLE_CPU_MS,
                )?;
                before.print(&format!("BEFORE {mode_name}"), target_ms);
                after.print(&format!("AFTER  {mode_name}"), target_ms);
                if before.double_frames == 0 {
                    failures.push(format!(
                        "{mode_name} {target_ms} ms baseline reproduced 0 double frames"
                    ));
                }
                if after.double_frames != 0 {
                    failures.push(format!(
                        "{mode_name} {target_ms} ms still had {} double frames after PRESENT_READY=1",
                        after.double_frames
                    ));
                }
                let before_ovh = before.avg_ms - before.gpu_ms;
                let after_ovh = after.avg_ms - after.gpu_ms;
                if after_ovh > before_ovh + 1.0 || after.avg_ms > before.avg_ms * 1.02 {
                    failures.push(format!(
                        "{mode_name} {target_ms} ms overhead/avg grew >2%: before={:.2} (ovh {:+.2}) after={:.2} (ovh {:+.2})",
                        before.avg_ms, before_ovh, after.avg_ms, after_ovh
                    ));
                }
            }
        }

        // Also verify forced FIFO (WINDOW_AT_ONCE=0) has 0 double frames when PRESENT_READY=1.
        println!("=== shared_fullscreen_forced_fifo (47 ms, cpu={TITLE_CPU_MS} ms spread, ABBA) ===");
        let (fifo_before, fifo_after) =
            run_abba(&mut work, &source, true, 1, 0, true, 47, TITLE_CPU_MS)?;
        fifo_before.print("BEFORE shared_forced_fifo", 47);
        fifo_after.print("AFTER  shared_forced_fifo", 47);
        if fifo_before.double_frames == 0 || fifo_after.double_frames != 0 {
            failures.push(format!(
                "shared_forced_fifo doubles before={} after={}",
                fifo_before.double_frames, fifo_after.double_frames
            ));
        }

        drop(source);
        drop(work);
    }
    for (id, val) in saved {
        live::set_for_test(id, val);
    }
    ensure!(failures.is_empty(), "{}", failures.join("; "));
    Ok(())
}

#[test]
#[ignore = "GPU card test: CPU-bound spread-batch pacing (TITLE_CPU_MS = 40, 60, 80 ms, GPU = 47 ms)"]
fn gpu_frame_pace_cpu_bound() -> Result<()> {
    let gpu = Gpu::open()?;
    let switches = [
        Id::FrameGen,
        Id::ScreenShared,
        Id::WindowAtOnce,
        Id::WindowPaced,
        Id::PresentReady,
        Id::BatchAfterPresent,
        Id::SwapchainImages,
        Id::CoreHostBarrier,
    ];
    let saved = switches.map(|id| (id, live::int(id)));
    let mut failures: Vec<String> = Vec::new();
    unsafe {
        let mut work = CalibratedWork::new(gpu.clone())?;
        let source = make_source_image(&gpu, work.pool)?;

        let modes = [
            ("windowed_immediate_binds", false, 0, 1, true),
            ("shared_fullscreen_binds", true, 1, 1, true),
        ];

        for (mode_name, covers, shared, at_once, with_binds) in modes {
            println!(
                "=== CPU-BOUND {mode_name} (gpu=47 ms, spread across cpu_ms, ABBA, {} samples each) ===",
                HALF_SAMPLES * 2
            );
            for cpu_ms in CPU_BOUND_MS {
                let (before, after) = run_abba(
                    &mut work, &source, covers, shared, at_once, with_binds, 47, cpu_ms,
                )?;
                let pct = (after.avg_ms - before.avg_ms) / before.avg_ms.max(0.1) * 100.0;
                before.print(&format!("BEFORE {mode_name} cpu={cpu_ms}ms"), 47);
                after.print(&format!("AFTER  {mode_name} cpu={cpu_ms}ms (avg {pct:+.2}%)"), 47);
                if after.double_frames != 0 {
                    failures.push(format!(
                        "{mode_name} cpu={cpu_ms}ms still had {} double frames after PRESENT_READY=1",
                        after.double_frames
                    ));
                }
                if after.avg_ms > before.avg_ms * 1.02 {
                    failures.push(format!(
                        "{mode_name} cpu={cpu_ms}ms avg grew by {pct:+.2}% (> 2%): before={:.2} after={:.2}",
                        before.avg_ms, after.avg_ms
                    ));
                }
            }
        }

        drop(source);
        drop(work);
    }
    for (id, val) in saved {
        live::set_for_test(id, val);
    }
    ensure!(failures.is_empty(), "{}", failures.join("; "));
    Ok(())
}
