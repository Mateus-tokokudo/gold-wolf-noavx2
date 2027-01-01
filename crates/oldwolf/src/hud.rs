//! Gold Wolf native Vulkan in-game performance overlay (`OLDWOLF_HUD`).
//!
//! Renders directly into the swapchain's native-resolution present pass using
//! a single instanced quad draw call (`vkCmdDraw(6, quads)`). Off by default
//! with zero GPU allocations and negligible CPU cost; toggled live with F3
//! (on/off) and F4 (compact/full, plain F4 only so Alt+F4 is untouched).
//!
//! If the game stalls or freezes (no present for >= 1200 ms), an independent
//! keep-alive thread seamlessly paints the exact same HUD onto a transparent
//! layered overlay aligned to the client top-left so live CPU/VRAM/RAM,
//! pipeline compile progress, stall timer, and F3/F4 hotkeys keep updating
//! even while the game or GPU is blocked, then hides the instant presents resume.

use std::{
    collections::VecDeque,
    ffi::c_void,
    ptr,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use ash::vk;
use windows_sys::Win32::{
    Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM},
    Graphics::Gdi::{
        AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION,
        ClientToScreen, CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS, DeleteDC,
        DeleteObject, GetDC, HBITMAP, HDC, HGDIOBJ, ReleaseDC, SelectObject,
    },
    System::{
        LibraryLoader::{GetModuleHandleW, GetProcAddress},
        SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX},
    },
    UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DispatchMessageW, GetClassNameW, GetClientRect,
        GetForegroundWindow, GetWindowThreadProcessId, IsIconic, IsWindowVisible, MSG, PM_REMOVE,
        PeekMessageW, RegisterClassW, SW_HIDE, SW_SHOWNOACTIVATE, ShowWindow, TranslateMessage,
        ULW_ALPHA, UpdateLayeredWindow, WNDCLASSW, WS_EX_LAYERED, WS_EX_NOACTIVATE,
        WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
    },
};

use crate::{
    gpu::Gpu,
    memory::{Buffer, Placement},
};

/// Live switch menu (Num 0 / F1), drawn in the same HUD quad pass.
pub(crate) mod clock;
mod font;
pub(crate) mod menu;

const HUD_VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_hud.vs.spv"));
const HUD_PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_hud.ps.spv"));
const LOGO_RGBA: &[u8] = include_bytes!("oldwolf_special_logo.rgba");

const MAX_QUADS: usize = 4096;
const HISTORY_FRAMES: usize = 120;
const ROLLING_WINDOW_SECS: f64 = 2.0;
const ALERT_TTL_SECS: u64 = 10;
const SYS_SAMPLE_INTERVAL_MS: u64 = 250;
const STALL_TAKEOVER_MS: u64 = 1200;

const ATLAS_W: u32 = 512;
const ATLAS_H: u32 = 512;
const GLYPH_W: u32 = 5;
const GLYPH_H: u32 = 7;
const CELL_W: u32 = 8;
const CELL_H: u32 = 8;
const ATLAS_COLS: u32 = 16;

const LOGO_SIZE: u32 = 48;
const LOGO_ATLAS_X: u32 = 0;
const LOGO_ATLAS_Y: u32 = 64;

#[link(name = "user32")]
unsafe extern "system" {
    fn GetAsyncKeyState(vkey: i32) -> i16;
}

const VK_SHIFT: i32 = 0x10;
const VK_F3: i32 = 0x72;
const VK_F4: i32 = 0x73;
const VK_CONTROL: i32 = 0x11;
const VK_F7: i32 = 0x76;
const VK_F8: i32 = 0x77;
const VK_MENU: i32 = 0x12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum HudMode {
    Off = 0,
    Compact = 1,
    Full = 2,
}

impl HudMode {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Compact,
            2 => Self::Full,
            _ => Self::Off,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Compact => "compact",
            Self::Full => "full",
        }
    }
}

fn parse_hud_env(raw: Option<&str>) -> HudMode {
    let Some(val) = raw else {
        return HudMode::Off;
    };
    let s = val.trim();
    if s.eq_ignore_ascii_case("compact") || s.eq_ignore_ascii_case("mini") {
        HudMode::Compact
    } else if s == "1"
        || s.eq_ignore_ascii_case("full")
        || s.eq_ignore_ascii_case("on")
        || s.eq_ignore_ascii_case("true")
    {
        HudMode::Full
    } else {
        HudMode::Off
    }
}

static MODE: AtomicU8 = AtomicU8::new(0);
static LAST_ON_MODE: AtomicU8 = AtomicU8::new(HudMode::Full as u8);
static INIT_DONE: OnceLock<()> = OnceLock::new();
static F3_DOWN: AtomicBool = AtomicBool::new(false);
static F4_DOWN: AtomicBool = AtomicBool::new(false);
static F7_DOWN: AtomicBool = AtomicBool::new(false);
static F8_DOWN: AtomicBool = AtomicBool::new(false);
static LAST_HOTKEY_CHECK_MS: AtomicU64 = AtomicU64::new(0);
static LAST_PRESENT_MS: AtomicU64 = AtomicU64::new(0);
static KEEPALIVE_VISIBLE: AtomicBool = AtomicBool::new(false);
static PROCESS_START: OnceLock<Instant> = OnceLock::new();

fn uptime_ms() -> u64 {
    PROCESS_START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn init_mode() {
    INIT_DONE.get_or_init(|| {
        let _ = PROCESS_START.set(Instant::now());
        let initial = parse_hud_env(std::env::var("OLDWOLF_HUD").ok().as_deref());
        MODE.store(initial as u8, Relaxed);
        if initial != HudMode::Off {
            LAST_ON_MODE.store(initial as u8, Relaxed);
            eprintln!(
                "oldwolf hud | initial_mode={} hotkeys=F3(on/off),F4(compact/full)",
                initial.label()
            );
        }
    });
}

pub(crate) fn mode() -> HudMode {
    init_mode();
    HudMode::from_u8(MODE.load(Relaxed))
}

/// True when anything HUD-drawn is on screen: the HUD itself or the menu.
pub(crate) fn is_enabled() -> bool {
    mode() != HudMode::Off || menu::wants_draw() || crate::trainer::draws()
}

pub(crate) fn note_present() {
    init_mode();
    LAST_PRESENT_MS.store(uptime_ms(), Relaxed);
}

fn toggle_on_off() -> HudMode {
    let cur = mode();
    let next = if cur == HudMode::Off {
        let prev = HudMode::from_u8(LAST_ON_MODE.load(Relaxed));
        if prev == HudMode::Off {
            HudMode::Full
        } else {
            prev
        }
    } else {
        LAST_ON_MODE.store(cur as u8, Relaxed);
        HudMode::Off
    };
    MODE.store(next as u8, Relaxed);
    next
}

fn toggle_compact_full() -> HudMode {
    let cur = mode();
    let next = match cur {
        HudMode::Off => HudMode::Compact,
        HudMode::Compact => HudMode::Full,
        HudMode::Full => HudMode::Compact,
    };
    LAST_ON_MODE.store(next as u8, Relaxed);
    MODE.store(next as u8, Relaxed);
    next
}

/// Returns true if `owner` is visible, not minimized, and currently foreground
/// (including Windows' "Ghost" window when the title UI thread is frozen).
pub(crate) fn is_owner_foreground(owner_hwnd: usize) -> bool {
    if owner_hwnd == 0 {
        return false;
    }
    unsafe {
        let owner = owner_hwnd as HWND;
        if IsWindowVisible(owner) == 0 || IsIconic(owner) != 0 {
            return false;
        }
        let fg = GetForegroundWindow();
        if fg.is_null() {
            return false;
        }
        if fg as usize == owner_hwnd {
            return true;
        }
        let mut fg_pid = 0u32;
        GetWindowThreadProcessId(fg, &mut fg_pid);
        if fg_pid == std::process::id() {
            return true;
        }
        let mut class_buf = [0u16; 16];
        let len = GetClassNameW(fg, class_buf.as_mut_ptr(), class_buf.len() as i32);
        if len == 5 && &class_buf[..5] == [b'G' as u16, b'h' as u16, b'o' as u16, b's' as u16, b't' as u16] {
            return true;
        }
        false
    }
}

/// Edge-triggered F3 (on/off) and plain F4 (compact/full, ignoring Alt+F4)
/// polling, gated on window focus and throttled to ~30 Hz.
pub(crate) fn poll_hotkeys(hwnd: usize) {
    init_mode();
    if hwnd == 0 {
        return;
    }
    let now_ms = uptime_ms();
    let prev_ms = LAST_HOTKEY_CHECK_MS.load(Relaxed);
    if now_ms.saturating_sub(prev_ms) < 33 {
        return;
    }
    if LAST_HOTKEY_CHECK_MS
        .compare_exchange(prev_ms, now_ms, Relaxed, Relaxed)
        .is_err()
    {
        return;
    }
    if !is_owner_foreground(hwnd) {
        F3_DOWN.store(false, Relaxed);
        F4_DOWN.store(false, Relaxed);
        // Also forgets a press that was for another program.
        F7_DOWN.store(unsafe { GetAsyncKeyState(VK_F7) } < 0, Relaxed);
        F8_DOWN.store(false, Relaxed);
        menu::poll_keys(false);
        return;
    }
    let alt = unsafe { GetAsyncKeyState(VK_MENU) } < 0;
    let f3 = unsafe { GetAsyncKeyState(VK_F3) } < 0;
    let f4 = !alt && unsafe { GetAsyncKeyState(VK_F4) } < 0;
    let f8 = !alt && unsafe { GetAsyncKeyState(VK_F8) } < 0;
    let was_f3 = F3_DOWN.swap(f3, Relaxed);
    let was_f4 = F4_DOWN.swap(f4, Relaxed);
    let was_f8 = F8_DOWN.swap(f8, Relaxed);
    // The trainer takes F4 for its own menu, so Shift+F3 is the small display then.
    if f3 && !was_f3 {
        let shift = unsafe { GetAsyncKeyState(VK_SHIFT) } < 0;
        let next = if shift { toggle_compact_full() } else { toggle_on_off() };
        eprintln!("oldwolf hud | hotkey=F3 mode={}", next.label());
    }
    if f4 && !was_f4 && !crate::trainer::on() {
        let next = toggle_compact_full();
        eprintln!("oldwolf hud | hotkey=F4 mode={}", next.label());
    }
    if f8 && !was_f8 {
        crate::direct::checkpoints::request_capture();
        eprintln!("oldwolf world profile | hotkey=F8 capture requested");
    }
    // At 18 fps a short press falls between two looks: the lowest bit says there was one.
    // With Ctrl or Shift it is the trainer's.
    let state = unsafe { GetAsyncKeyState(VK_F7) };
    let tapped = !F7_DOWN.swap(state < 0, Relaxed) && (state < 0 || state & 1 != 0);
    if tapped && !alt && [VK_SHIFT, VK_CONTROL].iter().all(|&k| unsafe { GetAsyncKeyState(k) } >= 0)
        && crate::live::on(crate::live::Id::ScreenshotKey)
    {
        crate::shot::ask();
    }
    menu::poll_keys(true);
}

// ---- Telemetry & System Samplers ----

#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct FrameBreakdownMs {
    pub render_gpu: f32,
    pub submit_wait: f32,
    pub fence: f32,
    pub label_wait: f32,
    pub record: f32,
    pub prepare: f32,
    pub gather: f32,
    pub publish: f32,
    pub present: f32,
}

impl FrameBreakdownMs {
    pub(crate) fn from_world_sample(s: &[Duration; 14]) -> Self {
        let ms = |d: Duration| d.as_secs_f64() as f32 * 1000.0;
        Self {
            render_gpu: ms(s[1]),
            record: ms(s[2]),
            submit_wait: ms(s[3]),
            prepare: ms(s[4]),
            fence: ms(s[5]),
            gather: ms(s[6]),
            publish: ms(s[8]),
            present: ms(s[9]) + ms(s[10]) + ms(s[11]) + ms(s[12]),
            label_wait: ms(s[13]),
        }
    }

    pub(crate) fn total(self) -> f32 {
        self.render_gpu
            + self.submit_wait
            + self.fence
            + self.label_wait
            + self.record
            + self.prepare
            + self.gather
            + self.publish
            + self.present
    }

    fn lerp(self, other: Self, alpha: f32) -> Self {
        let b = |a: f32, x: f32| a + (x - a) * alpha;
        Self {
            render_gpu: b(self.render_gpu, other.render_gpu),
            submit_wait: b(self.submit_wait, other.submit_wait),
            fence: b(self.fence, other.fence),
            label_wait: b(self.label_wait, other.label_wait),
            record: b(self.record, other.record),
            prepare: b(self.prepare, other.prepare),
            gather: b(self.gather, other.gather),
            publish: b(self.publish, other.publish),
            present: b(self.present, other.present),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct AlertEvent {
    pub kind: &'static str,
    pub frame: u64,
    pub detail: String,
    pub at: Instant,
}

#[derive(Clone, Default)]
struct TelemetryState {
    frame_seq: u64,
    history: VecDeque<(Instant, f32)>,
    breakdown: FrameBreakdownMs,
    has_breakdown: bool,
    draws_per_frame: u64,
    fallback_per_frame: u64,
    submits_per_frame: u64,
    last_native_draws: u64,
    last_fallback_draws: u64,
    alert: Option<AlertEvent>,
    cpu_us_on: Vec<u64>,
    gpu_us_on: Vec<u64>,
    cpu_us_off: Vec<u64>,
    last_cost_log: Option<Instant>,
}

static TELEMETRY: OnceLock<Mutex<TelemetryState>> = OnceLock::new();

fn telemetry() -> &'static Mutex<TelemetryState> {
    TELEMETRY.get_or_init(|| Mutex::new(TelemetryState::default()))
}

pub(crate) fn record_frame(
    frame_seq: u64,
    wall: Duration,
    sample: [Duration; 14],
    submits: u64,
) {
    let wall_ms = (wall.as_secs_f64() * 1000.0) as f32;
    let now = Instant::now();
    let native_total = crate::status::NATIVE_DRAWS.load(Relaxed);
    let fallback_total = crate::status::FALLBACK_DRAWS.load(Relaxed);
    let bd = FrameBreakdownMs::from_world_sample(&sample);
    menu::note_frame(wall_ms, &bd);

    let mut st = telemetry().lock().unwrap_or_else(|e| e.into_inner());
    st.frame_seq = frame_seq;
    if st.history.len() >= HISTORY_FRAMES {
        st.history.pop_front();
    }
    st.history.push_back((now, wall_ms));
    st.breakdown = if st.has_breakdown {
        st.breakdown.lerp(bd, 0.25)
    } else {
        st.has_breakdown = true;
        bd
    };
    st.draws_per_frame = native_total.saturating_sub(st.last_native_draws);
    st.fallback_per_frame = fallback_total.saturating_sub(st.last_fallback_draws);
    st.last_native_draws = native_total;
    st.last_fallback_draws = fallback_total;
    st.submits_per_frame = submits;
}

pub(crate) fn note_alert(kind: &'static str, frame: u64, detail: impl Into<String>) {
    let mut st = telemetry().lock().unwrap_or_else(|e| e.into_inner());
    st.alert = Some(AlertEvent {
        kind,
        frame,
        detail: detail.into(),
        at: Instant::now(),
    });
}

pub(crate) fn record_cost(enabled: bool, cpu_us: u64, gpu_us: Option<u64>) {
    let mut st = telemetry().lock().unwrap_or_else(|e| e.into_inner());
    if enabled {
        st.cpu_us_on.push(cpu_us);
        if let Some(g) = gpu_us {
            st.gpu_us_on.push(g);
        }
    } else {
        st.cpu_us_off.push(cpu_us);
    }
    let now = Instant::now();
    let due = st
        .last_cost_log
        .is_none_or(|prev| now.duration_since(prev) >= Duration::from_secs(10));
    if !due {
        return;
    }
    st.last_cost_log = Some(now);
    let pct = |v: &mut Vec<u64>| -> Option<(f64, f64, usize)> {
        if v.is_empty() {
            return None;
        }
        v.sort_unstable();
        let n = v.len();
        let p50 = v[(n * 50).div_ceil(100) - 1] as f64 / 1000.0;
        let p99 = v[(n * 99).div_ceil(100) - 1] as f64 / 1000.0;
        v.clear();
        Some((p50, p99, n))
    };
    if let Some((cp50, cp99, cn)) = pct(&mut st.cpu_us_on) {
        let gpu_str = match pct(&mut st.gpu_us_on) {
            Some((gp50, gp99, gn)) => {
                format!("gpu_p50/p99_ms={gp50:.3}/{gp99:.3} gpu_samples={gn}")
            }
            None => "gpu_p50/p99_ms=n/a".into(),
        };
        println!(
            "oldwolf hud cost | state=on mode={} cpu_samples={cn} cpu_p50/p99_ms={cp50:.3}/{cp99:.3} {gpu_str}",
            mode().label()
        );
    }
    if let Some((cp50, cp99, cn)) = pct(&mut st.cpu_us_off) {
        println!(
            "oldwolf hud cost | state=off cpu_samples={cn} cpu_p50/p99_ms={cp50:.4}/{cp99:.4} gpu_p50/p99_ms=0.000/0.000"
        );
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct FrameStats {
    pub fps_avg: f32,
    pub fps_1_low: f32,
    pub fps_01_low: f32,
    pub p50_ms: f32,
    pub p99_ms: f32,
    pub max_ms: f32,
}

pub(crate) fn compute_frame_stats(samples_ms: &[f32]) -> FrameStats {
    if samples_ms.is_empty() {
        return FrameStats::default();
    }
    let mut sorted: Vec<f32> = samples_ms
        .iter()
        .copied()
        .filter(|x| x.is_finite() && *x > 0.0)
        .collect();
    if sorted.is_empty() {
        return FrameStats::default();
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let sum: f32 = sorted.iter().sum();
    let avg_ms = sum / n as f32;
    let pick = |pct: usize| -> f32 {
        let idx = ((n * pct).div_ceil(100)).saturating_sub(1).min(n - 1);
        sorted[idx]
    };
    let p50 = pick(50);
    let p99 = pick(99);
    let idx_999 = ((n * 999).div_ceil(1000)).saturating_sub(1).min(n - 1);
    let p999 = sorted[idx_999];
    let max_ms = sorted[n - 1];
    let to_fps = |ms: f32| if ms > 0.001 { 1000.0 / ms } else { 0.0 };
    FrameStats {
        fps_avg: to_fps(avg_ms),
        fps_1_low: to_fps(p99),
        fps_01_low: to_fps(p999),
        p50_ms: p50,
        p99_ms: p99,
        max_ms,
    }
}

// ---- Per-Core CPU + System RAM + GPU/VRAM Sampler (throttled to 4 Hz) ----

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SystemProcessorPerformanceInformation {
    idle_time: i64,
    kernel_time: i64,
    user_time: i64,
    dpc_time: i64,
    interrupt_time: i64,
    interrupt_count: u32,
    _pad: u32,
}

type NtQuerySystemInformationFn =
    unsafe extern "system" fn(u32, *mut c_void, u32, *mut u32) -> i32;

fn nt_query_system_info() -> Option<NtQuerySystemInformationFn> {
    static FN: OnceLock<Option<NtQuerySystemInformationFn>> = OnceLock::new();
    *FN.get_or_init(|| unsafe {
        let name: Vec<u16> = "ntdll.dll\0".encode_utf16().collect();
        let h = GetModuleHandleW(name.as_ptr());
        if h.is_null() {
            return None;
        }
        let proc = GetProcAddress(h, b"NtQuerySystemInformation\0".as_ptr());
        proc.map(|p| std::mem::transmute(p))
    })
}

fn cpu_brand_string() -> String {
    static BRAND: OnceLock<String> = OnceLock::new();
    BRAND
        .get_or_init(|| {
            #[cfg(target_arch = "x86_64")]
            {
                let mut bytes = [0u8; 48];
                let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
                if max_ext >= 0x8000_0004 {
                    for (i, leaf) in [0x8000_0002u32, 0x8000_0003, 0x8000_0004].iter().enumerate() {
                        let r = core::arch::x86_64::__cpuid(*leaf);
                        let off = i * 16;
                        bytes[off..off + 4].copy_from_slice(&r.eax.to_le_bytes());
                        bytes[off + 4..off + 8].copy_from_slice(&r.ebx.to_le_bytes());
                        bytes[off + 8..off + 12].copy_from_slice(&r.ecx.to_le_bytes());
                        bytes[off + 12..off + 16].copy_from_slice(&r.edx.to_le_bytes());
                    }
                    let raw = String::from_utf8_lossy(&bytes);
                    let cleaned = raw
                        .trim_matches('\0')
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ");
                    if !cleaned.is_empty() {
                        return cleaned;
                    }
                }
            }
            "CPU".into()
        })
        .clone()
}

struct SysSampler {
    last_sample: Option<Instant>,
    prev_cores: Vec<SystemProcessorPerformanceInformation>,
    prev_gpu_busy_ns: u64,
    gpu_busy_pct: f32,
    card: CardShare,
    skips: (u64, Option<Instant>),
    cpu_mhz: (u32, u32),
    gpu_name: String,
    cpu_name: String,
    vram_used_bytes: u64,
    vram_budget_bytes: u64,
    tex_vram_bytes: u64,
    tex_host_bytes: u64,
    rt_bytes: u64,
    cpu_total_pct: f32,
    cpu_cores_pct: Vec<f32>,
    app_ram_bytes: u64,
    sys_ram_used_bytes: u64,
    sys_ram_total_bytes: u64,
}

impl SysSampler {
    fn new(gpu: &Gpu) -> Self {
        let gpu_name = gpu
            .properties
            .device_name_as_c_str()
            .ok()
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_else(|| "VULKAN GPU".into());
        let core_count = std::thread::available_parallelism().map_or(1, |n| n.get());
        Self {
            last_sample: None,
            prev_cores: Vec::new(),
            prev_gpu_busy_ns: 0,
            gpu_busy_pct: 0.0,
            card: CardShare::default(),
            skips: (0, None),
            cpu_mhz: (0, 0),
            gpu_name,
            // "Intel(R) Core(TM) i5-9600K CPU @ 3.70GHz": the clock has its own place.
            cpu_name: cpu_brand_string().split(" CPU").next().unwrap_or_default().replace("(R)", "").replace("(TM)", ""),
            vram_used_bytes: 0,
            vram_budget_bytes: 0,
            tex_vram_bytes: 0,
            tex_host_bytes: 0,
            rt_bytes: 0,
            cpu_total_pct: 0.0,
            cpu_cores_pct: vec![0.0; core_count],
            app_ram_bytes: 0,
            sys_ram_used_bytes: 0,
            sys_ram_total_bytes: 0,
        }
    }

    fn refresh_if_due(&mut self, gpu: &Gpu) {
        let now = Instant::now();
        if let Some(prev) = self.last_sample
            && now.duration_since(prev) < Duration::from_millis(SYS_SAMPLE_INTERVAL_MS)
        {
            return;
        }
        let busy = crate::status::GPU_BUSY_NS.load(Relaxed);
        if let Some(prev) = self.last_sample {
            let share = gpu_busy_share(busy.saturating_sub(self.prev_gpu_busy_ns), now.duration_since(prev));
            self.gpu_busy_pct = if self.gpu_busy_pct > 0.0 { 0.75 * self.gpu_busy_pct + 0.25 * share } else { share };
        }
        self.prev_gpu_busy_ns = busy;
        let frame = telemetry().lock().unwrap_or_else(|e| e.into_inner()).frame_seq;
        self.card.note(frame, busy, crate::status::GPU_IDLE_NS.load(Relaxed), now);
        self.cpu_mhz = clock::mhz();
        let skipped = skipped_work();
        if skipped > self.skips.0 {
            self.skips = (skipped, Some(now));
        }
        self.last_sample = Some(now);

        if let Some((heap, _)) = gpu.primary_vram() {
            if let Some((usage, budget)) = gpu.driver_usage_and_budget(heap) {
                self.vram_used_bytes = usage;
                self.vram_budget_bytes = budget;
            } else {
                self.vram_budget_bytes = gpu.memory.memory_heaps[heap as usize].size;
            }
        }
        let (sampled_local, sampled_host) = crate::image::budget_image_bytes(false);
        let (targets_local, targets_host) = crate::image::budget_image_bytes(true);
        let [[_, copied_local_b], [_, copied_host_b]] = crate::image::copied_image_stats();
        self.tex_vram_bytes = sampled_local.max(copied_local_b);
        self.tex_host_bytes = sampled_host.max(copied_host_b);
        self.rt_bytes = targets_local + targets_host;

        self.app_ram_bytes = crate::pipeline_cache::process_private_bytes().unwrap_or(0);
        let mut ms = MEMORYSTATUSEX {
            dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        if unsafe { GlobalMemoryStatusEx(&mut ms) } != 0 {
            self.sys_ram_total_bytes = ms.ullTotalPhys;
            self.sys_ram_used_bytes = ms.ullTotalPhys.saturating_sub(ms.ullAvailPhys);
        }

        if let Some(query) = nt_query_system_info() {
            let n = self.cpu_cores_pct.len().max(1);
            let mut cur = vec![SystemProcessorPerformanceInformation::default(); n];
            let mut ret_len = 0u32;
            let status = unsafe {
                query(
                    8,
                    cur.as_mut_ptr().cast(),
                    (cur.len() * std::mem::size_of::<SystemProcessorPerformanceInformation>()) as u32,
                    &mut ret_len,
                )
            };
            if status >= 0 {
                let count = (ret_len as usize
                    / std::mem::size_of::<SystemProcessorPerformanceInformation>())
                .min(cur.len());
                cur.truncate(count);
                if self.prev_cores.len() == cur.len() && !cur.is_empty() {
                    let mut sum_busy = 0.0f32;
                    self.cpu_cores_pct.resize(cur.len(), 0.0);
                    for (i, (p, c)) in self.prev_cores.iter().zip(&cur).enumerate() {
                        let d_idle = c.idle_time.saturating_sub(p.idle_time).max(0) as f64;
                        let d_kern = c.kernel_time.saturating_sub(p.kernel_time).max(0) as f64;
                        let d_user = c.user_time.saturating_sub(p.user_time).max(0) as f64;
                        let total = d_kern + d_user;
                        let busy = (total - d_idle).max(0.0);
                        let pct = if total > 0.0 {
                            (100.0 * busy / total).clamp(0.0, 100.0) as f32
                        } else {
                            0.0
                        };
                        self.cpu_cores_pct[i] = pct;
                        sum_busy += pct;
                    }
                    self.cpu_total_pct = sum_busy / cur.len() as f32;
                }
                self.prev_cores = cur;
            }
        }
    }
}

/// What the card worked and waited in a frame, over about a second.
#[derive(Clone, Copy, Default)]
struct CardShare {
    from: Option<(Instant, u64, u64, u64)>,
    work_ms: f32,
    wait_ms: f32,
}

impl CardShare {
    fn note(&mut self, frame: u64, busy: u64, idle: u64, now: Instant) {
        let Some((at, first, busy_then, idle_then)) = self.from else {
            self.from = Some((now, frame, busy, idle));
            return;
        };
        if now.duration_since(at) < Duration::from_secs(1) || frame <= first {
            return;
        }
        let ms = |a: u64, b: u64| (a.saturating_sub(b) as f64 / 1e6 / (frame - first) as f64) as f32;
        (self.work_ms, self.wait_ms) = (ms(busy, busy_then), ms(idle, idle_then));
        self.from = Some((now, frame, busy, idle));
    }
}

fn skipped_work() -> u64 {
    crate::status::SKIPPED_DRAWS.load(Relaxed)
        + crate::status::SKIPPED_DISPATCHES.load(Relaxed)
        + crate::status::SKIPPED_INDIRECT.load(Relaxed)
        + crate::status::SKIPPED_MESH.load(Relaxed)
        + crate::status::SKIPPED_BACKING.load(Relaxed)
}

/// Per cent of the time in which the card worked. Work of a frame is counted
/// when it retires, so a short stretch can show more than there was time.
fn gpu_busy_share(busy_ns: u64, time: Duration) -> f32 {
    let time = time.as_nanos() as f64;
    if time > 0.0 { (100.0 * busy_ns as f64 / time).clamp(0.0, 100.0) as f32 } else { 0.0 }
}

// ---- Snapshot Passed to Pure Quad Builder ----

#[derive(Clone, Debug)]
pub(crate) struct HudSnapshot {
    pub mode: HudMode,
    pub width: u32,
    pub height: u32,
    pub frame_seq: u64,
    pub stall_secs: Option<f32>,
    pub stats_2s: FrameStats,
    pub history_ms: Vec<f32>,
    pub breakdown: FrameBreakdownMs,
    pub pipelines_ready: u64,
    pub pipelines_not_native: u64,
    pub pipelines_compiling: u64,
    pub draws_per_frame: u64,
    pub fallback_per_frame: u64,
    pub submits_per_frame: u64,
    pub skipped_work: u64,
    pub ambient_hits: (u64, u64, u64),
    pub gpu_name: String,
    pub gpu_busy_pct: f32,
    pub vram_used_bytes: u64,
    pub vram_budget_bytes: u64,
    pub tex_vram_bytes: u64,
    pub tex_host_bytes: u64,
    pub rt_bytes: u64,
    /// Work and wait of the card in a frame.
    pub card_ms: (f32, f32),
    /// Now and nominal.
    pub cpu_mhz: (u32, u32),
    pub cpu_name: String,
    pub cpu_total_pct: f32,
    pub cpu_cores_pct: Vec<f32>,
    pub app_ram_bytes: u64,
    pub sys_ram_used_bytes: u64,
    pub sys_ram_total_bytes: u64,
    pub alert: Option<(String, u64)>,
}

fn capture_snapshot(
    mode: HudMode,
    extent: vk::Extent2D,
    sys: &SysSampler,
    stall_secs: Option<f32>,
) -> HudSnapshot {
    let now = Instant::now();
    let st = telemetry().lock().unwrap_or_else(|e| e.into_inner());
    let history_ms: Vec<f32> = st.history.iter().map(|(_, ms)| *ms).collect();
    let window_2s: Vec<f32> = st
        .history
        .iter()
        .filter(|(t, _)| now.duration_since(*t).as_secs_f64() <= ROLLING_WINDOW_SECS)
        .map(|(_, ms)| *ms)
        .collect();
    let stats_2s = if window_2s.is_empty() {
        compute_frame_stats(&history_ms)
    } else {
        compute_frame_stats(&window_2s)
    };
    let alert = st.alert.as_ref().and_then(|a| {
        let elapsed = now.duration_since(a.at).as_secs();
        if elapsed < ALERT_TTL_SECS {
            Some((
                format!(
                    "! {} F#{} {} ({}S)",
                    a.kind,
                    a.frame,
                    a.detail,
                    ALERT_TTL_SECS - elapsed
                ),
                ALERT_TTL_SECS - elapsed,
            ))
        } else {
            None
        }
    });
    let (frame_seq, breakdown, draws_per_frame, fallback_per_frame, submits_per_frame) = (
        st.frame_seq,
        st.breakdown,
        st.draws_per_frame,
        st.fallback_per_frame,
        st.submits_per_frame,
    );
    drop(st);

    let [compiling, _] = crate::status::making();
    // Only while work is being left out, not for ever after the first time.
    let skipped = if sys.skips.1.is_some_and(|at| now.duration_since(at) < Duration::from_secs(10)) { sys.skips.0 } else { 0 };

    HudSnapshot {
        mode,
        width: extent.width,
        height: extent.height,
        frame_seq,
        stall_secs,
        stats_2s,
        history_ms,
        breakdown,
        pipelines_ready: crate::status::PIPELINES.load(Relaxed),
        pipelines_not_native: crate::status::PIPELINE_MISSES.load(Relaxed),
        pipelines_compiling: compiling,
        draws_per_frame,
        fallback_per_frame,
        submits_per_frame,
        skipped_work: skipped,
        ambient_hits: crate::direct::ambient::hit_totals(),
        gpu_name: sys.gpu_name.clone(),
        gpu_busy_pct: sys.gpu_busy_pct,
        vram_used_bytes: sys.vram_used_bytes,
        vram_budget_bytes: sys.vram_budget_bytes,
        tex_vram_bytes: sys.tex_vram_bytes,
        tex_host_bytes: sys.tex_host_bytes,
        rt_bytes: sys.rt_bytes,
        card_ms: (sys.card.work_ms, sys.card.wait_ms),
        cpu_mhz: sys.cpu_mhz,
        cpu_name: sys.cpu_name.clone(),
        cpu_total_pct: sys.cpu_total_pct,
        cpu_cores_pct: sys.cpu_cores_pct.clone(),
        app_ram_bytes: sys.app_ram_bytes,
        sys_ram_used_bytes: sys.sys_ram_used_bytes,
        sys_ram_total_bytes: sys.sys_ram_total_bytes,
        alert,
    }
}

// ---- GPU Quad Layout & RGBA8 Font + Real Logo Atlas ----

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HudQuad {
    pub rect: [f32; 4],
    pub uv: [f32; 4],
    pub rgba: u32,
    pub pad: [u32; 3],
}

const fn rgba(r: u8, g: u8, b: u8, a: u8) -> u32 {
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
}

// Gold Wolf Palette
const COL_BG: u32 = rgba(10, 12, 18, 226);
const COL_BG_WELL: u32 = rgba(6, 8, 13, 235);
const COL_SHADOW: u32 = rgba(0, 0, 0, 140);
const COL_GOLD: u32 = rgba(245, 197, 66, 255);
const COL_GOLD_DIM: u32 = rgba(196, 154, 44, 210);
const COL_GOLD_LINE: u32 = rgba(168, 132, 38, 115);
const COL_TEXT: u32 = rgba(235, 240, 248, 255);
const COL_MUTED: u32 = rgba(148, 163, 184, 255);
const COL_LABEL: u32 = rgba(125, 211, 252, 255);
const COL_GREEN: u32 = rgba(74, 222, 128, 255);
const COL_AMBER: u32 = rgba(251, 191, 36, 255);
const COL_RED: u32 = rgba(248, 113, 113, 255);
const COL_ALERT_BG: u32 = rgba(175, 24, 36, 240);
const COL_ALERT_BORDER: u32 = rgba(255, 96, 96, 255);
const COL_WHITE: u32 = rgba(255, 255, 255, 255);

// 9 Breakdown Colors
const BD_GPU: u32 = rgba(56, 189, 248, 255);

fn glyph_rows(ch: u8) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        b' ' => [0, 0, 0, 0, 0, 0, 0],
        b'!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        b'#' => [0b01010, 0b11111, 0b01010, 0b01010, 0b11111, 0b01010, 0b00000],
        b'%' => [0b11001, 0b11010, 0b00100, 0b00100, 0b01011, 0b10011, 0b00000],
        b'(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        b')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        b'+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        b',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00100, 0b01000],
        b'-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        b'.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00110],
        b'/' => [0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0b00000],
        b'0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        b'1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        b'3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        b'4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        b'5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        b'6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        b'7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        b'8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        b'9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        b':' => [0b00000, 0b00110, 0b00110, 0b00000, 0b00110, 0b00110, 0b00000],
        b'<' => [0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010],
        b'=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        b'>' => [0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000],
        b'?' => [0b01110, 0b10001, 0b00010, 0b00100, 0b00100, 0b00000, 0b00100],
        b'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        b'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        b'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        b'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        b'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        b'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        b'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        b'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        b'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        b'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        b'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        b'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        b'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        b'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        b'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        b'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        b'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        b'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        b'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        b'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        b'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        b'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        b'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        b'[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110],
        b']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110],
        b'_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        b'|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        _ => [0b00000, 0b01110, 0b01010, 0b01010, 0b01010, 0b01110, 0b00000],
    }
}

/// Shared 512x512 RGBA8 atlas:
/// - Rows 0..48: crisp 5x7 ASCII glyphs stored as `(255, 255, 255, 255)` for tinting.
/// - Rows 64..112, cols 0..48: full-color metallic gold OldWolf Special logo.
/// - Rows 128..512: the menu's font (`font`).
fn atlas_rgba() -> &'static [u8] {
    static ATLAS: OnceLock<Vec<u8>> = OnceLock::new();
    ATLAS.get_or_init(|| {
        let mut pix = vec![0u8; (ATLAS_W * ATLAS_H * 4) as usize];
        for code in 0x20u8..0x80u8 {
            let idx = (code - 0x20) as u32;
            let gx = (idx % ATLAS_COLS) * CELL_W;
            let gy = (idx / ATLAS_COLS) * CELL_H;
            let rows = glyph_rows(code);
            for (ry, &bits) in rows.iter().enumerate() {
                for rx in 0..GLYPH_W {
                    if (bits >> (GLYPH_W - 1 - rx)) & 1 != 0 {
                        let off = (((gy + ry as u32) * ATLAS_W + (gx + rx)) * 4) as usize;
                        pix[off..off + 4].copy_from_slice(&[255, 255, 255, 255]);
                    }
                }
            }
        }
        if LOGO_RGBA.len() == (LOGO_SIZE * LOGO_SIZE * 4) as usize {
            for ry in 0..LOGO_SIZE {
                let src_off = (ry * LOGO_SIZE * 4) as usize;
                let dst_off = (((LOGO_ATLAS_Y + ry) * ATLAS_W + LOGO_ATLAS_X) * 4) as usize;
                let row_bytes = (LOGO_SIZE * 4) as usize;
                pix[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&LOGO_RGBA[src_off..src_off + row_bytes]);
            }
        }
        font::into_atlas(&mut pix);
        pix
    })
}

struct QuadWriter<'a> {
    out: &'a mut Vec<HudQuad>,
}

impl<'a> QuadWriter<'a> {
    fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: u32) {
        if w <= 0.0 || h <= 0.0 || self.out.len() >= MAX_QUADS {
            return;
        }
        self.out.push(HudQuad {
            rect: [x, y, x + w, y + h],
            uv: [-1.0, 0.0, 0.0, 0.0],
            rgba: color,
            pad: [0; 3],
        });
    }

    fn border(&mut self, x: f32, y: f32, w: f32, h: f32, t: f32, color: u32) {
        self.rect(x, y, w, t, color);
        self.rect(x, y + h - t, w, t, color);
        self.rect(x, y + t, t, h - 2.0 * t, color);
        self.rect(x + w - t, y + t, t, h - 2.0 * t, color);
    }

    fn sprite(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        ax: u32,
        ay: u32,
        aw: u32,
        ah: u32,
        color: u32,
    ) {
        if self.out.len() >= MAX_QUADS {
            return;
        }
        let iw = 1.0 / ATLAS_W as f32;
        let ih = 1.0 / ATLAS_H as f32;
        self.out.push(HudQuad {
            rect: [x, y, x + w, y + h],
            uv: [
                ax as f32 * iw,
                ay as f32 * ih,
                (ax + aw) as f32 * iw,
                (ay + ah) as f32 * ih,
            ],
            rgba: color,
            pad: [0; 3],
        });
    }

    fn wolf_logo(&mut self, x: f32, y: f32, size: f32) {
        self.sprite(
            x,
            y,
            size,
            size,
            LOGO_ATLAS_X,
            LOGO_ATLAS_Y,
            LOGO_SIZE,
            LOGO_SIZE,
            COL_WHITE,
        );
    }

    fn text(&mut self, x: f32, y: f32, scale: f32, color: u32, s: &str) -> f32 {
        let mut cx = x;
        let adv = (GLYPH_W as f32 + 1.0) * scale;
        let gw = GLYPH_W as f32 * scale;
        let gh = GLYPH_H as f32 * scale;
        for b in s.bytes() {
            let ch = if (0x20..0x80).contains(&b) { b } else { b'?' };
            if ch != b' ' {
                let idx = (ch - 0x20) as u32;
                let ax = (idx % ATLAS_COLS) * CELL_W;
                let ay = (idx / ATLAS_COLS) * CELL_H;
                self.sprite(cx, y, gw, gh, ax, ay, GLYPH_W, GLYPH_H, color);
            }
            cx += adv;
        }
        cx
    }
}

fn fps_color(fps: f32) -> u32 {
    if fps >= 29.0 {
        COL_GREEN
    } else if fps >= 15.0 {
        COL_AMBER
    } else {
        COL_RED
    }
}

fn fmt_gb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn fmt_count_short(n: u64) -> String {
    if n >= 10_000 {
        format!("{:.1}K", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}

fn truncate(s: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(max_chars.min(s.len()));
    for ch in s.chars().take(max_chars) {
        out.push(ch);
    }
    out
}

/// Pure layout function: turns a `HudSnapshot` into GPU quads at native output
/// pixel coordinates. Returns the bounding box `(x0, y0, x1, y1)` of the HUD.
pub(crate) fn build_hud_quads(snap: &HudSnapshot, out: &mut Vec<HudQuad>) -> [f32; 4] {
    let mut bounds = build_hud_body(snap, out);
    let had_hud = !out.is_empty();
    if let Some(m) = menu::draw_all(&mut QuadWriter { out }, snap.width, snap.height, &menu::Vitals::of(snap)) {
        bounds = if had_hud {
            [bounds[0].min(m[0]), bounds[1].min(m[1]), bounds[2].max(m[2]), bounds[3].max(m[3])]
        } else {
            m
        };
    }
    let had = !out.is_empty();
    if let Some(m) = draw_trainer(&mut QuadWriter { out }, snap.width as f32, snap.height as f32) {
        bounds = if had {
            [bounds[0].min(m[0]), bounds[1].min(m[1]), bounds[2].max(m[2]), bounds[3].max(m[3])]
        } else {
            m
        };
    }
    bounds
}

/// Where the trainer's parts go. It lays them out for a screen of 16:9 and as
/// parts of it: other shapes would stretch the boxes and not the letters, and in
/// a small window the letters are too small to read.
struct TrainerPlace {
    width: f32,
    height: f32,
    /// How much larger than it asks for.
    k: f32,
}

impl TrainerPlace {
    /// Its menu, from the top of the title to the bottom of 16 rows, its left edge and its top.
    const MENU: [f32; 3] = [0.695, 0.715, 0.085];

    fn of(width: f32, height: f32) -> Self {
        let [high, left, _] = Self::MENU;
        let widest = width * 0.94 / ((1.0 - left) * height * 16.0 / 9.0);
        Self { width, height, k: (1000.0 / height).max(1.0).min(0.95 / high).min(widest) }
    }

    /// Pixels of a length along x and of one along y.
    fn size(&self, w: f32, h: f32) -> (f32, f32) {
        (w * self.height * 16.0 / 9.0 * self.k, h * self.height * self.k)
    }

    fn at(&self, x: f32, y: f32) -> (f32, f32) {
        let [high, _, top] = Self::MENU;
        if x < 0.5 {
            return self.size(x, y); // what it says at the top left
        }
        let (from_right, down) = self.size(1.0 - x, y - top);
        (self.width - from_right, top.min(1.0 - high * self.k - 0.01) * self.height + down)
    }
}

/// The trainer's pink in our gold; white letters stay readable on the chosen row.
fn trainer_color(color: u32) -> u32 {
    match (color & 0xFF_FFFF, color >> 24) {
        (0x99_48EC, 255) => COL_GOLD,
        (0x99_48EC, a) => rgba(150, 112, 24, a as u8),
        _ => color,
    }
}

/// The menu of the test trainer, in our font.
fn draw_trainer(q: &mut QuadWriter, width: f32, height: f32) -> Option<[f32; 4]> {
    let mut bounds: Option<[f32; 4]> = None;
    let place = TrainerPlace::of(width, height);
    crate::trainer::each_item(|[x, y, w, h], color, text| {
        let (x, y) = place.at(x, y);
        let (w, h) = place.size(w, h);
        let color = trainer_color(color.swap_bytes());
        let to = match text {
            None => {
                q.rect(x, y, w, h, color);
                [x, y, x + w, y + h]
            }
            Some(t) => {
                let size = place.size(0.0, t.height).1;
                let face = match (t.bold, size < 19.0) {
                    (true, _) => font::Face::Bold,
                    (false, true) => font::Face::Small,
                    (false, false) => font::Face::Body,
                };
                let k = size / font::line_height(face);
                let x = x - font::width(face, t.text) * k * 0.5 * t.align.clamp(0, 2) as f32;
                [x, y, q.say(face, x, y, k, color, t.text), y + size]
            }
        };
        let b = bounds.get_or_insert(to);
        *b = [b[0].min(to[0]), b[1].min(to[1]), b[2].max(to[2]), b[3].max(to[3])];
    });
    bounds.map(|b| [b[0].max(0.0), b[1].max(0.0), b[2].min(width), b[3].min(height)])
}

fn build_hud_body(snap: &HudSnapshot, out: &mut Vec<HudQuad>) -> [f32; 4] {
    out.clear();
    if snap.mode == HudMode::Off || snap.width == 0 || snap.height == 0 {
        return [0.0; 4];
    }
    let ui = if snap.height >= 1800 { 2.0f32 } else { 1.0f32 };
    let margin = 12.0 * ui;
    let mut q = QuadWriter { out };

    if snap.mode == HudMode::Compact {
        // Sleek, tiny single-row Gold Wolf pill + 5px stacked breakdown strip.
        let panel_w = (336.0 * ui).min((snap.width as f32) - 2.0 * margin);
        let has_alert = snap.alert.is_some();
        let panel_h = (24.0 + if has_alert { 17.0 } else { 0.0 }) * ui;
        let x0 = margin;
        let y0 = margin;

        q.rect(x0 + 2.0 * ui, y0 + 2.0 * ui, panel_w, panel_h, COL_SHADOW);
        q.rect(x0, y0, panel_w, panel_h, COL_BG);
        q.border(x0, y0, panel_w, panel_h, ui, COL_GOLD_DIM);
        q.rect(x0, y0, panel_w, 2.0 * ui, COL_GOLD);

        let ix = x0 + 6.0 * ui;
        let iy = y0 + 5.0 * ui;
        q.wolf_logo(ix, iy, 16.0 * ui);

        let tx = ix + 20.0 * ui;
        if let Some(stall) = snap.stall_secs {
            let s = format!(
                "STALL {:4.1}S | CPU {:2.0}% | PIPE {}/{} | RAM {:.1}G",
                stall,
                snap.cpu_total_pct,
                fmt_count_short(snap.pipelines_ready),
                snap.pipelines_compiling,
                fmt_gb(snap.app_ram_bytes),
            );
            q.text(tx, iy + 4.0 * ui, ui, COL_AMBER, &truncate(&s, 50));
        } else {
            let fps_s = format!("{:>3.0} FPS", snap.stats_2s.fps_avg);
            let mut cx = q.text(
                tx,
                iy + 3.0 * ui,
                1.2 * ui,
                fps_color(snap.stats_2s.fps_avg),
                &fps_s,
            );
            cx += 6.0 * ui;
            let mut info = format!(
                "{:4.1}MS | GPU {:4.1} {:3.0}% | {:4.2} GHZ",
                snap.stats_2s.p50_ms,
                snap.card_ms.0,
                snap.gpu_busy_pct,
                snap.cpu_mhz.0 as f32 / 1000.0,
            );
            if snap.skipped_work != 0 {
                info.push_str(&format!(" SKP {}", snap.skipped_work));
            }
            if let Some(shown) = crate::frame_gen::shown_fps() {
                info.insert_str(0, &format!("{shown:.0} SHOWN | "));
            }
            q.text(cx, iy + 4.0 * ui, ui, COL_TEXT, &truncate(&info, 40));
        }

        if let Some((ref text, _)) = snap.alert {
            let ay = y0 + 23.0 * ui;
            q.rect(x0 + 4.0 * ui, ay, panel_w - 8.0 * ui, 14.0 * ui, COL_ALERT_BG);
            q.border(x0 + 4.0 * ui, ay, panel_w - 8.0 * ui, 14.0 * ui, ui, COL_ALERT_BORDER);
            q.text(x0 + 7.0 * ui, ay + 3.5 * ui, ui, COL_WHITE, &truncate(text, 52));
        }
        return [x0, y0, x0 + panel_w + 2.0 * ui, y0 + panel_h + 2.0 * ui];
    }

    // ---- FULL GOLD WOLF OVERLAY ----
    let pad = 10.0 * ui;
    let panel_w = (468.0 * ui).min((snap.width as f32) - 2.0 * margin);
    let inner_x = margin + pad;
    let inner_w = panel_w - 2.0 * pad;
    let has_alert = snap.alert.is_some();
    let panel_h = (190.0 + if has_alert { 24.0 } else { 0.0 }) * ui;
    let x0 = margin;
    let y0 = margin;

    q.rect(x0 + 3.0 * ui, y0 + 3.0 * ui, panel_w, panel_h, COL_SHADOW);
    q.rect(x0, y0, panel_w, panel_h, COL_BG);
    q.border(x0, y0, panel_w, panel_h, ui, COL_GOLD_DIM);
    q.rect(x0, y0, panel_w, 2.0 * ui, COL_GOLD);

    // 1) HEADER: Real OldWolf Special Logo + Big FPS + AVG/1%/0.1% + P50/P99 (2s)
    let mut y = y0 + 9.0 * ui;
    q.wolf_logo(inner_x, y - 1.0 * ui, 26.0 * ui);
    let fps_num = format!("{:>3.0}", snap.stats_2s.fps_avg);
    let fps_col = if snap.stall_secs.is_some() {
        COL_AMBER
    } else {
        fps_color(snap.stats_2s.fps_avg)
    };
    let after_num = q.text(inner_x + 30.0 * ui, y, 2.8 * ui, fps_col, &fps_num);
    q.text(after_num + 2.0 * ui, y + 7.0 * ui, 1.4 * ui, COL_GOLD, "FPS");

    let right_x = inner_x + 128.0 * ui;
    if let Some(stall) = snap.stall_secs {
        let badge = format!("GOLD WOLF | STALL {:4.1}S | F3/F4", stall);
        q.text(right_x, y, ui, COL_AMBER, &badge);
    } else {
        let badge = match crate::frame_gen::shown_fps() {
            Some(shown) => format!("GOLD WOLF | {shown:.0} FPS SHOWN | F3/F4"),
            None => format!("GOLD WOLF | {}X{} | F3/F4", snap.width, snap.height),
        };
        q.text(right_x, y, ui, COL_GOLD, &badge);
    }
    let low_line = format!(
        "AVG {:4.1}  1% {:4.1}  F#{}",
        snap.stats_2s.fps_avg, snap.stats_2s.fps_1_low, snap.frame_seq
    );
    q.text(right_x, y + 11.0 * ui, ui, COL_TEXT, &low_line);
    let pct_line = format!(
        "2S P50/P99 {:5.1}/{:5.1}MS  MAX {:5.1}MS",
        snap.stats_2s.p50_ms, snap.stats_2s.p99_ms, snap.stats_2s.max_ms
    );
    q.text(right_x, y + 21.0 * ui, ui, COL_MUTED, &pct_line);

    // 2) FRAMETIME BAR GRAPH (120 frames, red over 33 ms)
    y += 33.0 * ui;
    draw_frametime_graph(&mut q, inner_x, y, inner_w, 44.0 * ui, ui, &snap.history_ms, true);

    // 3) THE CARD'S WORK AND WAIT IN A FRAME, DRAWS, AND TROUBLE WHEN THERE IS ANY
    y += 50.0 * ui;
    let (work_ms, wait_ms) = snap.card_ms;
    let cx = q.text(inner_x, y, ui, COL_TEXT, &format!("CARD {work_ms:.0} MS | "));
    let col = if wait_ms >= 8.0 { COL_RED } else if wait_ms >= 4.0 { COL_AMBER } else { COL_TEXT };
    let cx = q.text(cx, y, ui, col, &format!("WAITS {wait_ms:.0} MS"));
    let mut cx = q.text(cx, y, ui, COL_TEXT, &format!(" | DRW {}/F", snap.draws_per_frame));
    if snap.pipelines_compiling != 0 {
        cx = q.text(cx, y, ui, COL_AMBER, &format!(" | CMP {}", snap.pipelines_compiling));
    }
    if snap.skipped_work != 0 {
        q.text(cx, y, ui, COL_RED, &format!(" | SKIP {}", snap.skipped_work));
    }

    y += 12.0 * ui;
    q.rect(inner_x, y, inner_w, ui, COL_GOLD_LINE);
    y += 6.0 * ui;

    // 5) GPU & VRAM
    q.text(inner_x, y, ui, COL_LABEL, "GPU ");
    let gpu_hdr = format!("{}  {:4.0}%", truncate(&snap.gpu_name, 34), snap.gpu_busy_pct);
    q.text(inner_x + 34.0 * ui, y, ui, COL_TEXT, &gpu_hdr);

    y += 11.0 * ui;
    q.text(inner_x, y, ui, COL_LABEL, "VRAM");
    let v_used = fmt_gb(snap.vram_used_bytes);
    let v_bud = fmt_gb(snap.vram_budget_bytes);
    let vram_s = format!("{v_used:4.2}/{v_bud:4.2}G");
    let cx = q.text(inner_x + 34.0 * ui, y, ui, COL_TEXT, &vram_s);
    let bar_x = cx + 8.0 * ui;
    let bar_w = (inner_x + inner_w - bar_x).max(40.0 * ui);
    let v_frac = if snap.vram_budget_bytes > 0 {
        (snap.vram_used_bytes as f32 / snap.vram_budget_bytes as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let v_col = if v_frac > 0.90 {
        COL_RED
    } else if v_frac > 0.75 {
        COL_AMBER
    } else {
        BD_GPU
    };
    q.rect(bar_x, y + 1.0 * ui, bar_w, 6.0 * ui, COL_BG_WELL);
    q.rect(bar_x, y + 1.0 * ui, bar_w * v_frac, 6.0 * ui, v_col);
    q.border(bar_x, y + 1.0 * ui, bar_w, 6.0 * ui, ui, COL_GOLD_LINE);

    y += 11.0 * ui;
    q.text(inner_x, y, ui, COL_LABEL, "MEM ");
    let tex_v_mb = snap.tex_vram_bytes as f64 / (1024.0 * 1024.0);
    let tex_h_mb = snap.tex_host_bytes as f64 / (1024.0 * 1024.0);
    let rt_mb = snap.rt_bytes as f64 / (1024.0 * 1024.0);
    let mem_s = format!(
        "TEX {:.0}M VRAM / {:.0}M SPILL | RT {:.0}M",
        tex_v_mb, tex_h_mb, rt_mb
    );
    q.text(inner_x + 34.0 * ui, y, ui, COL_TEXT, &mem_s);

    y += 12.0 * ui;
    q.rect(inner_x, y, inner_w, ui, COL_GOLD_LINE);
    y += 6.0 * ui;

    // 6) CPU & RAM
    q.text(inner_x, y, ui, COL_LABEL, "CPU ");
    let mut cx = q.text(inner_x + 34.0 * ui, y, ui, COL_TEXT, &truncate(&snap.cpu_name, 34));
    let (now, nominal) = snap.cpu_mhz;
    if now != 0 {
        // Busy and still below its nominal clock: heat or a power limit.
        let col = if now < nominal && snap.cpu_total_pct >= 50.0 { COL_RED } else { COL_TEXT };
        cx = q.text(cx, y, ui, col, &format!("  {:4.2} GHZ", now as f32 / 1000.0));
    }
    q.text(cx, y, ui, COL_TEXT, &format!("  {:3.0}%", snap.cpu_total_pct));

    y += 11.0 * ui;
    let n_cores = snap.cpu_cores_pct.len().max(1);
    let gap = 2.0 * ui;
    let core_w =
        ((inner_w - gap * (n_cores.saturating_sub(1)) as f32) / n_cores as f32).max(2.0 * ui);
    let core_h = 10.0 * ui;
    for (i, &pct) in snap.cpu_cores_pct.iter().enumerate() {
        let bx = inner_x + i as f32 * (core_w + gap);
        q.rect(bx, y, core_w, core_h, COL_BG_WELL);
        let fill_h =
            (core_h * (pct / 100.0).clamp(0.0, 1.0)).max(if pct > 1.0 { ui } else { 0.0 });
        let col = if pct >= 85.0 {
            COL_RED
        } else if pct >= 55.0 {
            COL_AMBER
        } else {
            BD_GPU
        };
        q.rect(bx, y + core_h - fill_h, core_w, fill_h, col);
        q.border(bx, y, core_w, core_h, ui, rgba(60, 72, 92, 160));
    }

    y += 14.0 * ui;
    q.text(inner_x, y, ui, COL_LABEL, "RAM ");
    let ram_s = format!(
        "APP {:5.2}G | SYS {:4.1}/{:4.1}G",
        fmt_gb(snap.app_ram_bytes),
        fmt_gb(snap.sys_ram_used_bytes),
        fmt_gb(snap.sys_ram_total_bytes),
    );
    q.text(inner_x + 34.0 * ui, y, ui, COL_TEXT, &ram_s);

    // 7) ALERT BANNER
    if let Some((ref text, _)) = snap.alert {
        y += 14.0 * ui;
        q.rect(inner_x, y, inner_w, 18.0 * ui, COL_ALERT_BG);
        q.border(inner_x, y, inner_w, 18.0 * ui, ui, COL_ALERT_BORDER);
        q.text(inner_x + 5.0 * ui, y + 5.0 * ui, ui, COL_WHITE, &truncate(text, 70));
    }
    [x0, y0, x0 + panel_w + 3.0 * ui, y0 + panel_h + 3.0 * ui]
}

fn draw_frametime_graph(
    q: &mut QuadWriter<'_>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    ui: f32,
    history_ms: &[f32],
    show_labels: bool,
) {
    q.rect(x, y, w, h, COL_BG_WELL);
    q.border(x, y, w, h, ui, COL_GOLD_LINE);

    let max_seen = history_ms.iter().copied().fold(0.0f32, f32::max);
    let scale_ms: f32 = if max_seen > 200.0 {
        500.0
    } else if max_seen > 100.0 {
        200.0
    } else if max_seen > 66.0 {
        100.0
    } else {
        66.7
    };

    let y16 = y + h - (16.67f32 / scale_ms).clamp(0.0, 1.0) * (h - 2.0 * ui) - ui;
    let y33 = y + h - (33.33f32 / scale_ms).clamp(0.0, 1.0) * (h - 2.0 * ui) - ui;
    q.rect(x + ui, y16, w - 2.0 * ui, ui, rgba(74, 222, 128, 70));
    q.rect(x + ui, y33, w - 2.0 * ui, ui, rgba(248, 113, 113, 95));

    let count = if show_labels { HISTORY_FRAMES } else { 60 };
    let start = history_ms.len().saturating_sub(count);
    let slice = &history_ms[start..];
    let inner_w = w - 4.0 * ui;
    let bar_slot = inner_w / count as f32;
    let bar_w = (bar_slot - ui * 0.5).max(ui);
    let offset_slots = count.saturating_sub(slice.len());
    for (i, &ms) in slice.iter().enumerate() {
        let bx = x + 2.0 * ui + (offset_slots + i) as f32 * bar_slot;
        let frac = (ms / scale_ms).clamp(0.0, 1.0);
        let bh = (frac * (h - 4.0 * ui)).max(ui);
        let col = if ms > 33.3 {
            COL_RED
        } else if ms > 16.7 {
            COL_AMBER
        } else {
            COL_GREEN
        };
        q.rect(bx, y + h - 2.0 * ui - bh, bar_w, bh, col);
    }

    if show_labels {
        let top_lbl = format!("{scale_ms:.0}MS");
        q.text(
            x + w - (top_lbl.len() as f32 * 6.0 * ui) - 3.0 * ui,
            y + 2.0 * ui,
            ui,
            COL_MUTED,
            &top_lbl,
        );
        q.text(
            x + 3.0 * ui,
            (y33 - 8.0 * ui).max(y + 2.0 * ui),
            ui,
            rgba(248, 113, 113, 190),
            "33MS",
        );
    }
}

// ---- Anti-Freeze Keep-Alive Layered Overlay Thread ----

unsafe extern "system" fn keepalive_wndproc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}

/// Software-rasterizes the exact same `HudQuad` list (and shared RGBA8 atlas)
/// into a top-down premultiplied BGRA32 buffer for `UpdateLayeredWindow` when
/// the game thread or GPU stalls.
fn rasterize_quads_bgra(
    quads: &[HudQuad],
    origin_x: i32,
    origin_y: i32,
    w: i32,
    h: i32,
    dst: &mut [u8],
) {
    dst.fill(0);
    let atlas = atlas_rgba();
    for q in quads {
        let x0 = (q.rect[0].floor() as i32 - origin_x).max(0);
        let y0 = (q.rect[1].floor() as i32 - origin_y).max(0);
        let x1 = (q.rect[2].ceil() as i32 - origin_x).min(w);
        let y1 = (q.rect[3].ceil() as i32 - origin_y).min(h);
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        let cr = (q.rgba & 0xff) as u32;
        let cg = ((q.rgba >> 8) & 0xff) as u32;
        let cb = ((q.rgba >> 16) & 0xff) as u32;
        let ca = ((q.rgba >> 24) & 0xff) as u32;
        let textured = q.uv[0] >= 0.0;
        let rw = (q.rect[2] - q.rect[0]).max(0.001);
        let rh = (q.rect[3] - q.rect[1]).max(0.001);

        for py in y0..y1 {
            let fy = ((py + origin_y) as f32 + 0.5 - q.rect[1]) / rh;
            let ay = if textured {
                (((q.uv[1] + (q.uv[3] - q.uv[1]) * fy) * ATLAS_H as f32).floor() as i32)
                    .clamp(0, ATLAS_H as i32 - 1) as u32
            } else {
                0
            };
            let row_off = (py * w) as usize;
            for px in x0..x1 {
                let (sr, sg, sb, sa) = if textured {
                    let fx = ((px + origin_x) as f32 + 0.5 - q.rect[0]) / rw;
                    let ax = (((q.uv[0] + (q.uv[2] - q.uv[0]) * fx) * ATLAS_W as f32).floor() as i32)
                        .clamp(0, ATLAS_W as i32 - 1) as u32;
                    let ao = ((ay * ATLAS_W + ax) * 4) as usize;
                    let ar = atlas[ao] as u32;
                    let ag = atlas[ao + 1] as u32;
                    let ab = atlas[ao + 2] as u32;
                    let aa = atlas[ao + 3] as u32;
                    (
                        (cr * ar) / 255,
                        (cg * ag) / 255,
                        (cb * ab) / 255,
                        (ca * aa) / 255,
                    )
                } else {
                    (cr, cg, cb, ca)
                };
                if sa == 0 {
                    continue;
                }
                let idx = (row_off + px as usize) * 4;
                // Premultiplied source-over blending in BGRA.
                let psr = (sr * sa) / 255;
                let psg = (sg * sa) / 255;
                let psb = (sb * sa) / 255;
                let inv_a = 255 - sa;
                let db = dst[idx] as u32;
                let dg = dst[idx + 1] as u32;
                let dr = dst[idx + 2] as u32;
                let da = dst[idx + 3] as u32;
                dst[idx] = (psb + (db * inv_a) / 255).min(255) as u8;
                dst[idx + 1] = (psg + (dg * inv_a) / 255).min(255) as u8;
                dst[idx + 2] = (psr + (dr * inv_a) / 255).min(255) as u8;
                dst[idx + 3] = (sa + (da * inv_a) / 255).min(255) as u8;
            }
        }
    }
}

/// Starts the independent anti-freeze HUD keep-alive thread once per title window.
/// During normal gameplay (present interval < 1200 ms) its layered window stays
/// hidden (`SW_HIDE`) and costs nothing; when the game freezes it takes over
/// smoothly at 10 Hz so live CPU/VRAM/RAM, stall timer, and F3/F4 never freeze.
pub(crate) fn start_keepalive(owner_hwnd: usize, gpu: Arc<Gpu>) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    if owner_hwnd == 0 {
        return;
    }
    init_mode();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("oldwolf-hud-keepalive".into())
            .spawn(move || unsafe {
                let class_name: Vec<u16> = "OldWolfHudKeepAlive\0".encode_utf16().collect();
                let hinst = GetModuleHandleW(ptr::null());
                let wc = WNDCLASSW {
                    lpfnWndProc: Some(keepalive_wndproc),
                    hInstance: hinst,
                    lpszClassName: class_name.as_ptr(),
                    ..Default::default()
                };
                RegisterClassW(&wc);
                // Unowned topmost layered popup so a frozen title UI thread can
                // never block this thread via cross-thread input attachment.
                let overlay = CreateWindowExW(
                    WS_EX_TOPMOST
                        | WS_EX_LAYERED
                        | WS_EX_TRANSPARENT
                        | WS_EX_NOACTIVATE
                        | WS_EX_TOOLWINDOW,
                    class_name.as_ptr(),
                    ptr::null(),
                    WS_POPUP,
                    0,
                    0,
                    1,
                    1,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    hinst,
                    ptr::null(),
                );
                if overlay.is_null() {
                    return;
                }

                let mut sys: Option<SysSampler> = None;
                let mut quads: Vec<HudQuad> = Vec::with_capacity(1024);
                let mut dib_w = 0i32;
                let mut dib_h = 0i32;
                let mut mem_dc: HDC = ptr::null_mut();
                let mut hbmp: HBITMAP = ptr::null_mut();
                let mut old_bmp: HGDIOBJ = ptr::null_mut();
                let mut bits_ptr: *mut u8 = ptr::null_mut();
                let mut visible = false;
                let mut last_paint = Instant::now() - Duration::from_secs(1);

                loop {
                    std::thread::sleep(Duration::from_millis(50));
                    let mut msg = MSG::default();
                    while PeekMessageW(&mut msg, overlay, 0, 0, PM_REMOVE) != 0 {
                        TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }
                    // Always keep F3/F4 responsive even if the game is frozen.
                    poll_hotkeys(owner_hwnd);

                    let owner = owner_hwnd as HWND;
                    let owner_ok = is_owner_foreground(owner_hwnd);
                    let now_ms = uptime_ms();
                    let last_p = LAST_PRESENT_MS.load(Relaxed);
                    let stall_ms = if last_p == 0 {
                        now_ms
                    } else {
                        now_ms.saturating_sub(last_p)
                    };
                    let want = is_enabled()
                        && owner_ok
                        && stall_ms >= STALL_TAKEOVER_MS
                        && !crate::loading::on();

                    if !want {
                        if visible {
                            ShowWindow(overlay, SW_HIDE);
                            visible = false;
                            KEEPALIVE_VISIBLE.store(false, Relaxed);
                        }
                        continue;
                    }

                    // Repaint at ~10 Hz while stalled.
                    if visible && last_paint.elapsed() < Duration::from_millis(100) {
                        continue;
                    }
                    last_paint = Instant::now();

                    let mut rect = RECT::default();
                    if GetClientRect(owner, &mut rect) == 0 {
                        continue;
                    }
                    let cw = (rect.right - rect.left).max(1) as u32;
                    let ch = (rect.bottom - rect.top).max(1) as u32;
                    let mut pt = POINT { x: 0, y: 0 };
                    if ClientToScreen(owner, &mut pt) == 0 {
                        continue;
                    }

                    let sampler = sys.get_or_insert_with(|| SysSampler::new(&gpu));
                    sampler.refresh_if_due(&gpu);
                    let snap = capture_snapshot(
                        mode(),
                        vk::Extent2D { width: cw, height: ch },
                        sampler,
                        Some(stall_ms as f32 / 1000.0),
                    );
                    let bounds = build_hud_quads(&snap, &mut quads);
                    let bx = bounds[0].floor() as i32;
                    let by = bounds[1].floor() as i32;
                    let bw = (bounds[2].ceil() as i32 - bx).clamp(1, cw as i32);
                    let bh = (bounds[3].ceil() as i32 - by).clamp(1, ch as i32);

                    if bw != dib_w || bh != dib_h || mem_dc.is_null() {
                        if !mem_dc.is_null() {
                            if !old_bmp.is_null() {
                                SelectObject(mem_dc, old_bmp);
                                old_bmp = ptr::null_mut();
                            }
                            if !hbmp.is_null() {
                                DeleteObject(hbmp);
                                hbmp = ptr::null_mut();
                            }
                            DeleteDC(mem_dc);
                            mem_dc = ptr::null_mut();
                        }
                        let screen_dc = GetDC(ptr::null_mut());
                        mem_dc = CreateCompatibleDC(screen_dc);
                        let bmi = BITMAPINFO {
                            bmiHeader: BITMAPINFOHEADER {
                                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                                biWidth: bw,
                                biHeight: -bh, // top-down DIB
                                biPlanes: 1,
                                biBitCount: 32,
                                biCompression: BI_RGB,
                                ..Default::default()
                            },
                            ..Default::default()
                        };
                        let mut raw_bits: *mut c_void = ptr::null_mut();
                        hbmp = CreateDIBSection(
                            mem_dc,
                            &bmi,
                            DIB_RGB_COLORS,
                            &mut raw_bits,
                            ptr::null_mut(),
                            0,
                        );
                        ReleaseDC(ptr::null_mut(), screen_dc);
                        if hbmp.is_null() || raw_bits.is_null() {
                            continue;
                        }
                        old_bmp = SelectObject(mem_dc, hbmp);
                        bits_ptr = raw_bits.cast::<u8>();
                        dib_w = bw;
                        dib_h = bh;
                    }

                    let buf = std::slice::from_raw_parts_mut(bits_ptr, (bw * bh * 4) as usize);
                    rasterize_quads_bgra(&quads, bx, by, bw, bh, buf);

                    let dst_pt = POINT { x: pt.x + bx, y: pt.y + by };
                    let size = SIZE { cx: bw, cy: bh };
                    let src_pt = POINT { x: 0, y: 0 };
                    let blend = BLENDFUNCTION {
                        BlendOp: AC_SRC_OVER as u8,
                        BlendFlags: 0,
                        SourceConstantAlpha: 255,
                        AlphaFormat: AC_SRC_ALPHA as u8,
                    };
                    let screen_dc = GetDC(ptr::null_mut());
                    UpdateLayeredWindow(
                        overlay,
                        screen_dc,
                        &dst_pt,
                        &size,
                        mem_dc,
                        &src_pt,
                        0,
                        &blend,
                        ULW_ALPHA,
                    );
                    ReleaseDC(ptr::null_mut(), screen_dc);
                    if !visible {
                        ShowWindow(overlay, SW_SHOWNOACTIVATE);
                        visible = true;
                        KEEPALIVE_VISIBLE.store(true, Relaxed);
                    }
                }
            });
    });
}

// ---- Native Vulkan Renderer (Lazy-Initialized on First Active Frame) ----

pub(crate) struct HudRenderer {
    gpu: Arc<Gpu>,
    format: vk::Format,
    sys: SysSampler,
    quad_bufs: [Buffer; 2],
    ring_slot: usize,
    atlas_staging: Option<Buffer>,
    atlas_image: vk::Image,
    atlas_memory: vk::DeviceMemory,
    atlas_view: vk::ImageView,
    atlas_uploaded: bool,
    sampler: vk::Sampler,
    descriptor_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_sets: [vk::DescriptorSet; 2],
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    scratch: Vec<HudQuad>,
    /// Left, top, right, bottom of what was drawn last.
    pub(crate) bounds: [f32; 4],
}

impl HudRenderer {
    pub(crate) fn new(gpu: Arc<Gpu>, format: vk::Format) -> Result<Self> {
        let vert = ash::util::read_spv(&mut std::io::Cursor::new(HUD_VS))
            .context("read HUD vertex SPIR-V")?;
        let frag = ash::util::read_spv(&mut std::io::Cursor::new(HUD_PS))
            .context("read HUD fragment SPIR-V")?;

        let quad_bytes = (MAX_QUADS * std::mem::size_of::<HudQuad>()) as u64;
        let quad_buf0 = Buffer::new(&gpu, quad_bytes, Placement::Mapped)
            .context("allocate HUD quad storage buffer 0")?;
        let quad_buf1 = Buffer::new(&gpu, quad_bytes, Placement::Mapped)
            .context("allocate HUD quad storage buffer 1")?;

        let pixels = atlas_rgba();
        let atlas_staging = Buffer::new(&gpu, pixels.len() as u64, Placement::Mapped)
            .context("allocate HUD atlas staging buffer")?;
        if let Some(ptr) = atlas_staging.mapping() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    pixels.as_ptr(),
                    ptr.as_ptr().cast::<u8>(),
                    pixels.len(),
                );
            }
        }

        let device = &gpu.device;
        let mut out = Self {
            sys: SysSampler::new(&gpu),
            gpu: gpu.clone(),
            format,
            quad_bufs: [quad_buf0, quad_buf1],
            ring_slot: 0,
            atlas_staging: Some(atlas_staging),
            atlas_image: vk::Image::null(),
            atlas_memory: vk::DeviceMemory::null(),
            atlas_view: vk::ImageView::null(),
            atlas_uploaded: false,
            sampler: vk::Sampler::null(),
            descriptor_layout: vk::DescriptorSetLayout::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            descriptor_sets: [vk::DescriptorSet::null(); 2],
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            scratch: Vec::with_capacity(1024),
            bounds: [0.0; 4],
        };

        unsafe {
            out.atlas_image = device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(vk::Extent3D {
                        width: ATLAS_W,
                        height: ATLAS_H,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?;
            let req = device.get_image_memory_requirements(out.atlas_image);
            let find_mem = |flags: vk::MemoryPropertyFlags| {
                (0..gpu.memory.memory_type_count).find(|&i| {
                    (req.memory_type_bits >> i) & 1 != 0
                        && gpu.memory.memory_types[i as usize]
                            .property_flags
                            .contains(flags)
                })
            };
            let mem_type = find_mem(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| find_mem(vk::MemoryPropertyFlags::HOST_VISIBLE))
                .context("no memory type for HUD font atlas")?;
            out.atlas_memory = device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )?;
            device.bind_image_memory(out.atlas_image, out.atlas_memory, 0)?;
            out.atlas_view = device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(out.atlas_image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )?;
            out.sampler = device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?;

            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ];
            out.descriptor_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let pool_sizes = [
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 2,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLED_IMAGE,
                    descriptor_count: 2,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLER,
                    descriptor_count: 2,
                },
            ];
            out.descriptor_pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(2)
                    .pool_sizes(&pool_sizes),
                None,
            )?;
            let set_layouts = [out.descriptor_layout, out.descriptor_layout];
            let allocated = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(out.descriptor_pool)
                    .set_layouts(&set_layouts),
            )?;
            out.descriptor_sets = [allocated[0], allocated[1]];

            let img_info = [vk::DescriptorImageInfo::default()
                .image_view(out.atlas_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let samp_info = [vk::DescriptorImageInfo::default().sampler(out.sampler)];
            for slot in 0..2 {
                let buf_info = [vk::DescriptorBufferInfo::default()
                    .buffer(out.quad_bufs[slot].handle)
                    .offset(0)
                    .range(quad_bytes)];
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(out.descriptor_sets[slot])
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&buf_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(out.descriptor_sets[slot])
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&img_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(out.descriptor_sets[slot])
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(&samp_info),
                ];
                device.update_descriptor_sets(&writes, &[]);
            }

            let push_ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::VERTEX)
                .offset(0)
                .size(8)];
            out.pipeline_layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push_ranges),
                None,
            )?;

            let vs = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vert), None)?;
            let ps = match device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&frag), None)
            {
                Ok(m) => m,
                Err(e) => {
                    device.destroy_shader_module(vs, None);
                    return Err(e).context("create HUD fragment shader");
                }
            };

            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vs)
                    .name(c"vs_main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(ps)
                    .name(c"ps_main"),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::CLOCKWISE)
                .line_width(1.0);
            let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let blend_attach = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blending =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attach);
            let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
            let formats = [format];
            let mut rendering =
                vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);

            let res = device.create_graphics_pipelines(
                vk::PipelineCache::null(),
                &[vk::GraphicsPipelineCreateInfo::default()
                    .push_next(&mut rendering)
                    .stages(&stages)
                    .vertex_input_state(&vertex_input)
                    .input_assembly_state(&input_assembly)
                    .viewport_state(&viewport_state)
                    .rasterization_state(&rasterizer)
                    .multisample_state(&multisampling)
                    .color_blend_state(&blending)
                    .dynamic_state(&dynamic)
                    .layout(out.pipeline_layout)],
                None,
            );
            device.destroy_shader_module(ps, None);
            device.destroy_shader_module(vs, None);
            out.pipeline = res
                .map_err(|(_, e)| e)
                .context("create HUD graphics pipeline")?[0];
        }
        Ok(out)
    }

    pub(crate) fn format(&self) -> vk::Format {
        self.format
    }

    /// Builds HUD quads on the host and records one instanced Vulkan draw into
    /// `cmd` on `view` (which must already be in `COLOR_ATTACHMENT_OPTIMAL`).
    /// Returns `(drew, cpu_us)`.
    pub(crate) unsafe fn record(
        &mut self,
        cmd: vk::CommandBuffer,
        view: vk::ImageView,
        extent: vk::Extent2D,
    ) -> (bool, u64) {
        let t0 = Instant::now();
        self.bounds = [0.0; 4];
        let cur_mode = mode();
        if (cur_mode == HudMode::Off && !menu::wants_draw() && !crate::trainer::draws()) || extent.width == 0 || extent.height == 0 {
            return (false, t0.elapsed().as_micros() as u64);
        }
        self.sys.refresh_if_due(&self.gpu);
        let snap = capture_snapshot(cur_mode, extent, &self.sys, None);
        self.bounds = build_hud_quads(&snap, &mut self.scratch);
        if self.scratch.is_empty() {
            return (false, t0.elapsed().as_micros() as u64);
        }
        let slot = self.ring_slot;
        self.ring_slot = (self.ring_slot + 1) & 1;
        let quad_count = self.scratch.len().min(MAX_QUADS);
        let byte_len = quad_count * std::mem::size_of::<HudQuad>();
        if let Some(ptr) = self.quad_bufs[slot].mapping() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.scratch.as_ptr().cast::<u8>(),
                    ptr.as_ptr().cast::<u8>(),
                    byte_len,
                );
            }
        }

        let device = &self.gpu.device;
        unsafe {
            if !self.atlas_uploaded
                && let Some(ref staging) = self.atlas_staging
            {
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let to_dst = [vk::ImageMemoryBarrier2::default()
                    .image(self.atlas_image)
                    .subresource_range(range)
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)];
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                );
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: ATLAS_W,
                        height: ATLAS_H,
                        depth: 1,
                    });
                device.cmd_copy_buffer_to_image(
                    cmd,
                    staging.handle,
                    self.atlas_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
                let to_read = [vk::ImageMemoryBarrier2::default()
                    .image(self.atlas_image)
                    .subresource_range(range)
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                );
                self.atlas_uploaded = true;
            }

            let color_sync = [vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags2::BLIT,
                )
                .src_access_mask(
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::TRANSFER_WRITE,
                )
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(
                    vk::AccessFlags2::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                )];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&color_sync),
            );

            let color = [vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let rendering = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent,
                })
                .layer_count(1)
                .color_attachments(&color);
            device.cmd_begin_rendering(cmd, &rendering);
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: extent.width as f32,
                height: extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let scissor = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent,
            };
            device.cmd_set_viewport(cmd, 0, &[viewport]);
            device.cmd_set_scissor(cmd, 0, &[scissor]);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[self.descriptor_sets[slot]],
                &[],
            );
            let inv = [2.0f32 / extent.width as f32, 2.0f32 / extent.height as f32];
            let push_bytes = std::slice::from_raw_parts(inv.as_ptr().cast::<u8>(), 8);
            device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                push_bytes,
            );
            device.cmd_draw(cmd, 6, quad_count as u32, 0, 0);
            device.cmd_end_rendering(cmd);
        }
        (true, t0.elapsed().as_micros() as u64)
    }

    pub(crate) fn drop_staging_after_submit(&mut self) {
        if self.atlas_uploaded {
            self.atlas_staging = None;
        }
    }
}

impl Drop for HudRenderer {
    fn drop(&mut self) {
        let device = &self.gpu.device;
        unsafe {
            if self.pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.pipeline, None);
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.pipeline_layout, None);
            }
            if self.descriptor_pool != vk::DescriptorPool::null() {
                device.destroy_descriptor_pool(self.descriptor_pool, None);
            }
            if self.descriptor_layout != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.descriptor_layout, None);
            }
            if self.sampler != vk::Sampler::null() {
                device.destroy_sampler(self.sampler, None);
            }
            if self.atlas_view != vk::ImageView::null() {
                device.destroy_image_view(self.atlas_view, None);
            }
            if self.atlas_image != vk::Image::null() {
                device.destroy_image(self.atlas_image, None);
            }
            if self.atlas_memory != vk::DeviceMemory::null() {
                device.free_memory(self.atlas_memory, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_trainer_fits_every_window() {
        for (w, h) in [(1920.0, 1080.0), (2560.0, 1440.0), (3440.0, 1440.0), (1366.0, 768.0), (1280.0, 720.0), (1024.0, 768.0), (800.0, 600.0), (640.0, 360.0)] {
            let place = TrainerPlace::of(w, h);
            let (left, top) = place.at(0.715, 0.085);
            let (right, bottom) = place.at(0.97, 0.085 + 0.694);
            assert!(left > 0.0 && top >= 0.0 && right < w && bottom <= h, "{w}x{h}: {left} {top} {right} {bottom}");
            let letters = place.size(0.0, 0.31 * 0.06).1;
            assert!(letters >= 16.0 || h < 700.0, "{w}x{h}: letters of {letters} px");
        }
        let same = TrainerPlace::of(1920.0, 1080.0);
        assert!((same.at(0.715, 0.3).0 - 0.715 * 1920.0).abs() < 0.1 && same.k == 1.0, "as it was at 1080 lines");
        assert_eq!(trainer_color(rgba(236, 72, 153, 255)), COL_GOLD);
    }

    #[test]
    fn the_card_is_busy_for_its_share_of_the_time() {
        assert_eq!(gpu_busy_share(59_000_000, Duration::from_millis(0)), 0.0);
        assert_eq!(gpu_busy_share(50_000_000, Duration::from_millis(100)), 50.0);
        assert_eq!(gpu_busy_share(300_000_000, Duration::from_millis(100)), 100.0);
    }

    #[test]
    fn hud_env_parsing_and_defaults() {
        assert_eq!(parse_hud_env(None), HudMode::Off);
        assert_eq!(parse_hud_env(Some("0")), HudMode::Off);
        assert_eq!(parse_hud_env(Some("off")), HudMode::Off);
        assert_eq!(parse_hud_env(Some("1")), HudMode::Full);
        assert_eq!(parse_hud_env(Some("full")), HudMode::Full);
        assert_eq!(parse_hud_env(Some("compact")), HudMode::Compact);
    }

    #[test]
    fn frame_stats_compute_avg_1pct_01pct_and_p50_p99() {
        let mut samples = vec![20.0f32; 99];
        samples.push(100.0);
        let st = compute_frame_stats(&samples);
        assert!((st.p50_ms - 20.0).abs() < 0.01);
        assert!((st.p99_ms - 20.0).abs() < 0.01);
        assert!((st.max_ms - 100.0).abs() < 0.01);
        assert!((st.fps_01_low - 10.0).abs() < 0.1);
        assert!(st.fps_avg > 47.0 && st.fps_avg < 49.0);
    }

    #[test]
    fn hud_quad_builder_produces_valid_full_compact_stall_and_alert_layouts() {
        let mut snap = HudSnapshot {
            mode: HudMode::Full,
            width: 1920,
            height: 1080,
            frame_seq: 1234,
            stall_secs: None,
            stats_2s: FrameStats {
                fps_avg: 30.0,
                fps_1_low: 24.0,
                fps_01_low: 18.0,
                p50_ms: 33.3,
                p99_ms: 41.7,
                max_ms: 55.0,
            },
            history_ms: (0..120).map(|i| if i % 10 == 0 { 42.0 } else { 22.0 }).collect(),
            breakdown: FrameBreakdownMs {
                render_gpu: 14.5,
                submit_wait: 3.2,
                fence: 1.8,
                label_wait: 0.4,
                record: 2.1,
                prepare: 0.5,
                gather: 0.9,
                publish: 1.1,
                present: 0.6,
            },
            pipelines_ready: 65536,
            pipelines_not_native: 0,
            pipelines_compiling: 0,
            draws_per_frame: 1420,
            fallback_per_frame: 0,
            submits_per_frame: 32,
            skipped_work: 0,
            ambient_hits: (12, 12, 0),
            gpu_name: "Radeon RX 580 Series".into(),
            gpu_busy_pct: 94.0,
            vram_used_bytes: 3_100_000_000,
            vram_budget_bytes: 7_500_000_000,
            tex_vram_bytes: 1_800_000_000,
            tex_host_bytes: 0,
            rt_bytes: 240_000_000,
            card_ms: (52.0, 11.0),
            cpu_mhz: (3500, 3700),
            cpu_name: "AMD Ryzen 5 5600X".into(),
            cpu_total_pct: 48.0,
            cpu_cores_pct: vec![30.0, 45.0, 62.0, 90.0, 22.0, 55.0],
            app_ram_bytes: 11_200_000_000,
            sys_ram_used_bytes: 15_000_000_000,
            sys_ram_total_bytes: 34_000_000_000,
            alert: Some(("! SLOW SUBMIT F#1234 1420MS (9S)".into(), 9)),
        };

        let mut quads = Vec::new();
        let full_bounds = build_hud_quads(&snap, &mut quads);
        assert!(quads.len() > 250 && quads.len() < MAX_QUADS);
        for q in &quads {
            assert!(q.rect[0] >= 0.0 && q.rect[2] <= 1920.0);
            assert!(q.rect[1] >= 0.0 && q.rect[3] <= 1080.0);
        }

        // OW_HUD_PICTURE=file: the panel as raw BGRA, 480 by 300, to look at.
        if let Some(path) = std::env::var_os("OW_HUD_PICTURE") {
            let mut bgra = vec![0u8; 480 * 300 * 4];
            rasterize_quads_bgra(&quads, 0, 0, 480, 300, &mut bgra);
            std::fs::write(path, bgra).unwrap();
        }

        // Compact mode is genuinely small (<= 340px wide, <= 55px tall with alert)
        snap.mode = HudMode::Compact;
        snap.alert = None;
        let compact_bounds = build_hud_quads(&snap, &mut quads);
        let cw = compact_bounds[2] - compact_bounds[0];
        let ch = compact_bounds[3] - compact_bounds[1];
        assert!(cw <= 345.0 && ch <= 30.0, "compact too big: {cw}x{ch}");
        assert!(ch < (full_bounds[3] - full_bounds[1]) * 0.25);

        // Software rasterizer produces non-empty alpha for keep-alive mode
        snap.stall_secs = Some(1.5);
        let b = build_hud_quads(&snap, &mut quads);
        let bw = (b[2] - b[0]).ceil() as i32;
        let bh = (b[3] - b[1]).ceil() as i32;
        let mut bgra = vec![0u8; (bw * bh * 4) as usize];
        rasterize_quads_bgra(&quads, b[0].floor() as i32, b[1].floor() as i32, bw, bh, &mut bgra);
        assert!(bgra.chunks_exact(4).any(|p| p[3] > 200));

        // Off mode emits zero quads
        snap.mode = HudMode::Off;
        build_hud_quads(&snap, &mut quads);
        assert!(quads.is_empty());
    }

    #[test]
    fn hud_spirv_shaders_parse_cleanly() {
        let vs = ash::util::read_spv(&mut std::io::Cursor::new(HUD_VS)).unwrap();
        let ps = ash::util::read_spv(&mut std::io::Cursor::new(HUD_PS)).unwrap();
        assert_eq!(vs[0], 0x0723_0203);
        assert_eq!(ps[0], 0x0723_0203);
    }

    #[test]
    fn hud_atlas_has_glyphs_and_real_logo() {
        let pix = atlas_rgba();
        assert_eq!(pix.len(), (ATLAS_W * ATLAS_H * 4) as usize);
        let logo_opaque = LOGO_RGBA.chunks_exact(4).filter(|p| p[3] > 0).count();
        assert!(logo_opaque > 500, "logo opaque pixels={logo_opaque}");
    }

    #[test]
    fn hud_renderer_builds_on_rx580_gpu() {
        let gpu = Gpu::open().expect("open Vulkan GPU");
        let renderer = HudRenderer::new(gpu, vk::Format::B8G8R8A8_UNORM).expect("build HUD pipeline");
        assert_eq!(renderer.format(), vk::Format::B8G8R8A8_UNORM);
    }
}
