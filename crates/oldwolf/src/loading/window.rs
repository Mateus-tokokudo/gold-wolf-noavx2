//! Shows the loading screen over the title's window, from the moment there is
//! one until the title's first picture.
//!
//! The window is a layered popup of this thread's own, like the overlay's
//! keep-alive one: until the first present there is no swapchain to draw
//! into, and the thread of the title's window does not answer for most of the
//! time. A click goes through it to the title.

use std::{
    ffi::c_void,
    ptr,
    time::{Duration, Instant},
};

use windows_sys::Win32::{
    Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM},
    Graphics::Gdi::{
        ANTIALIASED_QUALITY, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CLIP_DEFAULT_PRECIS, ClientToScreen,
        CreateCompatibleDC, CreateDIBSection, CreateFontW, DEFAULT_CHARSET, DIB_RGB_COLORS, DeleteDC, DeleteObject,
        GdiFlush, GetTextExtentPoint32W, HBITMAP, HDC, HGDIOBJ, OUT_DEFAULT_PRECIS, SelectObject, SetBkMode,
        SetTextCharacterExtra, SetTextColor, TRANSPARENT, TextOutW,
    },
    System::{
        LibraryLoader::GetModuleHandleW,
        Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL},
    },
    UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GW_HWNDPREV, GetClassNameW, GetClientRect,
        GetWindow, HWND_NOTOPMOST, HWND_TOP, HWND_TOPMOST, IsIconic, IsWindowVisible, MSG, PM_REMOVE, PeekMessageW,
        RegisterClassW, SW_HIDE, SW_SHOWNOACTIVATE, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SetWindowPos, ShowWindow,
        ULW_OPAQUE, UpdateLayeredWindow, WNDCLASSW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
        WS_EX_TRANSPARENT, WS_POPUP,
    },
};

use super::{
    Step, View,
    bar::{Bar, Letters},
};

/// From one picture to the next. Everything on them moves slowly.
const EVERY: Duration = Duration::from_millis(66);
/// Of this thread's time so many parts are rest for one of work.
const REST: u32 = 5;
const TEXT: u32 = 0x0092_A0A8;

/// Black pixels of our own that GDI can write letters into.
struct Canvas {
    dc: HDC,
    bitmap: HBITMAP,
    before: HGDIOBJ,
    pixels: *mut u8,
    width: i32,
    height: i32,
}

impl Canvas {
    fn new(width: i32, height: i32) -> Option<Self> {
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                biHeight: -height,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut pixels: *mut c_void = ptr::null_mut();
        // SAFETY: a memory device context and a bitmap for it, both freed by
        // `drop` or here.
        unsafe {
            let dc = CreateCompatibleDC(ptr::null_mut());
            let bitmap = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &mut pixels, ptr::null_mut(), 0);
            if dc.is_null() || bitmap.is_null() || pixels.is_null() {
                DeleteObject(bitmap);
                DeleteDC(dc);
                return None;
            }
            let before = SelectObject(dc, bitmap);
            SetBkMode(dc, TRANSPARENT as _);
            Some(Self { dc, bitmap, before, pixels: pixels.cast(), width, height })
        }
    }

    fn pixels(&mut self) -> &mut [u8] {
        // SAFETY: the bitmap's own 32-bit rows, after GDI is done with them.
        unsafe {
            GdiFlush();
            std::slice::from_raw_parts_mut(self.pixels, (self.width * self.height * 4) as usize)
        }
    }

    /// Writes with the font of the menu, `size` pixels high and `apart` more
    /// between two letters. `at` gets the size of the text and says where.
    fn write(&self, text: &str, size: f32, weight: i32, apart: f32, color: u32, at: impl FnOnce(i32, i32) -> Option<(i32, i32)>) {
        let name: Vec<u16> = "Segoe UI\0".encode_utf16().collect();
        let text: Vec<u16> = text.encode_utf16().collect();
        // SAFETY: a font for this context alone, taken out of it before it goes.
        unsafe {
            let font = CreateFontW(
                -(size.round().max(6.0) as i32),
                0,
                0,
                0,
                weight,
                0,
                0,
                0,
                DEFAULT_CHARSET as _,
                OUT_DEFAULT_PRECIS as _,
                CLIP_DEFAULT_PRECIS as _,
                ANTIALIASED_QUALITY as _,
                0,
                name.as_ptr(),
            );
            let before = SelectObject(self.dc, font);
            SetTextCharacterExtra(self.dc, apart.round() as i32);
            SetTextColor(self.dc, color);
            let mut size = SIZE::default();
            GetTextExtentPoint32W(self.dc, text.as_ptr(), text.len() as i32, &mut size);
            if let Some((x, y)) = at(size.cx, size.cy) {
                TextOutW(self.dc, x, y, text.as_ptr(), text.len() as i32);
            }
            SelectObject(self.dc, before);
            DeleteObject(font);
        }
    }
}

impl Drop for Canvas {
    fn drop(&mut self) {
        // SAFETY: what `new` made, and nobody else has.
        unsafe {
            SelectObject(self.dc, self.before);
            DeleteObject(self.bitmap);
            DeleteDC(self.dc);
        }
    }
}

/// The letters of `text`, made smaller until they are at most `room` wide.
fn letters(text: &str, size: f32, room: f32) -> Option<Letters> {
    let probe = Canvas::new(1, 1)?;
    let mut size = size;
    let mut extent = (0, 0);
    loop {
        probe.write(text, size, 700, size / 14.0, 0, |w, h| {
            extent = (w, h);
            None
        });
        if extent.0 as f32 <= room || size <= 8.0 {
            break;
        }
        size -= 1.0;
    }
    let (width, height) = (extent.0.clamp(1, 4096), extent.1.clamp(1, 512));
    let mut canvas = Canvas::new(width, height)?;
    canvas.write(text, size, 700, size / 14.0, 0x00FF_FFFF, |_, _| Some((0, 0)));
    let cover = canvas.pixels().chunks_exact(4).map(|pixel| pixel[1]).collect();
    Some(Letters { width: width as usize, height: height as usize, cover })
}

/// A card's name without what every card has in it.
fn short_name(card: &str) -> String {
    let mut name = card.to_owned();
    for less in ["(TM)", "(R)", "AMD ", "NVIDIA ", "Intel ", " Series", " Graphics"] {
        name = name.replace(less, "");
    }
    // Text in brackets says how the driver calls it.
    name.split('(').next().unwrap_or_default().trim().to_uppercase()
}

fn grouped(n: u64, turkish: bool) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(if turkish { '.' } else { ',' });
        }
        out.push(digit);
    }
    out
}

/// What is being done with its count, and how far the start is.
fn words(view: &View, turkish: bool) -> (String, String) {
    let what = match (view.step, turkish) {
        (Step::Read, true) => "Hazır shader'lar okunuyor",
        (Step::Read, false) => "Reading the saved shaders",
        (Step::States, true) => "Grafikler hazırlanıyor",
        (Step::States, false) => "Preparing graphics",
        (Step::Compile, true) => "Shader'lar derleniyor",
        (Step::Compile, false) => "Compiling shaders",
        (Step::Open, true) => "Oyun açılıyor",
        (Step::Open, false) => "Starting the game",
    };
    let [done, all] = if view.step == Step::Read { view.count.map(|bytes| bytes >> 20) } else { view.count };
    let unit = if view.step == Step::Read { " MB" } else { "" };
    let count = if view.step == Step::Open || all.max(done) == 0 {
        String::new()
    } else if all > done {
        format!("{} / {}{unit}", grouped(done, turkish), grouped(all, turkish))
    } else {
        format!("{}{unit}", grouped(done, turkish))
    };
    match view.part {
        Some(part) => {
            let percent = (part * 100.0) as u32;
            let far = if turkish { format!("%{percent}") } else { format!("{percent}%") };
            (if count.is_empty() { what.to_owned() } else { format!("{what}   {count}") }, far)
        }
        None => (what.to_owned(), count),
    }
}

/// One picture after the other, for a window of one size.
struct Screen {
    canvas: Canvas,
    bar: Bar,
    /// The card's name in it.
    named: Option<String>,
}

impl Screen {
    fn new(width: i32, height: i32) -> Option<Self> {
        let canvas = Canvas::new(width, height)?;
        Some(Self { canvas, bar: Bar::new(width as usize, height as usize), named: None })
    }

    /// The version and the card, once it is known, stamped into the bar.
    fn stamp(&mut self, card: Option<&str>, turkish: bool) {
        let card = card.map(short_name).unwrap_or_default();
        if self.named.as_deref() == Some(card.as_str()) {
            return;
        }
        let (line, room) = self.bar.corners();
        let version = format!("{} {}", if turkish { "SÜRÜM" } else { "VERSION" }, env!("CARGO_PKG_VERSION"));
        let size = 28.0 * line.scale;
        let mut stamps = Vec::new();
        for (text, right) in [(version.as_str(), false), (card.as_str(), true)] {
            if let Some(letters) = (!text.is_empty()).then(|| letters(text, size, room)).flatten() {
                let x = if right { line.right - letters.width as f32 } else { line.left };
                stamps.push((x.round() as i32, (line.y - letters.height as f32 / 2.0).round() as i32, letters));
            }
        }
        self.bar.stamp(&stamps);
        self.named = Some(card);
    }

    fn draw(&mut self, view: &View, shown: Option<f32>, time: f32, turkish: bool) {
        self.bar.paint(shown, time, self.canvas.pixels());
        let line = self.bar.line();
        let (what, far) = words(view, turkish);
        let size = 23.0 * line.scale;
        let y = |h: i32| (line.y - h as f32 / 2.0).round() as i32;
        self.canvas.write(&what, size, 400, 0.0, TEXT, |_, h| Some((line.left.round() as i32, y(h))));
        self.canvas.write(&far, size, 400, 0.0, TEXT, |w, h| Some((line.right.round() as i32 - w, y(h))));
    }
}

unsafe extern "system" fn procedure(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    // SAFETY: what the system handed over.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window() -> Option<HWND> {
    let class: Vec<u16> = "OldWolfLoading\0".encode_utf16().collect();
    // SAFETY: a class and a window of this thread.
    let window = unsafe {
        let instance = GetModuleHandleW(ptr::null());
        RegisterClassW(&WNDCLASSW {
            lpfnWndProc: Some(procedure),
            hInstance: instance,
            lpszClassName: class.as_ptr(),
            ..Default::default()
        });
        CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
            class.as_ptr(),
            ptr::null(),
            WS_POPUP,
            0,
            0,
            1,
            1,
            ptr::null_mut(),
            ptr::null_mut(),
            instance,
            ptr::null(),
        )
    };
    (!window.is_null()).then_some(window)
}

/// Above all while the title has the focus, else right above the title, under
/// whatever covers it.
fn place(window: HWND, title: usize, was_top: &mut Option<bool>) {
    const SAME: u32 = SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE;
    let top = crate::hud::is_owner_foreground(title);
    // SAFETY: plain queries, and changes to our own window only.
    unsafe {
        if top {
            if *was_top != Some(true) {
                SetWindowPos(window, HWND_TOPMOST, 0, 0, 0, 0, SAME);
            }
        } else {
            if *was_top != Some(false) {
                SetWindowPos(window, HWND_NOTOPMOST, 0, 0, 0, 0, SAME);
            }
            let mut above = GetWindow(title as HWND, GW_HWNDPREV);
            // Windows lays a "Ghost" with the last picture over a title that does not answer.
            while !above.is_null() && above != window && is_ghost(above) {
                above = GetWindow(above, GW_HWNDPREV);
            }
            if above != window {
                SetWindowPos(window, if above.is_null() { HWND_TOP } else { above }, 0, 0, 0, 0, SAME);
            }
        }
    }
    *was_top = Some(top);
}

fn is_ghost(window: HWND) -> bool {
    let mut name = [0u16; 16];
    // SAFETY: at most the array is written.
    let len = unsafe { GetClassNameW(window, name.as_mut_ptr(), name.len() as i32) };
    len == 5 && name[..5].iter().copied().eq("Ghost".encode_utf16())
}

/// The title's client area on the screen: its corner and its size.
fn client(title: usize) -> Option<(POINT, i32, i32)> {
    let title = title as HWND;
    let (mut area, mut corner) = (RECT::default(), POINT::default());
    // SAFETY: plain queries of the title's window; none waits for its thread.
    let there = unsafe {
        IsWindowVisible(title) != 0
            && IsIconic(title) == 0
            && GetClientRect(title, &mut area) != 0
            && ClientToScreen(title, &mut corner) != 0
    };
    let (width, height) = (area.right - area.left, area.bottom - area.top);
    (there && width >= 64 && height >= 64).then_some((corner, width, height))
}

/// Puts the canvas on the screen at `corner`.
fn show(window: HWND, canvas: &Canvas, corner: POINT) -> bool {
    let size = SIZE { cx: canvas.width, cy: canvas.height };
    // SAFETY: our own window and bitmap.
    unsafe {
        GdiFlush();
        UpdateLayeredWindow(
            window,
            ptr::null_mut(),
            &corner,
            &size,
            canvas.dc,
            &POINT::default(),
            0,
            ptr::null(),
            ULW_OPAQUE,
        ) != 0
    }
}

/// Keeps the title in its window as long as this one lies over it.
struct Windowed;

impl Windowed {
    fn new() -> Self {
        victory_hle::oldwolf_graphics::hold_full_screen(true);
        Self
    }
}

impl Drop for Windowed {
    fn drop(&mut self) {
        victory_hle::oldwolf_graphics::hold_full_screen(false);
    }
}

/// Runs on a thread of its own until the screen goes.
pub(super) fn run() {
    // SAFETY: this thread's own priority: the pipeline workers come first.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    let title = loop {
        if !super::on() {
            return;
        }
        if let Some(title) = victory_hle::oldwolf_graphics::title_window().filter(|title| client(*title).is_some()) {
            break title;
        }
        super::rest(Duration::from_millis(15));
    };
    let Some(window) = make_window() else {
        eprintln!("oldwolf loading screen | no window");
        return;
    };
    let windowed = Windowed::new();
    let began = Instant::now();
    let mut screen: Option<Screen> = None;
    let mut visible = false;
    let mut top = None;
    let mut shown: Option<f32> = None;
    let (mut pictures, mut work) = (0u32, Duration::ZERO);
    while super::on() {
        let start = Instant::now();
        // SAFETY: messages of our own window.
        unsafe {
            let mut message = MSG::default();
            while PeekMessageW(&mut message, window, 0, 0, PM_REMOVE) != 0 {
                DispatchMessageW(&message);
            }
        }
        // The menu is drawn into the title's frames, under this window.
        let area = client(title).filter(|_| !crate::hud::menu::is_open());
        let Some((corner, width, height)) = area else {
            if visible {
                // SAFETY: our own window.
                unsafe { ShowWindow(window, SW_HIDE) };
                visible = false;
            }
            super::rest(EVERY);
            continue;
        };
        if screen.as_ref().is_none_or(|screen| (screen.canvas.width, screen.canvas.height) != (width, height)) {
            screen = Screen::new(width, height);
        }
        let (Some(screen), Some((view, _))) = (&mut screen, super::view()) else {
            super::rest(EVERY);
            continue;
        };
        let turkish = crate::hud::menu::turkish();
        screen.stamp(super::card_name(), turkish);
        // It follows a jump of the count in half a second.
        shown = view.part.map(|part| shown.map_or(part, |shown| shown + (part - shown) * 0.2));
        screen.draw(&view, shown, began.elapsed().as_secs_f32(), turkish);
        if show(window, &screen.canvas, corner) {
            place(window, title, &mut top);
            if !visible {
                // SAFETY: our own window.
                unsafe { ShowWindow(window, SW_SHOWNOACTIVATE) };
                visible = true;
            }
        }
        let took = start.elapsed();
        if pictures == 0 {
            println!(
                "oldwolf loading screen | {width}x{height}, first picture {} ms after the start, made in {} ms",
                super::SCREEN.ms(), took.as_millis()
            );
        } else {
            work += took;
        }
        pictures += 1;
        super::rest(EVERY.saturating_sub(took).max(took * REST));
    }
    // SAFETY: our own window, on its thread. Gone at once: the title's picture is up.
    unsafe {
        ShowWindow(window, SW_HIDE);
        DestroyWindow(window);
    }
    drop(windowed);
    println!(
        "oldwolf loading screen | {pictures} pictures, {:.1} ms each",
        work.as_secs_f64() * 1000.0 / f64::from(pictures.saturating_sub(1).max(1))
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loading_words_count_and_name() {
        let view = |step, part, count| View { step, part, count };
        let states = view(Step::States, Some(0.647), [12_340, 65_536]);
        assert_eq!(words(&states, true), ("Grafikler hazırlanıyor   12.340 / 65.536".into(), "%64".into()));
        assert_eq!(words(&states, false), ("Preparing graphics   12,340 / 65,536".into(), "64%".into()));
        let read = view(Step::Read, None, [1_300 << 20, 5_640 << 20]);
        assert_eq!(words(&read, true), ("Hazır shader'lar okunuyor".into(), "1.300 / 5.640 MB".into()));
        assert_eq!(words(&view(Step::States, None, [900, 0]), false), ("Preparing graphics".into(), "900".into()));
        assert_eq!(words(&view(Step::Open, Some(0.99), [70_000; 2]), true), ("Oyun açılıyor".into(), "%99".into()));
        assert_eq!(words(&view(Step::Read, None, [0, 0]), true).1, "", "nothing counted yet");
        assert_eq!(short_name("AMD Radeon RX 580 Series"), "RADEON RX 580");
        assert_eq!(short_name("Radeon RX 580 Series (RADV POLARIS10)"), "RADEON RX 580");
        assert_eq!(short_name("NVIDIA GeForce RTX 4070 Ti SUPER"), "GEFORCE RTX 4070 TI SUPER");
        assert_eq!(short_name("Intel(R) Arc(TM) A770 Graphics"), "ARC A770");
    }

    /// The picture with its text as the window gets it. With
    /// `OLDWOLF_LOADING_PICTURES=<folder>` it is written there.
    #[test]
    fn loading_picture_with_its_text() {
        let folder = std::env::var_os("OLDWOLF_LOADING_PICTURES").map(std::path::PathBuf::from);
        let sizes: &[(i32, i32)] = if folder.is_some() { &[(1920, 1080), (1280, 720)] } else { &[(960, 540)] };
        let known = |part| View { step: Step::States, part: Some(part), count: [40_632, 65_536] };
        let first = View { step: Step::States, part: None, count: [12_340, 0] };
        let views = [("62-tr", known(0.62), true), ("62-en", known(0.62), false), ("99-tr", known(0.99), true), ("first-tr", first, true)];
        for &(width, height) in sizes {
            for (name, view, turkish) in views {
                let mut screen = Screen::new(width, height).unwrap();
                screen.stamp(Some("Radeon RX 580 Series"), turkish);
                screen.draw(&view, view.part, 3.0, turkish);
                let line = screen.bar.line();
                let row = |y: i32| (y * width * 4) as usize..((y + 1) * width * 4) as usize;
                let grey = |p: &&[u8]| p[1] > 100 && p[2] < p[0].saturating_add(50);
                let rows = line.y as i32 - 6..line.y as i32 + 6;
                let letters: usize = rows.map(|y| screen.canvas.pixels()[row(y)].chunks_exact(4).filter(grey).count()).sum();
                assert!(letters > 80, "{name} at {width}x{height}: text of {letters} pixels");
                let Some(folder) = &folder else { continue };
                let pixels = screen.canvas.pixels();
                let mut file = b"BM".to_vec();
                for word in [54 + pixels.len() as i32, 0, 54, 40, width, -height, 1 | 32 << 16, 0, pixels.len() as i32, 0, 0, 0, 0] {
                    file.extend(word.to_le_bytes());
                }
                file.extend(pixels.iter());
                std::fs::write(folder.join(format!("loading-{name}-{width}x{height}.bmp")), file).unwrap();
            }
        }
    }
}
