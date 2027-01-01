//! F7: the picture in the window as a PNG on the desktop and on the clipboard
//! (`SCREENSHOT_KEY`). It is copied on the card with the frame it belongs to,
//! and read, packed and written on a thread of its own: no frame waits for it.

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use anyhow::{Context, Result, ensure};
use ash::vk;

use crate::gpu::Gpu;
use crate::memory::{Buffer, Placement};

static ASKED: AtomicBool = AtomicBool::new(false);

/// The next picture for the window is to be kept.
pub(crate) fn ask() {
    ASKED.store(true, Relaxed);
}

/// The copy of a picture, good when its frame's fence is through.
pub(crate) struct Shot {
    buffer: Buffer,
    size: [u32; 2],
    /// Its bytes are blue, green, red; else red, green, blue.
    blue_first: bool,
    frame_ms: f32,
}

impl Shot {
    /// Records the copy of `image`, `layout` now and `TRANSFER_SRC_OPTIMAL` after, if one is asked for.
    /// SAFETY: `cmd` is open, and `image` of `extent` has `TRANSFER_SRC` in its usage.
    pub(crate) unsafe fn record(gpu: &Arc<Gpu>, cmd: vk::CommandBuffer, image: vk::Image, layout: vk::ImageLayout,
        extent: vk::Extent2D, format: vk::Format) -> Option<Self> {
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        if !ASKED.load(Relaxed) || !ASKED.swap(false, Relaxed) {
            return None;
        }
        let blue_first = match format {
            vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => false,
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => true,
            _ => {
                println!("oldwolf screenshot | the window's {format:?} cannot be written");
                return None;
            }
        };
        let bytes = u64::from(extent.width) * u64::from(extent.height) * 4;
        let buffer = match Buffer::new(gpu, bytes, Placement::Mapped) {
            Ok(buffer) => buffer,
            Err(error) => {
                println!("oldwolf screenshot | no memory: {error:#}");
                return None;
            }
        };
        let range = crate::wsi::color_range();
        let to = [vk::ImageMemoryBarrier2::default().image(image).subresource_range(range)
            .old_layout(layout).new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_stage_mask(Stage::ALL_COMMANDS).src_access_mask(Access::MEMORY_WRITE)
            .dst_stage_mask(Stage::COPY).dst_access_mask(Access::TRANSFER_READ)];
        let layer = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
        let whole = [vk::BufferImageCopy::default().image_subresource(layer)
            .image_extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })];
        unsafe {
            gpu.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to));
            gpu.device.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer.handle, &whole);
            crate::copy_backing::barrier(&gpu.device, cmd, Stage::COPY, Access::TRANSFER_WRITE, Stage::HOST, Access::HOST_READ);
        }
        Some(Self { buffer, size: [extent.width, extent.height], blue_first, frame_ms: crate::hud::menu::wall_ms() })
    }

    /// Writes it in the background. Its frame is done.
    pub(crate) fn keep(self) {
        let made = std::thread::Builder::new().name("oldwolf-screenshot".into()).spawn(move || match self.write(&folder()) {
            Ok(path) => {
                let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
                println!("oldwolf screenshot | {name}");
                crate::hud::menu::say_screenshot(Some(&name));
            }
            Err(error) => {
                println!("oldwolf screenshot | failed: {error:#}");
                crate::hud::menu::say_screenshot(None);
            }
        });
        if let Err(error) = made {
            println!("oldwolf screenshot | failed: {error}");
        }
    }

    fn write(self, folder: &Path) -> Result<PathBuf> {
        let Self { buffer, size: [w, h], blue_first, frame_ms } = self;
        let mapped = buffer.mapping().context("its memory cannot be read")?;
        // SAFETY: the buffer is this large, and the card is done with it.
        let pixels = unsafe { std::slice::from_raw_parts(mapped.as_ptr().cast::<u8>(), w as usize * h as usize * 4) }.to_vec();
        drop(buffer);
        let rows = bgr_rows(&pixels, w as usize, blue_first);
        let path = free_name(folder, frame_ms, local_time());
        save_png(&path, [w, h], &rows)?;
        if !cfg!(test) {
            to_clipboard([w, h], &rows);
        }
        Ok(path)
    }
}

/// 24-bit rows from the top, each filled up to 4 bytes, as Windows has them.
fn bgr_rows(pixels: &[u8], width: usize, blue_first: bool) -> Vec<u8> {
    let stride = (width * 3).next_multiple_of(4);
    let mut out = vec![0u8; stride * (pixels.len() / (width * 4))];
    for (to, from) in out.chunks_exact_mut(stride).zip(pixels.chunks_exact(width * 4)) {
        for (to, p) in to.chunks_exact_mut(3).zip(from.chunks_exact(4)) {
            to.copy_from_slice(&if blue_first { [p[0], p[1], p[2]] } else { [p[2], p[1], p[0]] });
        }
    }
    out
}

/// goldwolf_54ms_09.40.png; _2, _3 for more in one minute.
fn free_name(folder: &Path, frame_ms: f32, [hour, minute]: [u16; 2]) -> PathBuf {
    let ms = if frame_ms >= 1.0 { format!("{frame_ms:.0}ms_") } else { String::new() };
    let stem = format!("goldwolf_{ms}{hour:02}.{minute:02}");
    std::iter::once(folder.join(format!("{stem}.png")))
        .chain((2..).map(|n| folder.join(format!("{stem}_{n}.png"))))
        .find(|p| !p.exists())
        .unwrap()
}

#[link(name = "gdiplus")]
unsafe extern "system" {
    fn GdiplusStartup(token: *mut usize, input: *const StartupInput, output: *mut c_void) -> i32;
    fn GdiplusShutdown(token: usize);
    fn GdipCreateBitmapFromScan0(w: i32, h: i32, stride: i32, format: i32, scan0: *const u8, bitmap: *mut *mut c_void) -> i32;
    fn GdipSaveImageToFile(image: *mut c_void, name: *const u16, encoder: *const [u8; 16], parameters: *const c_void) -> i32;
    fn GdipDisposeImage(image: *mut c_void) -> i32;
}

#[repr(C)]
struct StartupInput {
    version: u32,
    debug: *const c_void,
    no_thread: i32,
    no_codecs: i32,
}

#[link(name = "user32")]
unsafe extern "system" {
    fn OpenClipboard(owner: *mut c_void) -> i32;
    fn EmptyClipboard() -> i32;
    fn SetClipboardData(format: u32, memory: *mut c_void) -> *mut c_void;
    fn CloseClipboard() -> i32;
    fn MessageBeep(kind: u32) -> i32;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalAlloc(flags: u32, bytes: usize) -> *mut c_void;
    fn GlobalLock(memory: *mut c_void) -> *mut c_void;
    fn GlobalUnlock(memory: *mut c_void) -> i32;
    fn GlobalFree(memory: *mut c_void) -> *mut c_void;
    fn GetLocalTime(time: *mut [u16; 8]);
}

#[link(name = "shell32")]
unsafe extern "system" {
    fn SHGetFolderPathW(owner: *mut c_void, folder: i32, token: *mut c_void, flags: u32, path: *mut u16) -> i32;
}

fn local_time() -> [u16; 2] {
    let mut t = [0u16; 8];
    // SAFETY: a SYSTEMTIME is these eight numbers.
    unsafe { GetLocalTime(&mut t) };
    [t[4], t[5]]
}

/// The desktop.
fn folder() -> PathBuf {
    use std::os::windows::ffi::OsStringExt;
    const DESKTOP: i32 = 0x10;
    let mut path = [0u16; 260];
    // SAFETY: the call writes at most MAX_PATH letters with a 0 at their end.
    let found = unsafe { SHGetFolderPathW(std::ptr::null_mut(), DESKTOP, std::ptr::null_mut(), 0, path.as_mut_ptr()) } == 0;
    let end = path.iter().position(|&c| c == 0).unwrap_or(0);
    if found && !cfg!(test) { std::ffi::OsString::from_wide(&path[..end]).into() } else { std::env::temp_dir() }
}

fn save_png(path: &Path, [w, h]: [u32; 2], rows: &[u8]) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    /// 24 bits, blue first.
    const FORMAT: i32 = 0x0002_1808;
    /// {557cf406-1a04-11d3-9a73-0000f81ef32e}
    const PNG: [u8; 16] = [0x06, 0xF4, 0x7C, 0x55, 0x04, 0x1A, 0xD3, 0x11, 0x9A, 0x73, 0x00, 0x00, 0xF8, 0x1E, 0xF3, 0x2E];
    let stride = (w as usize * 3).next_multiple_of(4);
    ensure!(rows.len() == stride * h as usize, "{} bytes for {w}x{h}", rows.len());
    let name: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let input = StartupInput { version: 1, debug: std::ptr::null(), no_thread: 0, no_codecs: 0 };
    // SAFETY: `rows` outlives the bitmap made over it, and everything made here is given back.
    unsafe {
        let mut token = 0;
        ensure!(GdiplusStartup(&mut token, &input, std::ptr::null_mut()) == 0, "GDI+ did not start");
        let mut bitmap = std::ptr::null_mut();
        let mut state = GdipCreateBitmapFromScan0(w as i32, h as i32, stride as i32, FORMAT, rows.as_ptr(), &mut bitmap);
        if state == 0 {
            state = GdipSaveImageToFile(bitmap, name.as_ptr(), &PNG, std::ptr::null());
            GdipDisposeImage(bitmap);
        }
        GdiplusShutdown(token);
        ensure!(state == 0, "GDI+ says {state} for {}", path.display());
    }
    Ok(())
}

/// For Ctrl+V. Another program may hold the clipboard: then the file has to do.
fn to_clipboard([w, h]: [u32; 2], rows: &[u8]) {
    const CF_DIB: u32 = 8;
    const MOVEABLE: u32 = 2;
    let stride = (w as usize * 3).next_multiple_of(4);
    let mut head = [0u32; 10];
    head[..5].copy_from_slice(&[40, w, h, 1 | 24 << 16, 0]);
    head[5] = rows.len() as u32;
    // SAFETY: plain Win32 calls; the block is as large as what goes into it, and belongs to the clipboard once it is set.
    unsafe {
        let block = GlobalAlloc(MOVEABLE, 40 + rows.len());
        let to = if block.is_null() { block } else { GlobalLock(block) }.cast::<u8>();
        if to.is_null() {
            return;
        }
        to.copy_from_nonoverlapping(head.as_ptr().cast(), 40);
        // From the lowest row up.
        for (i, row) in rows.chunks_exact(stride).rev().enumerate() {
            to.add(40 + i * stride).copy_from_nonoverlapping(row.as_ptr(), stride);
        }
        GlobalUnlock(block);
        let open = (0..5).any(|_| {
            OpenClipboard(std::ptr::null_mut()) != 0 || {
                std::thread::sleep(std::time::Duration::from_millis(50));
                false
            }
        });
        let set = open && EmptyClipboard() != 0 && !SetClipboardData(CF_DIB, block).is_null();
        if open {
            CloseClipboard();
        }
        if !set {
            GlobalFree(block);
        }
        MessageBeep(0x40);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn size_of_png(path: &Path) -> [u32; 2] {
        let png = std::fs::read(path).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        [16, 20].map(|i| u32::from_be_bytes(png[i..i + 4].try_into().unwrap()))
    }

    #[test]
    fn a_picture_gets_a_free_name_and_is_a_png() {
        let dir = tempfile::tempdir().unwrap();
        assert!(free_name(dir.path(), 54.4, [9, 5]).ends_with("goldwolf_54ms_09.05.png"));
        let rows = bgr_rows(&[10, 20, 30, 255].repeat(5 * 3), 5, false);
        assert_eq!((rows.len(), &rows[..3]), (16 * 3, &[30u8, 20, 10][..]));
        for end in ["goldwolf_21.40.png", "goldwolf_21.40_2.png", "goldwolf_21.40_3.png"] {
            let path = free_name(dir.path(), 0.0, [21, 40]);
            assert!(path.ends_with(end), "{path:?}");
            save_png(&path, [5, 3], &rows).unwrap();
            assert_eq!(size_of_png(&path), [5, 3]);
        }
    }

    /// From an image on the card to the file, as the window does it.
    #[test]
    fn gpu_a_screenshot_is_what_the_image_holds() {
        let gpu = Gpu::open().expect("Vulkan device");
        let extent = vk::Extent3D { width: 30, height: 20, depth: 1 };
        let image = crate::image::Image::new(&gpu, 28, vk::ImageType::TYPE_2D, extent, 1, 1, 1).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let d = &gpu.device;
        // SAFETY: everything lives until the fence is through.
        unsafe {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None).unwrap();
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            image.clear(cmd, [1.0, 0.2, 0.0, 1.0], false);
            let extent = vk::Extent2D { width: 30, height: 20 };
            let record = || Shot::record(&gpu, cmd, image.image, vk::ImageLayout::GENERAL, extent, vk::Format::R8G8B8A8_UNORM);
            assert!(record().is_none(), "nobody asked");
            ask();
            let shot = record().expect("asked for");
            d.end_command_buffer(cmd).unwrap();
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            crate::copy_backing::submit(&gpu, &[vk::CommandBufferSubmitInfo::default().command_buffer(cmd)], fence).unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            let first = shot.buffer.mapping().unwrap().as_ptr().cast::<[u8; 4]>().read();
            assert_eq!(first, [255, 51, 0, 255]);
            assert_eq!(size_of_png(&shot.write(dir.path()).unwrap()), [30, 20]);
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }
    }
}
