//! The menu's font: Segoe UI drawn once by Windows into the HUD's atlas, with
//! the letters of the menu's languages and their own widths. Sizes are for an
//! output 1080 lines high; other outputs scale the quads.

use std::ptr;
use std::sync::OnceLock;

use windows_sys::Win32::Graphics::Gdi::{
    ANTIALIASED_QUALITY, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CLIP_DEFAULT_PRECIS, CreateCompatibleDC,
    CreateDIBSection, CreateFontW, DEFAULT_CHARSET, DIB_RGB_COLORS, DeleteDC, DeleteObject, GdiFlush,
    GetTextExtentPoint32W, GetTextMetricsW, OUT_DEFAULT_PRECIS, SelectObject, SetBkMode, SetTextColor,
    TEXTMETRICW, TRANSPARENT, TextOutW,
};

use super::{ATLAS_H, ATLAS_W, QuadWriter};

/// First atlas row of the font (the bitmap font and the logo are above).
const TOP: u32 = 128;
/// Letters that are not ASCII.
const MORE: &str = "çğıöşüÇĞİÖŞÜ·→↑↓←•‹›";
const COUNT: usize = 95 + 20;
/// All that `Face::Title` has: every letter of it would not fit the atlas.
const TITLE: &str = "GoldWf0123456789.ps";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Face {
    Small,
    Body,
    Bold,
    Title,
}

/// (height in pixels, weight) by `Face`.
const FACES: [(i32, i32); 4] = [(17, 400), (21, 400), (21, 600), (30, 600)];

#[derive(Clone, Copy, Default)]
struct Glyph {
    x: u16,
    y: u16,
    w: u16,
    h: u16,
    /// Pixels drawn left of the pen; under 0 it begins right of it.
    left: i16,
    advance: f32,
}

pub(crate) struct Sheet {
    glyphs: [[Glyph; COUNT]; 4],
    /// Line height by `Face`.
    line: [f32; 4],
    /// Coverage of the atlas rows from `TOP` on.
    pixels: Vec<u8>,
}

fn slot(c: char) -> usize {
    match c {
        ' '..='~' => c as usize - 0x20,
        _ => MORE.chars().position(|m| m == c).map_or('?' as usize - 0x20, |i| 95 + i),
    }
}

pub(super) fn sheet() -> &'static Sheet {
    static SHEET: OnceLock<Sheet> = OnceLock::new();
    SHEET.get_or_init(draw_sheet)
}

/// Every letter of every face, one after the other in rows.
fn draw_sheet() -> Sheet {
    const SIDE: i32 = 64;
    /// Room for what a letter draws outside its own width.
    const EDGE: i32 = 3;
    let rows = ATLAS_H - TOP;
    let mut out = Sheet {
        glyphs: [[Glyph::default(); COUNT]; 4],
        line: [0.0; 4],
        pixels: vec![0; (ATLAS_W * rows) as usize],
    };
    let name: Vec<u16> = "Segoe UI\0".encode_utf16().collect();
    let info = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: SIDE,
            biHeight: -SIDE,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB,
            ..Default::default()
        },
        ..Default::default()
    };
    // SAFETY: a memory device context with one 64x64 bitmap of its own, read
    // only inside its bounds after GDI is done, and all of it freed.
    unsafe {
        let dc = CreateCompatibleDC(ptr::null_mut());
        let mut bits: *mut core::ffi::c_void = ptr::null_mut();
        let bitmap = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &mut bits, ptr::null_mut(), 0);
        if dc.is_null() || bitmap.is_null() || bits.is_null() {
            eprintln!("oldwolf menu | no font: GDI gave no bitmap");
            return out;
        }
        let old_bitmap = SelectObject(dc, bitmap);
        SetBkMode(dc, TRANSPARENT as _);
        SetTextColor(dc, 0x00FF_FFFF);
        let pixels = std::slice::from_raw_parts_mut(bits.cast::<u8>(), (SIDE * SIDE * 4) as usize);
        let (mut x, mut y, mut row_h) = (0u32, 0u32, 0u32);
        for (face, &(size, weight)) in FACES.iter().enumerate() {
            let font = CreateFontW(
                -size,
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
            let old_font = SelectObject(dc, font);
            let mut metrics: TEXTMETRICW = std::mem::zeroed();
            GetTextMetricsW(dc, &mut metrics);
            out.line[face] = metrics.tmHeight as f32;
            let h = metrics.tmHeight.clamp(1, SIDE) as u32;
            for (n, c) in (' '..='~').chain(MORE.chars()).enumerate() {
                if face == Face::Title as usize && c != ' ' && !TITLE.contains(c) {
                    continue;
                }
                let mut unit = [0u16; 2];
                let text = c.encode_utf16(&mut unit);
                let mut extent = std::mem::zeroed();
                GetTextExtentPoint32W(dc, text.as_ptr(), text.len() as i32, &mut extent);
                let drawn = (extent.cx + 2 * EDGE).clamp(1, SIDE) as u32;
                pixels.fill(0);
                TextOutW(dc, EDGE, 0, text.as_ptr(), text.len() as i32);
                GdiFlush();
                // Only the columns it has something in: all four faces fit then.
                let ink = |gx: &u32| (0..h).any(|gy| pixels[((gy * SIDE as u32 + gx) * 4 + 1) as usize] != 0);
                let from_x = (0..drawn).find(ink).unwrap_or(0);
                let w = (0..drawn).rev().find(ink).map_or(1, |last| last + 1 - from_x);
                if x + w + 1 > ATLAS_W {
                    x = 0;
                    y += row_h + 1;
                    row_h = 0;
                }
                if y + h > rows {
                    eprintln!("oldwolf menu | the font does not fit the atlas");
                    break;
                }
                for gy in 0..h {
                    for gx in 0..w {
                        let from = ((gy * SIDE as u32 + from_x + gx) * 4) as usize;
                        out.pixels[((y + gy) * ATLAS_W + x + gx) as usize] = pixels[from + 1];
                    }
                }
                out.glyphs[face][n] = Glyph {
                    x: x as u16,
                    y: (TOP + y) as u16,
                    w: w as u16,
                    h: h as u16,
                    left: EDGE as i16 - from_x as i16,
                    advance: extent.cx as f32,
                };
                x += w + 1;
                row_h = row_h.max(h);
            }
            SelectObject(dc, old_font);
            DeleteObject(font);
        }
        SelectObject(dc, old_bitmap);
        DeleteObject(bitmap);
        DeleteDC(dc);
    }
    out
}

/// Puts the font into the atlas (white, its coverage as alpha).
pub(super) fn into_atlas(atlas: &mut [u8]) {
    let start = (TOP * ATLAS_W * 4) as usize;
    for (to, &a) in atlas[start..].chunks_exact_mut(4).zip(&sheet().pixels) {
        to.copy_from_slice(&[255, 255, 255, a]);
    }
}

/// Width of `s` at scale 1.
pub(crate) fn width(face: Face, s: &str) -> f32 {
    let glyphs = &sheet().glyphs[face as usize];
    s.chars().map(|c| glyphs[slot(c)].advance).sum()
}

pub(crate) fn line_height(face: Face) -> f32 {
    sheet().line[face as usize]
}

/// The longest start of `s` that is at most `room` wide.
pub(crate) fn fit(face: Face, s: &str, room: f32) -> &str {
    let glyphs = &sheet().glyphs[face as usize];
    let mut w = 0.0;
    for (i, c) in s.char_indices() {
        w += glyphs[slot(c)].advance;
        if w > room {
            return s[..i].trim_end();
        }
    }
    s
}

/// `s` in two lines at most `room` wide, broken at a space.
pub(crate) fn wrap(face: Face, s: &str, room: f32) -> (&str, &str) {
    let first = fit(face, s, room);
    if first.len() == s.len() {
        return (s, "");
    }
    let cut = if s[first.len()..].starts_with(' ') { first.len() } else { first.rfind(' ').unwrap_or(first.len()) };
    (&s[..cut], fit(face, s[cut..].trim_start(), room))
}

impl QuadWriter<'_> {
    /// Text of the menu's font with its line's top at `y`. Returns its end x.
    pub(super) fn say(&mut self, face: Face, x: f32, y: f32, k: f32, color: u32, s: &str) -> f32 {
        let glyphs = &sheet().glyphs[face as usize];
        let mut pen = x;
        let y = y.round();
        for c in s.chars() {
            let g = &glyphs[slot(c)];
            if c != ' ' && g.w > 0 {
                let left = (pen - f32::from(g.left) * k).round();
                self.sprite(
                    left,
                    y,
                    f32::from(g.w) * k,
                    f32::from(g.h) * k,
                    u32::from(g.x),
                    u32::from(g.y),
                    u32::from(g.w),
                    u32::from(g.h),
                    color,
                );
            }
            pen += g.advance * k;
        }
        pen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menu_font_has_every_letter() {
        assert_eq!(MORE.chars().count(), 20);
        let s = sheet();
        for face in [Face::Small, Face::Body, Face::Bold, Face::Title] {
            assert!(line_height(face) >= FACES[face as usize].0 as f32);
            for c in ('!'..='~').chain(MORE.chars()).filter(|&c| face != Face::Title || TITLE.contains(c)) {
                let g = &s.glyphs[face as usize][slot(c)];
                assert!(g.advance > 0.0 && g.w > 0, "{face:?} {c}");
                let ink = (0..u32::from(g.h)).any(|y| {
                    (0..u32::from(g.w)).any(|x| {
                        s.pixels[((u32::from(g.y) - TOP + y) * ATLAS_W + u32::from(g.x) + x) as usize] > 100
                    })
                });
                assert!(ink, "{face:?} {c} is empty");
            }
        }
        assert_ne!(slot('ğ'), slot('?'));
    }

    #[test]
    fn menu_title_has_its_letters() {
        assert!("GoldWolf0123456789.fps".chars().all(|c| TITLE.contains(c)));
    }

    #[test]
    fn menu_text_wraps_at_a_space() {
        let s = "Ağaçlar ne kadar uzaktan görünsün";
        let (a, b) = wrap(Face::Body, s, width(Face::Body, "Ağaçlar ne kadar uz"));
        assert_eq!((a, b), ("Ağaçlar ne kadar", "uzaktan görünsün"));
        assert_eq!(wrap(Face::Body, s, 10_000.0), (s, ""));
    }
}
