//! The picture of the loading screen: a gold bar that a light uncovers.
//!
//! It was drawn once as a surface under studio light (`planes.py`) and taken
//! apart into planes of 8 bits. The picture for any part of the way is put
//! together from them with tables alone, a few milliseconds of one processor
//! thread: the card and the pipeline workers have better things to do then.

use std::f32::consts::TAU;

/// The size the planes were drawn for.
const W: f32 = 1920.0;
const H: f32 = 1080.0;
const GOLD: [f32; 3] = [1.0, 0.60, 0.19];
/// Gold where it mirrors the dark.
const DEEP: [f32; 3] = [1.0, 0.50, 0.11];

const PLANES: &[u8] = include_bytes!("bar.bin");

/// Where the line of text goes, in pixels of the window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Line {
    pub(crate) left: f32,
    pub(crate) right: f32,
    /// The middle of the letters.
    pub(crate) y: f32,
    /// How large everything is against 1920x1080.
    pub(crate) scale: f32,
}

/// Letters to stamp into the bar: how much of each pixel they cover.
pub(crate) struct Letters {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) cover: Vec<u8>,
}

fn step(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn byte(x: f32) -> u8 {
    (x * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// The light a plane's byte stands for: 8.25 stops, 2 % a step.
fn light(v: usize) -> f32 {
    (v as f32 / 255.0 * 8.25 - 6.0).exp2()
}

/// Light to a colour of the screen; what is very bright keeps some of its hue.
fn tone(c: [f32; 3]) -> [u8; 3] {
    let film = |c: f32| ((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)).clamp(0.0, 1.0);
    let c = c.map(|c| c.max(1e-6));
    let most = c[0].max(c[1]).max(c[2]);
    let fade = 1.0 - 0.35 * (most - 0.9).clamp(0.0, 1.6) / 1.6;
    c.map(|c| byte((0.45 * film(c) + 0.55 * film(most) * (c / most).powf(fade)).clamp(0.0, 1.0).powf(1.0 / 2.2)))
}

/// Gold with this much light on it, `strong` times that of the drawing.
fn gold(e: f32, strong: f32) -> [f32; 3] {
    let dark = (1.0 - e).clamp(0.0, 1.0) * 0.8;
    std::array::from_fn(|i| GOLD[i] * (DEEP[i] / GOLD[i]).powf(dark) * e * strong)
}

/// Colours by two bytes.
struct Table(Box<[[u8; 3]]>);

impl Table {
    fn new(color: impl Fn(usize, usize) -> [f32; 3]) -> Self {
        Self((0..256 * 256).map(|n| tone(color(n >> 8, n & 255))).collect())
    }

    #[inline(always)]
    fn at(&self, a: u8, b: u8) -> [u8; 3] {
        self.0[usize::from(a) << 8 | usize::from(b)]
    }
}

// ---- The planes ----

struct Plane {
    width: usize,
    height: usize,
    /// Pixels of the drawing per pixel of the plane.
    every: usize,
    bytes: Vec<u8>,
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (now, rest) = self.0.split_at(n);
        self.0 = rest;
        now
    }

    fn half(&mut self) -> usize {
        usize::from(u16::from_le_bytes(self.take(2).try_into().unwrap()))
    }

    fn word(&mut self) -> usize {
        u32::from_le_bytes(self.take(4).try_into().unwrap()) as usize
    }

    fn plane(&mut self) -> Plane {
        let (width, height) = (self.half(), self.half());
        let kind = self.take(2);
        let fine = self.half() as f32 / 256.0;
        let (size, packed) = (self.word(), self.word());
        let mut raw = vec![0; size];
        let mut state = zlib_rs::Inflate::new(true, 15);
        let done = state.decompress(self.take(packed), &mut raw, zlib_rs::InflateFlush::Finish);
        assert!(matches!(done, Ok(zlib_rs::Status::StreamEnd)), "the loading screen's picture is broken");
        let bytes = if kind[1] == 0 { differences(raw, width) } else { blocks(&raw, width, height, fine) };
        Plane { width, height, every: usize::from(kind[0]), bytes }
    }
}

/// Each byte is the difference to the one on its left.
fn differences(mut raw: Vec<u8>, width: usize) -> Vec<u8> {
    for row in raw.chunks_exact_mut(width) {
        let mut before = 0u8;
        for byte in row {
            before = before.wrapping_add(*byte);
            *byte = before;
        }
    }
    raw
}

/// 8x8 blocks of cosines: all first numbers, then all second ones and so on
/// along the diagonals. The numbers over a byte stand in front.
fn blocks(raw: &[u8], width: usize, height: usize, fine: f32) -> Vec<u8> {
    let long = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
    let mut long_ones = raw[4..4 + long].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]));
    let raw = &raw[4 + long..];
    let across = width.div_ceil(8);
    let count = across * height.div_ceil(8);
    let mut order: Vec<usize> = (0..64).collect();
    order.sort_by_key(|i| {
        let (u, v) = (i / 8, i % 8);
        (u + v, if (u + v) % 2 == 1 { u } else { v })
    });
    let mut number = vec![[0f32; 64]; count];
    for (n, &place) in order.iter().enumerate() {
        let step = fine * (1.0 + 0.55 * (place / 8 + place % 8) as f32);
        let mut sum = 0i32;
        for (block, &b) in number.iter_mut().zip(&raw[n * count..][..count]) {
            let value = if b == 128 { i32::from(long_ones.next().unwrap_or(0)) } else { i32::from(b as i8) };
            // The first numbers, the blocks' means, are differences.
            sum = if n == 0 { sum + value } else { value };
            block[place] = sum as f32 * step;
        }
    }
    let wave: [[f32; 8]; 8] = std::array::from_fn(|u| {
        std::array::from_fn(|x| {
            let high = if u == 0 { 0.125f32.sqrt() } else { 0.5 };
            high * ((2 * x + 1) as f32 * u as f32 * std::f32::consts::PI / 16.0).cos()
        })
    });
    let mut out = vec![0; width * height];
    for (n, block) in number.iter().enumerate() {
        let (left, top) = (n % across * 8, n / across * 8);
        let mut half = [[0f32; 8]; 8];
        for (u, row) in block.chunks_exact(8).enumerate() {
            if row.iter().all(|&c| c == 0.0) {
                continue;
            }
            let line: [f32; 8] = std::array::from_fn(|x| (0..8).map(|v| row[v] * wave[v][x]).sum());
            for (y, half) in half.iter_mut().enumerate() {
                for x in 0..8 {
                    half[x] += line[x] * wave[u][y];
                }
            }
        }
        for (y, half) in half.iter().enumerate().take(height - top) {
            for (x, value) in half.iter().enumerate().take(width - left) {
                out[(top + y) * width + left + x] = (value + 128.5).clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// How the drawing lies in the window: whole and in the middle, and what is
/// beside it goes on as its edge.
#[derive(Clone, Copy)]
struct Fit {
    width: usize,
    height: usize,
    scale: f32,
}

impl Fit {
    fn new(width: usize, height: usize) -> Self {
        Self { width, height, scale: (width as f32 / W).min(height as f32 / H).max(0.05) }
    }

    /// A pixel's place in the drawing.
    fn x(&self, x: usize) -> f32 {
        (x as f32 + 0.5 - self.width as f32 / 2.0) / self.scale + W / 2.0
    }

    fn y(&self, y: usize) -> f32 {
        (y as f32 + 0.5 - self.height as f32 / 2.0) / self.scale + H / 2.0
    }

    /// And back.
    fn to_x(&self, x: f32) -> f32 {
        (x - W / 2.0) * self.scale + self.width as f32 / 2.0
    }

    fn to_y(&self, y: f32) -> f32 {
        (y - H / 2.0) * self.scale + self.height as f32 / 2.0
    }

    /// For each pixel of a side: the two of `size` around it, and 0..256
    /// between them.
    fn around(at: impl Fn(usize) -> f32, count: usize, every: usize, size: usize) -> Vec<(usize, usize, i32)> {
        (0..count)
            .map(|n| {
                let place = (at(n) / every as f32 - 0.5).clamp(0.0, (size - 1) as f32);
                let low = (place as usize).min(size - 1);
                (low, (low + 1).min(size - 1), ((place - low as f32) * 256.0) as i32)
            })
            .collect()
    }

    fn plane(&self, plane: &Plane) -> Vec<u8> {
        let rows = Self::around(|y| self.y(y), self.height, plane.every, plane.height);
        let columns = Self::around(|x| self.x(x), self.width, plane.every, plane.width);
        let mut out = Vec::with_capacity(self.width * self.height);
        for &(a, b, down) in &rows {
            let (a, b) = (&plane.bytes[a * plane.width..][..plane.width], &plane.bytes[b * plane.width..][..plane.width]);
            out.extend(columns.iter().map(|&(l, r, right)| {
                let mix = |row: &[u8]| i32::from(row[l]) * (256 - right) + i32::from(row[r]) * right;
                ((mix(a) * (256 - down) + mix(b) * down + (1 << 15)) >> 16) as u8
            }));
        }
        out
    }
}

// ---- The picture ----

/// The bar's ends and middle in the drawing.
const LEFT: f32 = 340.0;
const RIGHT: f32 = 1580.0;
const MIDDLE: f32 = 507.6;

pub(crate) struct Bar {
    fit: Fit,
    /// Light on the metal, and before the letters were stamped into it.
    metal: Vec<u8>,
    plain: Vec<u8>,
    /// 255 on the bar.
    inside: Vec<u8>,
    /// Outside: 255 at the bar, less the farther from it.
    near: Vec<u8>,
    gold: Table,
    ground: Table,
    /// 256x256 of a fine grain that hides the steps of 8 bits.
    grain: Vec<i8>,
}

#[inline(always)]
fn put(out: &mut [u8], [r, g, b]: [u8; 3], grain: i8) {
    let put = |c: u8| (i32::from(c) + i32::from(grain)).clamp(0, 255) as u8;
    out.copy_from_slice(&[put(b), put(g), put(r), 255]);
}

#[inline(always)]
fn mix(a: [u8; 3], b: [u8; 3], part: u8) -> [u8; 3] {
    let t = i32::from(part) + i32::from(part >> 7);
    std::array::from_fn(|i| (i32::from(a[i]) + (((i32::from(b[i]) - i32::from(a[i])) * t) >> 8)) as u8)
}

/// The light by its byte: fine steps where it is dark.
fn strength(byte: usize) -> f32 {
    let x = byte as f32 / 255.0;
    x * x * 1.7
}

fn grain() -> Vec<i8> {
    let mut seed = 0x9e37_79b9u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 24) as i32
    };
    (0..256 * 256).map(|_| ((next() + next() + next() + next() - 510) / 59).clamp(-7, 7) as i8).collect()
}

impl Bar {
    /// For a window of this size.
    pub(crate) fn new(width: usize, height: usize) -> Self {
        let fit = Fit::new(width.max(1), height.max(1));
        let mut planes = Reader(PLANES);
        let plain = fit.plane(&planes.plane());
        let inside = fit.plane(&planes.plane());
        let near = fit.plane(&planes.plane());
        Self {
            fit,
            metal: plain.clone(),
            plain,
            inside,
            near,
            gold: Table::new(|v, lit| gold(light(v), strength(lit))),
            ground: Table::new(|near, lit| {
                let (near, lit) = (near.max(1) as f32 / 255.0, lit as f32 / 255.0);
                let slate = 0.0052 * (1.0 + 1.8 * lit * near.powf(90.0 / 260.0));
                let shadow = 1.0 - 0.85 * near.powf(90.0 / 14.0);
                std::array::from_fn(|i| (slate * [1.0, 0.97, 0.93][i] + near * lit * 0.016 * GOLD[i]) * shadow)
            }),
            grain: grain(),
        }
    }

    fn line_at(&self, left: f32, right: f32, y: f32) -> Line {
        Line { left: self.fit.to_x(left), right: self.fit.to_x(right), y: self.fit.to_y(y), scale: self.fit.scale }
    }

    /// Where the text goes.
    pub(crate) fn line(&self) -> Line {
        self.line_at(LEFT + 8.0, RIGHT - 8.0, MIDDLE + 364.0)
    }

    /// The room for letters at the bar's lower corners: where the left ones
    /// start and the right ones end, and how wide both may be.
    pub(crate) fn corners(&self) -> (Line, f32) {
        (self.line_at(LEFT + 78.0, RIGHT - 78.0, MIDDLE + 207.0), 285.0 * self.fit.scale)
    }

    /// Stamps letters into the bar, in place of all earlier ones: each with
    /// the pixel of its left upper corner.
    pub(crate) fn stamp(&mut self, letters: &[(i32, i32, Letters)]) {
        self.metal.copy_from_slice(&self.plain);
        let (width, height) = (self.fit.width as i32, self.fit.height as i32);
        for (left, top, letters) in letters {
            let (w, h) = (letters.width as i32, letters.height as i32);
            let cover = |x: i32, y: i32| {
                if (0..w).contains(&x) && (0..h).contains(&y) { i32::from(letters.cover[(y * w + x) as usize]) } else { 0 }
            };
            for y in -1..=h {
                for x in -1..=w {
                    let (px, py) = (left + x, top + y);
                    if !(0..width).contains(&px) || !(0..height).contains(&py) {
                        continue;
                    }
                    // The upper wall of a letter turns from the light, the lower one to it.
                    let slope = cover(x, y - 1) - cover(x, y + 1) + (cover(x - 1, y) - cover(x + 1, y)) / 3;
                    let pixel = &mut self.metal[(py * width + px) as usize];
                    *pixel = (i32::from(*pixel) + slope * 48 / 255 - cover(x, y) * 15 / 255).clamp(0, 255) as u8;
                }
            }
        }
    }

    /// The light along its slanted front: on the metal, and around the bar.
    fn lights(&self, part: Option<f32>, time: f32) -> Vec<[u8; 2]> {
        let (width, height) = (self.fit.width, self.fit.height);
        let breath = 0.55 + 0.12 * (time * 1.1).sin();
        (0..width + height / 4 + 2)
            .map(|n| {
                // Its place in the drawing, on the row of the bar's middle.
                let x = (n as f32 + 0.5 - width as f32 / 2.0 - height as f32 / 8.0) / self.fit.scale
                    + W / 2.0
                    + (H / 2.0 - MIDDLE) * 0.25;
                let (lit, edge) = match part {
                    Some(part) => {
                        let front = LEFT - 140.0 + (RIGHT - LEFT + 280.0) * part.clamp(0.0, 1.0);
                        (1.0 - step(-150.0, 150.0, x - front), (-((x - front + 70.0) / 120.0).powi(2)).exp() * breath)
                    }
                    // How far it is, is not known: a lamp that goes to and fro.
                    None => {
                        let at = W / 2.0 - 620.0 * (time * TAU / 9.0).cos();
                        ((-((x - at) / 210.0).powi(2)).exp(), 0.0)
                    }
                };
                let strong = 0.055 + 0.95 * lit + edge;
                [byte((strong / 1.7).sqrt()), byte(lit)]
            })
            .collect()
    }

    /// The picture for `part` of the way (`None`: not known) after `time`
    /// seconds, as rows of blue, green, red and an unused byte.
    pub(crate) fn paint(&self, part: Option<f32>, time: f32, out: &mut [u8]) {
        let width = self.fit.width;
        assert_eq!(out.len(), width * self.fit.height * 4);
        let lights = self.lights(part, time);
        for (y, out) in out.chunks_exact_mut(width * 4).enumerate() {
            let row = y * width..(y + 1) * width;
            let (metal, inside, near) = (&self.metal[row.clone()], &self.inside[row.clone()], &self.near[row]);
            let (lights, grain) = (&lights[y / 4..][..width], &self.grain[(y & 255) << 8..][..256]);
            for (x, out) in out.chunks_exact_mut(4).enumerate() {
                let [strong, lit] = lights[x];
                let color = match inside[x] {
                    255 => self.gold.at(metal[x], strong),
                    0 => self.ground.at(near[x], lit),
                    part => mix(self.ground.at(near[x], lit), self.gold.at(metal[x], strong), part),
                };
                put(out, color, grain[x & 255]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: (usize, usize) = (480, 270);

    /// How much gold there is to see, and where its middle is.
    fn gold_in(bar: &Bar, part: Option<f32>, time: f32) -> (f64, f64) {
        let mut out = vec![0; bar.fit.width * bar.fit.height * 4];
        bar.paint(part, time, &mut out);
        let (mut all, mut sum) = (0.0, 0.0);
        for (n, p) in out.chunks_exact(4).enumerate() {
            let gold = f64::from(p[2].saturating_sub(p[0]).saturating_sub(24));
            all += gold;
            sum += gold * (n % bar.fit.width) as f64;
        }
        (all, sum / all.max(1.0))
    }

    #[test]
    fn loading_bar_shows_how_far_it_is() {
        let bar = Bar::new(SIZE.0, SIZE.1);
        let mut before = 0.0;
        for step in 0..=10 {
            let (now, _) = gold_in(&bar, Some(step as f32 / 10.0), step as f32);
            // The light is a bit brighter at its front, which leaves at the end.
            assert!(step == 0 || now > before * if step == 10 { 0.99 } else { 1.02 }, "{step}: {now} after {before}");
            before = now;
        }
        let (start, _) = gold_in(&bar, Some(0.0), 0.0);
        assert!(before > 2_000_000.0 && start < before / 15.0, "{start} to {before}");
    }

    #[test]
    fn loading_bar_fits_any_window() {
        for (width, height) in [(1920, 1080), (1832, 1001), (640, 360), (1000, 1000), (1720, 720), (65, 64)] {
            let bar = Bar::new(width, height);
            let (all, middle) = gold_in(&bar, Some(1.0), 1.0);
            assert!(all > 0.0 && (middle / width as f64 - 0.5).abs() < 0.03, "{width}x{height}: {all} around {middle}");
            let line = bar.line();
            assert!(line.left >= 0.0 && line.right <= width as f32 && line.y < height as f32, "{line:?}");
        }
    }

    #[test]
    fn loading_lamp_goes_to_and_fro_when_nothing_is_known() {
        let bar = Bar::new(SIZE.0, SIZE.1);
        let [start, half, whole] = [0.0, 4.5, 9.0].map(|time| gold_in(&bar, None, time).1);
        assert!(half > start + 100.0, "{start} {half}");
        assert!((whole - start).abs() < 3.0, "{start} {whole}");
    }

    #[test]
    fn loading_letters_are_stamped_and_taken_out_again() {
        let mut bar = Bar::new(960, 540);
        let (line, room) = bar.corners();
        assert!(line.left + room < line.right - room, "room for the name between them");
        let block = || Letters { width: 20, height: 10, cover: vec![255; 200] };
        let at = |x: f32| (x as i32, line.y as i32 - 5, block());
        bar.stamp(&[at(line.left), at(line.right - 20.0)]);
        let changed = bar.plain.iter().zip(&bar.metal).filter(|(a, b)| a != b).count();
        assert!((400..=2 * 22 * 12).contains(&changed), "{changed}");
        // Over the window's edge nothing is written, and nothing fails.
        bar.stamp(&[(-15, -5, block()), (955, 535, block())]);
        bar.stamp(&[]);
        assert_eq!(bar.plain, bar.metal);
    }
}
