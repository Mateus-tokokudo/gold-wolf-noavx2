//! Ray tracing trees made by the CPU, in the form the title's programs walk
//! (BVH4 of version 6), in place of the card programs of its tree builder.
//!
//! [`open`] unpacks a tree that came packed from the files: which box holds
//! which is in there, the triangles are the title's own vertices. [`scene`]
//! puts a tree over the instances of a scene. Nothing here touches the title's
//! memory: bytes go in and bytes come out, every read is checked, and broken
//! input is an error.
//!
//! A tree is a head of 64 bytes, a table of parents, the elements (triangles of
//! 64 bytes or instances of 128) and the boxes. A pointer is the place in units
//! of 8 bytes with the kind in its low three bits: up to 3 a triangle, 4 a box
//! of halves, 5 one of floats, 6 an instance.

use std::arch::x86_64::*;

type Made<T> = Result<T, &'static str>;
type V3 = [f32; 3];
/// Low corner, high corner.
pub(super) type Box3 = [f32; 6];

const NONE: u32 = u32::MAX;
const HEAD: usize = 64;
/// Bottom level, packed, made offline, version 6. Opened it is no longer packed.
const PACKED: u32 = 0x8102_0006;
const OPEN: u32 = 0x8002_0006;
const TOP: u32 = 6;
const NOTHING: Box3 = [f32::MAX, f32::MAX, f32::MAX, -f32::MAX, -f32::MAX, -f32::MAX];
/// Deeper than this is a circle.
const DEEPEST: usize = 64;
const INSTANCE: usize = 128;
const WIDE: usize = 128;

fn part(bytes: &[u8], at: usize, n: usize) -> Made<&[u8]> {
    bytes.get(at..at.checked_add(n).ok_or("a place past everything")?).ok_or("cut short")
}

fn word(bytes: &[u8], at: usize) -> Made<u32> {
    Ok(u32::from_le_bytes(part(bytes, at, 4)?.try_into().map_err(|_| "four bytes")?))
}

fn float(bytes: &[u8], at: usize) -> Made<f32> {
    Ok(f32::from_bits(word(bytes, at)?))
}

fn put(bytes: &mut [u8], at: usize, x: u32) {
    bytes[at..at + 4].copy_from_slice(&x.to_le_bytes());
}

fn place(pointer: u32) -> usize {
    (pointer as usize >> 3) * 64
}

fn merge(a: Box3, b: Box3) -> Box3 {
    std::array::from_fn(|i| if i < 3 { least(a[i], b[i]) } else { most(a[i], b[i]) })
}

fn least(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

fn most(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// Which box holds what, as it is in a packed tree.
struct Plan<'a> {
    bytes: &'a [u8],
    elements: usize,
    boxes: usize,
    count: usize,
    root: u32,
    /// By 64 bytes from the first box on.
    children: Vec<[u32; 4]>,
    /// Which sides of a box are given, 6 bits a child, and where they lie.
    given: Vec<(u32, usize)>,
    /// Each box in front of those it holds.
    order: Vec<u32>,
}

impl<'a> Plan<'a> {
    fn of(bytes: &'a [u8]) -> Made<Self> {
        if word(bytes, 0)? != PACKED || word(bytes, 4)? as usize * 64 != bytes.len() {
            return Err("not a packed tree");
        }
        let (count, elements) = (word(bytes, 12)? as usize, word(bytes, 52)? as usize);
        let (boxes, root) = (word(bytes, 40)? as usize, word(bytes, 48)?);
        let leaves = count.checked_next_multiple_of(2).and_then(|n| n.checked_mul(64)).ok_or("too many triangles")?;
        if count == 0 || elements < HEAD || !elements.is_multiple_of(64) || elements.checked_add(leaves) != Some(boxes) || boxes > bytes.len() {
            return Err("a head that does not fit");
        }

        // One lot for each level and kind of box: a word a box with the number of
        // its children, the children, then the sides that are given.
        let mut lots = Vec::new();
        let (mut flat, mut sides) = (Vec::new(), Vec::new());
        let mut at = boxes;
        while at < bytes.len() {
            let start = at;
            while at < bytes.len() && matches!(word(bytes, at)? >> 24, 1..=4) {
                at += 4;
            }
            if at == start {
                if word(bytes, at)? != 0 {
                    return Err("no lot of boxes");
                }
                at += 64;
                continue;
            }
            let n = (at - start) / 4;
            lots.push((start, flat.len(), n));
            for j in 0..n {
                let mut four = [NONE; 4];
                for child in &mut four[..(word(bytes, start + 4 * j)? >> 24) as usize] {
                    *child = word(bytes, at)?;
                    at += 4;
                }
                flat.push(four);
            }
            for j in 0..n {
                let mask = word(bytes, start + 4 * j)? & 0xff_ffff;
                sides.push((mask, at));
                at += 4 * mask.count_ones() as usize;
                if at > bytes.len() {
                    return Err("sides cut short");
                }
            }
            at = (start + n * 64).max(at.next_multiple_of(64));
        }

        let units = (bytes.len() - boxes) / 64;
        let (mut children, mut given) = (vec![[NONE; 4]; units], vec![(0, 0); units]);
        let mut taken = vec![false; units];
        let mut order = Vec::with_capacity(flat.len());
        let mut todo = vec![(root, 0)];
        while let Some((pointer, depth)) = todo.pop() {
            if depth > DEEPEST {
                return Err("too deep");
            }
            let at = place(pointer);
            if pointer & 7 < 2 {
                if at < elements || at >= elements + 64 * count {
                    return Err("a triangle that is none");
                }
                continue;
            }
            let step = match pointer & 7 {
                4 => 64,
                5 => 128,
                _ => return Err("a kind of box that is none"),
            };
            if at < boxes || at >= bytes.len() {
                return Err("a box outside");
            }
            let lot = lots.partition_point(|lot: &(usize, usize, usize)| lot.0 <= at).checked_sub(1).ok_or("a box in no lot")?;
            let (start, first, n) = lots[lot];
            let index = (at - start) / step;
            if index >= n || !(at - start).is_multiple_of(step) {
                return Err("a box beside its lot");
            }
            let unit = (at - boxes) / 64;
            for unit in taken.get_mut(unit..unit + step / 64).ok_or("a box past the end")? {
                if std::mem::replace(unit, true) {
                    return Err("a box in two places");
                }
            }
            order.push(pointer);
            children[unit] = flat[first + index];
            given[unit] = sides[first + index];
            for &child in children[unit].iter().rev().filter(|&&child| child != NONE) {
                todo.push((child, depth + 1));
            }
        }
        if order.len() != flat.len() {
            return Err("boxes nobody holds");
        }
        Ok(Self { bytes, elements, boxes, count, root, children, given, order })
    }

    /// Geometry and flags, the first triangle, the second one (or 24 bits of
    /// ones) with how the corners are turned. In columns of up to 2,048.
    fn leaf(&self, i: usize) -> Made<[u32; 3]> {
        let block = i & !2047;
        let (n, i) = ((self.count - block).min(2048), i - block);
        let columns = part(self.bytes, self.elements + 64 * block, 11 * n)?;
        let three = |at: usize| u32::from(columns[at]) | u32::from(columns[at + 1]) << 8 | u32::from(columns[at + 2]) << 16;
        Ok([
            three(3 * i) << 8 | u32::from(columns[3 * n + i]),
            three(4 * n + 3 * i),
            three(7 * n + 3 * i) | u32::from(columns[10 * n + i]) << 24,
        ])
    }

    fn unit(&self, pointer: u32) -> usize {
        (place(pointer) - self.boxes) / 64
    }
}

/// How the vertices of a geometry are written.
pub(super) enum Corners<'a> {
    /// Three floats every so many bytes.
    Floats { bytes: &'a [u8], stride: usize },
    /// The title's own eight bytes, and the 32 bytes in front of them: offset,
    /// which axis has 16 bits, scale.
    Packed { bytes: &'a [u8], place: &'a [u8] },
}

pub(super) struct Geometry<'a> {
    pub(super) corners: Corners<'a>,
    /// 16-bit indices, three for a triangle.
    pub(super) indices: Vec<u16>,
    /// Three rows of four floats, or nothing.
    pub(super) transform: &'a [u8],
}

impl Geometry<'_> {
    fn corner(&self, i: usize) -> Made<V3> {
        match self.corners {
            Corners::Floats { bytes, stride } => {
                let at = i.checked_mul(stride).ok_or("a corner past everything")?;
                Ok([float(bytes, at)?, float(bytes, at + 4)?, float(bytes, at + 8)?])
            }
            Corners::Packed { bytes, place } => {
                let q = u64::from_le_bytes(part(bytes, i * 8, 8)?.try_into().map_err(|_| "eight bytes")?);
                let whole = [(q >> 8 & 0xff_ffff) as u32, ((q >> 32 & 0xffff) << 8 | q & 0xff) as u32, (q >> 48) as u32];
                let mut p = [0.0; 3];
                for (axis, p) in p.iter_mut().enumerate() {
                    *p = float(place, 4 * axis)? + float(place, 16 + 4 * axis)? * whole[axis] as f32;
                }
                match word(place, 12)? {
                    0 => Ok([p[2], p[1], p[0]]),
                    1 => Ok([p[1], p[2], p[0]]),
                    2 => Ok(p),
                    _ => Err("no such axis"),
                }
            }
        }
    }

    fn triangle(&self, i: u32) -> Made<[usize; 3]> {
        let at = (i as usize).checked_mul(3).ok_or("a triangle past everything")?;
        let three = self.indices.get(at..at + 3).ok_or("a triangle past the last")?;
        Ok([three[0] as usize, three[1] as usize, three[2] as usize])
    }
}

/// The title's list of 16-bit indices: a head of three words (top bit, number of
/// clusters; triangles; vertices), 16 bytes for each cluster, a word for each
/// triangle with three corners of 7 bits, then the vertices of the clusters.
pub(super) fn indices(bytes: &[u8]) -> Made<Vec<u16>> {
    let (tag, triangles, vertices) = (word(bytes, 0)?, word(bytes, 4)? as usize, word(bytes, 8)? as usize);
    // The next bit down says that there is a table of colours as well.
    let clusters = (tag & if tag >> 30 & 1 != 0 { 0xffff } else { 0x3fff_ffff }) as usize;
    if tag >> 31 == 0 || clusters == 0 || clusters > triangles || vertices > clusters * 128 {
        return Err("not a list of clusters");
    }
    let first = 12 + 16 * clusters;
    let list = part(bytes, first, 4 * triangles)?;
    let map = part(bytes, first + 4 * triangles, 2 * vertices)?;
    let mut out = Vec::with_capacity(3 * triangles);
    let (mut vertex, mut triangle) = (0, 0);
    for cluster in part(bytes, 12, 16 * clusters)?.chunks_exact(16) {
        let (sizes, starts) = (word(cluster, 0)?, word(cluster, 4)?);
        let (corners, n) = ((sizes & 127) as usize + 1, (sizes >> 7 & 255) as usize + 1);
        // 16 bits each: they start over in a large one.
        if starts & 0xffff != vertex as u32 & 0xffff || starts >> 16 != triangle as u32 & 0xffff || vertex + corners > vertices || triangle + n > triangles {
            return Err("clusters that do not follow each other");
        }
        for t in triangle..triangle + n {
            let bits = word(list, 4 * t)?;
            for shift in [0, 7, 14] {
                let corner = (bits >> shift & 127) as usize;
                if corner >= corners {
                    return Err("a corner past its cluster");
                }
                let at = 2 * (vertex + corner);
                out.push(u16::from_le_bytes([map[at], map[at + 1]]));
            }
        }
        (vertex, triangle) = (vertex + corners, triangle + n);
    }
    if (vertex, triangle) != (vertices, triangles) {
        return Err("a list longer than its clusters");
    }
    Ok(out)
}

/// The scale and offset a tree's triangles are kept in, from the last word of
/// its head and its bounds: `(p - offset) * scale`.
fn frame(params: u32, bounds: Box3) -> Made<(V3, V3)> {
    if params & 0x3f00_0000 != 0 {
        return Err("a turned tree");
    }
    let scale = if params >> 31 == 0 { [1.0; 3] } else { std::array::from_fn(|i| f32::from_bits((params >> (8 * i) & 255) << 23)) };
    let offset = std::array::from_fn(|i| {
        let (lo, hi) = (bounds[i], bounds[i + 3]);
        if params >> 30 & 1 != 0 && (lo > 0.0 || hi < 0.0) { (lo + hi) * 0.5 } else { 0.0 }
    });
    Ok((scale, offset))
}

fn bounds_of(head: &[u8]) -> Made<Box3> {
    let mut bounds = [0.0; 6];
    for (i, side) in bounds.iter_mut().enumerate() {
        *side = float(head, 16 + 4 * i)?;
    }
    Ok(bounds)
}

/// One geometry's way into the tree: its own transform, then the tree's frame.
struct Into3<'a> {
    of: &'a Geometry<'a>,
    rows: [[f32; 4]; 3],
}

impl<'a> Into3<'a> {
    fn new(of: &'a Geometry<'a>, (scale, offset): (V3, V3)) -> Made<Self> {
        if !matches!(of.transform.len(), 0 | 48) {
            return Err("a transform that is none");
        }
        let mut rows = [[0.0; 4]; 3];
        for (j, row) in rows.iter_mut().enumerate() {
            for (k, x) in row.iter_mut().enumerate() {
                let own = if of.transform.is_empty() { f32::from(u8::from(j == k)) } else { float(of.transform, (4 * j + k) * 4)? };
                *x = if k == 3 { own - offset[j] } else { own } * scale[j];
            }
        }
        Ok(Self { of, rows })
    }

    fn corner(&self, i: usize) -> Made<V3> {
        let [x, y, z] = self.of.corner(i)?;
        // The order in which the builder adds.
        Ok(self.rows.map(|row| (x * row[0] + y * row[1]) + (z * row[2] + row[3])))
    }
}

fn halves(a: Box3) -> [u16; 6] {
    // SAFETY: asked for in `open`.
    unsafe {
        let lo = _mm_cvtps_ph::<1>(_mm_set_ps(0.0, a[2], a[1], a[0]));
        let hi = _mm_cvtps_ph::<2>(_mm_set_ps(0.0, a[5], a[4], a[3]));
        let (lo, hi) = (std::mem::transmute::<__m128i, [u16; 8]>(lo), std::mem::transmute::<__m128i, [u16; 8]>(hi));
        [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]
    }
}

fn whole(h: [u16; 6]) -> Box3 {
    let mut out = [0.0; 6];
    // SAFETY: asked for in `open`.
    unsafe {
        let all = _mm256_cvtph_ps(_mm_set_epi16(0, 0, h[5] as i16, h[4] as i16, h[3] as i16, h[2] as i16, h[1] as i16, h[0] as i16));
        let all = std::mem::transmute::<__m256, [f32; 8]>(all);
        out.copy_from_slice(&all[..6]);
    }
    out
}

/// What [`open`] found on its way, for the tests: how far the sides that were
/// given lie from those of the triangles, at most, in parts of the box.
#[derive(Default, Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct Told {
    pub(super) given: usize,
    pub(super) outside: usize,
}

/// The open form of `packed`, as long as it is. It takes its place in memory.
pub(super) fn open(packed: &[u8], geometries: &[Geometry<'_>], told: &mut Told) -> Made<Vec<u8>> {
    if !is_x86_feature_detected!("f16c") || !is_x86_feature_detected!("avx") {
        return Err("this CPU cannot make halves");
    }
    let plan = Plan::of(packed)?;
    let bounds = bounds_of(packed)?;
    let frame = frame(word(packed, 60)?, bounds)?;
    let ways = geometries.iter().map(|of| Into3::new(of, frame)).collect::<Made<Vec<_>>>()?;
    let mut out = vec![0; packed.len()];
    out[..HEAD].copy_from_slice(&packed[..HEAD]);
    put(&mut out, 0, OPEN);
    put(&mut out, 8, 0);

    let mut around = vec![NOTHING; plan.count];
    for (i, around) in around.iter_mut().enumerate() {
        let [flags, first, second] = plan.leaf(i)?;
        let way = ways.get((flags >> 8) as usize).ok_or("no such geometry")?;
        let mut three = way.of.triangle(first)?;
        let (second, turned) = (second & 0xff_ffff, second >> 24);
        let at = plan.elements + 64 * i;
        let mut fourth = [f32::NAN; 3];
        if second != 0xff_ffff {
            let other = way.of.triangle(second)?;
            // The corner the two do not share.
            fourth = way.corner(other[if turned & 0x30 == 0x20 { 0 } else if turned & 0xc0 == 0x80 { 1 } else { 2 }])?;
            let (x, y) = ((turned & 3) as usize, (turned >> 2 & 3) as usize);
            if x == 3 || y == 3 || x == y {
                return Err("corners turned to nothing");
            }
            let was = three;
            for (i, to) in [x, y, 3 - x - y].into_iter().enumerate() {
                three[[2, 0, 1][to]] = was[i];
            }
        }
        for (n, corner) in three.into_iter().enumerate() {
            let p = way.corner(corner)?;
            for (axis, x) in p.into_iter().enumerate() {
                put(&mut out, at + 12 * n + 4 * axis, x.to_bits());
            }
            *around = merge(*around, [p[0], p[1], p[2], p[0], p[1], p[2]]);
        }
        for (axis, x) in fourth.into_iter().enumerate() {
            put(&mut out, at + 36 + 4 * axis, x.to_bits());
        }
        if second != 0xff_ffff {
            *around = merge(*around, [fourth[0], fourth[1], fourth[2], fourth[0], fourth[1], fourth[2]]);
        }
        if !around.iter().all(|x| x.is_finite()) {
            return Err("a corner that is no number");
        }
        put(&mut out, at + 48, flags);
        put(&mut out, at + 52, first);
        put(&mut out, at + 56, if second == 0xff_ffff { NONE } else { second });
        put(&mut out, at + 60, turned & 15 | (turned & 240) << 4);
    }

    // The table starts where the word of the first element would be.
    let table = i64::from(word(packed, 56)? as i32);
    let parent = |out: &mut [u8], of: u32, is: u32| -> Made<()> {
        let at = table + ((place(of) - plan.elements) / 64 * 4) as i64;
        if at < HEAD as i64 || at + 4 > plan.elements as i64 {
            return Err("a parent outside the table");
        }
        put(out, at as usize, is);
        Ok(())
    };
    let mut boxes = vec![NOTHING; plan.children.len()];
    // Those inside first.
    for &pointer in plan.order.iter().rev() {
        let (at, unit) = (place(pointer), plan.unit(pointer));
        let (mut mask, mut side) = plan.given[unit];
        let mut all = NOTHING;
        for (j, child) in plan.children[unit].into_iter().enumerate() {
            put(&mut out, at + 4 * j, child);
            let mut a = match child {
                NONE => NOTHING,
                child if child & 7 < 2 => around[(place(child) - plan.elements) / 64],
                child => {
                    parent(&mut out, child, pointer)?;
                    boxes[plan.unit(child)]
                }
            };
            let bits = mask & 63;
            mask >>= 6;
            let was = a;
            if pointer & 7 == 4 {
                // Halves are given in pairs.
                let mut h = if child == NONE { [0x7c00, 0x7c00, 0x7c00, 0xfc00, 0xfc00, 0xfc00] } else { halves(a) };
                if bits > 7 {
                    return Err("sides of halves that are none");
                }
                for k in (0..3).filter(|k| bits >> k & 1 != 0) {
                    let pair = word(packed, side)?;
                    side += 4;
                    (h[2 * k], h[2 * k + 1]) = (pair as u16, (pair >> 16) as u16);
                }
                for (k, h) in h.into_iter().enumerate() {
                    out[at + 16 + 12 * j + 2 * k..][..2].copy_from_slice(&h.to_le_bytes());
                }
                if child != NONE {
                    a = whole(h);
                }
            } else {
                for k in (0..6).filter(|k| bits >> k & 1 != 0) {
                    a[k] = float(packed, side)?;
                    side += 4;
                }
                for (k, x) in a.into_iter().enumerate() {
                    put(&mut out, at + 16 + 24 * j + 4 * k, x.to_bits());
                }
            }
            if child != NONE {
                if bits != 0 {
                    told.given += 1;
                    told.outside += usize::from((0..6).any(|k| {
                        let room = (was[3 + k % 3] - was[k % 3]).abs() * 0.002 + 1.0e-3 * was[k].abs();
                        if k < 3 { a[k] < was[k] - room } else { a[k] > was[k] + room }
                    }));
                }
                all = merge(all, a);
            }
        }
        boxes[unit] = all;
    }
    if plan.root & 7 >= 4 {
        parent(&mut out, plan.root, NONE)?;
    }
    Ok(out)
}

/// An open tree, as a scene needs to know it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Known {
    root: u32,
    params: u32,
    bounds: Box3,
    /// Where the tree is, or 0: where the instance says.
    pub(super) at: u64,
}

impl Known {
    /// From the head of a tree, packed or open.
    pub(super) fn of(head: &[u8]) -> Made<Self> {
        let flags = word(head, 0)?;
        if flags >> 31 == 0 || flags & 0xffff != TOP {
            return Err("not the tree of a model");
        }
        let known = Self { root: word(head, 48)?, params: word(head, 60)?, bounds: bounds_of(head)?, at: 0 };
        frame(known.params, known.bounds)?;
        if known.root >> 30 != 0 || !known.bounds.iter().all(|x| x.is_finite()) {
            return Err("a head that is none");
        }
        Ok(known)
    }
}

/// An instance the way the walk reads it, and the box around it in the world.
fn instance(desc: &[u8; 64], index: u32, tree: Known, wide_bounds: bool) -> Option<([u8; INSTANCE], Box3)> {
    let row = |i: usize| -> [f32; 4] { std::array::from_fn(|k| float(desc, 16 * i + 4 * k).unwrap_or(f32::NAN)) };
    let m = [row(0), row(1), row(2)];
    let cross = |a: [f32; 4], b: [f32; 4]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    // The columns of the inverse, times the determinant.
    let columns = [cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])];
    let all = m[0][0] * columns[0][0] + m[0][1] * columns[0][1] + m[0][2] * columns[0][2];
    if !all.is_finite() || all == 0.0 {
        return None;
    }
    let (scale, offset) = frame(tree.params, tree.bounds).ok()?;
    let mut out = [0; INSTANCE];
    out[..64].copy_from_slice(desc);
    let mut back = [[0.0f32; 4]; 3];
    for (i, back) in back.iter_mut().enumerate() {
        for k in 0..3 {
            back[k] = columns[k][i] / all;
        }
        back[3] = -(back[0] * m[0][3] + back[1] * m[1][3] + back[2] * m[2][3]);
        // Into the frame the triangles are kept in.
        for k in 0..3 {
            back[k] *= scale[i];
        }
        back[3] = (back[3] - offset[i]) * scale[i];
        if !back.iter().all(|x| x.is_finite()) {
            return None;
        }
    }
    let plain = (0..3).all(|i| (0..3).all(|k| back[i][k] == f32::from(u8::from(i == k))));
    let scaled = tree.params >> 31 != 0;
    put(&mut out, 56, tree.root & 0x1fff_ffff | u32::from(plain) << 31 | u32::from(scaled) << 30);
    let address = if tree.at != 0 { tree.at } else { u64::from_le_bytes(desc[56..64].try_into().ok()?) };
    if !address.is_multiple_of(256) || address >> 40 != 0 {
        return None;
    }
    put(&mut out, 60, (address >> 8) as u32);
    for (i, back) in back.iter().enumerate() {
        put(&mut out, 64 + 4 * i, back[3].to_bits());
        for k in 0..3 {
            put(&mut out, 76 + 12 * i + 4 * k, back[k].to_bits());
        }
    }
    put(&mut out, 112, index);
    put(&mut out, 116, NONE);
    put(&mut out, 120, tree.params);

    let mut world = [0.0; 6];
    for i in 0..3 {
        if wide_bounds {
            // A small final coordinate can be the difference of large terms.
            // Accumulate the products in f64 before applying the same padding.
            let mut lo = f64::from(m[i][3]);
            let mut hi = lo;
            for k in 0..3 {
                let c = f64::from(m[i][k]);
                let (a, b) = (c * f64::from(tree.bounds[k]), c * f64::from(tree.bounds[k + 3]));
                lo += a.min(b);
                hi += a.max(b);
            }
            let room = lo.abs().max(hi.abs()) * 1.0e-6 + 1.0e-6;
            (world[i], world[i + 3]) = ((lo - room) as f32, (hi + room) as f32);
            continue;
        }
        let (mut lo, mut hi) = (m[i][3], m[i][3]);
        for k in 0..3 {
            let (a, b) = (m[i][k] * tree.bounds[k], m[i][k] * tree.bounds[k + 3]);
            lo += a.min(b);
            hi += a.max(b);
        }
        // What the rounding of all this may have taken away.
        let room = (lo.abs().max(hi.abs())) * 1.0e-6 + 1.0e-6;
        (world[i], world[i + 3]) = (lo - room, hi + room);
    }
    world.iter().all(|x| x.is_finite()).then_some((out, world))
}

fn half_area(a: Box3) -> f32 {
    let [x, y, z] = [a[3] - a[0], a[4] - a[1], a[5] - a[2]];
    x * y + y * z + z * x
}

const BINS: usize = 16;
/// Below this depth halves are taken by count, so that no scene makes a list.
const BY_COUNT: usize = 20;

/// Splits `list` in two so that the boxes around the halves are small.
fn split(list: &mut [u32], boxes: &[Box3], depth: usize) -> usize {
    let middle = |i: u32, axis: usize| boxes[i as usize][axis] + boxes[i as usize][axis + 3];
    let mut around = NOTHING;
    for &i in &*list {
        for axis in 0..3 {
            let x = middle(i, axis);
            around[axis] = least(around[axis], x);
            around[axis + 3] = most(around[axis + 3], x);
        }
    }
    let mut best = (f32::INFINITY, 0, 0);
    if depth < BY_COUNT {
        for axis in 0..3 {
            let wide = around[axis + 3] - around[axis];
            if !(wide > 0.0) {
                continue;
            }
            let mut bins = [(NOTHING, 0u32); BINS];
            for &i in &*list {
                let bin = &mut bins[bin(middle(i, axis), around[axis], wide)];
                *bin = (merge(bin.0, boxes[i as usize]), bin.1 + 1);
            }
            let mut behind = [0.0; BINS];
            let (mut a, mut n) = (NOTHING, 0);
            for k in (1..BINS).rev() {
                (a, n) = (merge(a, bins[k].0), n + bins[k].1);
                behind[k] = if n == 0 { f32::INFINITY } else { half_area(a) * n as f32 };
            }
            let (mut a, mut n) = (NOTHING, 0);
            for k in 1..BINS {
                (a, n) = (merge(a, bins[k - 1].0), n + bins[k - 1].1);
                let cost = if n == 0 { f32::INFINITY } else { half_area(a) * n as f32 + behind[k] };
                if cost < best.0 {
                    best = (cost, axis, k);
                }
            }
        }
    }
    if best.0.is_finite() {
        let (_, axis, k) = best;
        let wide = around[axis + 3] - around[axis];
        let mut at = 0;
        for i in 0..list.len() {
            if bin(middle(list[i], axis), around[axis], wide) < k {
                list.swap(i, at);
                at += 1;
            }
        }
        if at != 0 && at != list.len() {
            return at;
        }
    }
    let axis = (0..3).max_by(|&a, &b| (around[a + 3] - around[a]).total_cmp(&(around[b + 3] - around[b]))).unwrap_or(0);
    let half = list.len() / 2;
    list.select_nth_unstable_by(half, |&a, &b| middle(a, axis).total_cmp(&middle(b, axis)));
    half
}

fn bin(x: f32, from: f32, wide: f32) -> usize {
    (((x - from) / wide * BINS as f32) as usize).min(BINS - 1)
}

struct Node {
    /// A node, or an instance with the top bit.
    children: [u32; 4],
    boxes: [Box3; 4],
}

const LEAF: u32 = 1 << 31;

/// Four parts at a time, the most costly one split first.
fn grow(nodes: &mut Vec<Node>, list: &mut [u32], boxes: &[Box3], depth: usize) -> (u32, Box3) {
    let around = |list: &[u32]| list.iter().fold(NOTHING, |a, &i| merge(a, boxes[i as usize]));
    if let [one] = *list {
        return (one | LEAF, boxes[one as usize]);
    }
    let me = nodes.len();
    nodes.push(Node { children: [NONE; 4], boxes: [NOTHING; 4] });
    let mut parts: Vec<(usize, usize, f32)> = vec![(0, list.len(), 0.0)];
    while parts.len() < 4 {
        let Some(at) = (0..parts.len()).filter(|&i| parts[i].1 - parts[i].0 > 1).max_by(|&a, &b| parts[a].2.total_cmp(&parts[b].2)) else {
            break;
        };
        let (from, to, _) = parts[at];
        let half = from + split(&mut list[from..to], boxes, depth);
        let cost = |list: &[u32]| half_area(around(list)) * list.len() as f32;
        parts[at] = (from, half, cost(&list[from..half]));
        parts.push((half, to, cost(&list[half..to])));
    }
    let mut all = NOTHING;
    for (i, (from, to, _)) in parts.into_iter().enumerate() {
        let (child, a) = grow(nodes, &mut list[from..to], boxes, depth + 1);
        nodes[me].children[i] = child;
        nodes[me].boxes[i] = a;
        all = merge(all, a);
    }
    (me as u32, all)
}

/// What a scene came to.
pub(super) struct Scene {
    pub(super) bytes: Vec<u8>,
    pub(super) used: usize,
}

/// The most bytes [`scene`] makes for so many instances. A box holds fewer than
/// four only when all it holds are instances, so there are at most
/// `(3n - 2) / 4`.
pub(super) fn scene_size(instances: usize) -> usize {
    let nodes = if instances < 2 { 1 } else { (3 * instances - 2) / 4 };
    let units = 2 * instances + 2 * nodes;
    HEAD + (4 * units).next_multiple_of(64) + 64 * units
}

/// A tree over `list`, 64 bytes an instance, of the trees `known` has. The
/// others are left out: no ray can come to what was never made.
pub(super) fn scene(list: &[u8], known: impl Fn(u64) -> Option<Known>) -> Scene {
    static WIDE_BOUNDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let wide = *WIDE_BOUNDS.get_or_init(|| crate::ray_light::wanted() || std::env::var_os("OLDWOLF_RAY_BOUNDS").is_some_and(|v| v == "1"));
    build_scene(list, known, wide)
}

fn build_scene(list: &[u8], known: impl Fn(u64) -> Option<Known>, wide_bounds: bool) -> Scene {
    let (mut made, mut boxes) = (Vec::new(), Vec::new());
    for (index, desc) in list.as_chunks::<64>().0.iter().enumerate() {
        let address = u64::from_le_bytes(desc[56..].try_into().unwrap_or_default());
        // Nothing can ask for one without a mask.
        if address != 0
            && desc[51] != 0
            && let Some(tree) = known(address)
            && let Some((bytes, world)) = instance(desc, index as u32, tree, wide_bounds)
        {
            made.push(bytes);
            boxes.push(world);
        }
    }
    let mut nodes = Vec::with_capacity(made.len() / 2 + 1);
    let mut order: Vec<u32> = (0..made.len() as u32).collect();
    let all = match order.len() {
        0 => {
            nodes.push(Node { children: [NONE; 4], boxes: [NOTHING; 4] });
            NOTHING
        }
        1 => {
            nodes.push(Node { children: [LEAF, NONE, NONE, NONE], boxes: [boxes[0], NOTHING, NOTHING, NOTHING] });
            boxes[0]
        }
        _ => grow(&mut nodes, &mut order, &boxes, 0).1,
    };

    let units = 2 * made.len() + 2 * nodes.len();
    let elements = HEAD + (4 * units).next_multiple_of(64);
    let first = elements + INSTANCE * made.len();
    let mut bytes = vec![0; first + WIDE * nodes.len()];
    let pointer = |child: u32| match child {
        NONE => NONE,
        leaf if leaf & LEAF != 0 => ((elements + INSTANCE * (leaf & !LEAF) as usize) / 8) as u32 | 6,
        node => ((first + WIDE * node as usize) / 8) as u32 | 5,
    };
    for (i, one) in made.iter().enumerate() {
        bytes[elements + INSTANCE * i..][..INSTANCE].copy_from_slice(one);
    }
    let parent = |bytes: &mut [u8], of: u32, is: u32| put(bytes, HEAD + (place(of) - elements) / 64 * 4, is);
    for (i, node) in nodes.iter().enumerate() {
        let (at, me) = (first + WIDE * i, pointer(i as u32));
        for (j, (&child, a)) in node.children.iter().zip(&node.boxes).enumerate() {
            let child = pointer(child);
            put(&mut bytes, at + 4 * j, child);
            for (k, x) in a.iter().enumerate() {
                put(&mut bytes, at + 16 + 24 * j + 4 * k, x.to_bits());
            }
            if child != NONE {
                parent(&mut bytes, child, me);
                if child & 7 == 6 {
                    put(&mut bytes, place(child) + 116, me);
                }
            }
        }
    }
    parent(&mut bytes, pointer(0), NONE);
    let len = bytes.len();
    let all = if made.is_empty() { [0.0; 6] } else { all };
    for (at, x) in [(0, TOP), (4, (len / 64) as u32), (12, made.len() as u32), (40, first as u32), (48, pointer(0)), (52, elements as u32), (56, HEAD as u32)] {
        put(&mut bytes, at, x);
    }
    for (i, x) in all.iter().enumerate() {
        put(&mut bytes, 16 + 4 * i, x.to_bits());
    }
    Scene { bytes, used: made.len() }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 40) as f32 / 16_777_216.0
        }

        fn to(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.next()
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Hit {
        t: f32,
        instance: u32,
        geometry: u32,
        triangle: u32,
    }

    #[derive(Clone, Copy)]
    struct Ray {
        from: V3,
        to: V3,
    }

    const FAR: Hit = Hit { t: f32::INFINITY, instance: NONE, geometry: 0, triangle: 0 };

    fn w(b: &[u8], at: usize) -> u32 {
        word(b, at).unwrap()
    }

    fn f(b: &[u8], at: usize) -> f32 {
        float(b, at).unwrap()
    }

    /// Whether the ray may meet child `j` of the box at `at` before `far`.
    fn enters(b: &[u8], at: usize, small: bool, j: usize, ray: Ray, far: f32) -> bool {
        let a: Box3 = if small {
            whole(std::array::from_fn(|k| u16::from_le_bytes(b[at + 16 + 12 * j + 2 * k..][..2].try_into().unwrap())))
        } else {
            std::array::from_fn(|k| f(b, at + 16 + 24 * j + 4 * k))
        };
        let (mut near, mut far) = (0.0f32, far);
        for i in 0..3 {
            if !(a[i] <= a[i + 3]) {
                return false;
            }
            let (x, y) = ((a[i] - ray.from[i]) / ray.to[i], (a[i + 3] - ray.from[i]) / ray.to[i]);
            (near, far) = (near.max(x.min(y)), far.min(x.max(y)));
        }
        near <= far
    }

    /// The triangle, or the two, of a leaf.
    fn leaf(b: &[u8], at: usize, ray: Ray, instance: u32, hit: &mut Hit) {
        let second = w(b, at + 56) != NONE;
        for (n, corners) in [[0, 1, 2], [1, 3, 2]].into_iter().enumerate().take(1 + usize::from(second)) {
            let p = corners.map(|c| -> V3 { std::array::from_fn(|k| f(b, at + 12 * c + 4 * k) - ray.from[k]) });
            let sub = |a: V3, b: V3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
            let cross = |a: V3, b: V3| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
            let dot = |a: V3, b: V3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let (e, g) = (sub(p[1], p[0]), sub(p[2], p[0]));
            let normal = cross(e, g);
            let den = dot(normal, ray.to);
            if den == 0.0 {
                continue;
            }
            let t = dot(normal, p[0]) / den;
            let q = sub([ray.to[0] * t, ray.to[1] * t, ray.to[2] * t], p[0]);
            let (u, v) = (dot(cross(q, g), normal) / dot(normal, normal), dot(cross(e, q), normal) / dot(normal, normal));
            if t > 0.0 && t < hit.t && u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
                *hit = Hit { t, instance, geometry: w(b, at + 48) >> 8, triangle: w(b, at + 52 + 4 * n) };
            }
        }
    }

    /// The ray as an instance's tree sees it.
    fn inside(scene: &[u8], at: usize, ray: Ray) -> Ray {
        let row = |i: usize, p: V3| (0..3).map(|k| f(scene, at + 76 + 12 * i + 4 * k) * p[k]).sum::<f32>();
        Ray {
            from: std::array::from_fn(|i| row(i, ray.from) + f(scene, at + 64 + 4 * i)),
            to: std::array::from_fn(|i| row(i, ray.to)),
        }
    }

    fn walk(scene: &[u8], trees: &HashMap<u32, Vec<u8>>, ray: Ray) -> (Hit, usize) {
        let (mut hit, mut steps) = (FAR, 0);
        let mut todo = vec![(None, w(scene, 48))];
        while let Some((of, pointer)) = todo.pop() {
            steps += 1;
            let (b, ray, number) = match of {
                None => (scene, ray, NONE),
                Some(at) => (&trees[&w(scene, at + 60)][..], inside(scene, at, ray), w(scene, at + 112)),
            };
            let at = place(pointer);
            match pointer & 7 {
                4 | 5 => todo.extend((0..4).filter_map(|j| {
                    let child = w(b, at + 4 * j);
                    (child != NONE && enters(b, at, pointer & 7 == 4, j, ray, hit.t)).then_some((of, child))
                })),
                6 => todo.push((Some(at), w(b, at + 56) & 0x1fff_ffff)),
                _ => leaf(b, at, ray, number, &mut hit),
            }
        }
        (hit, steps)
    }

    /// Every triangle of every instance.
    fn all(scene: &[u8], trees: &HashMap<u32, Vec<u8>>, ray: Ray) -> Hit {
        let mut hit = FAR;
        for i in 0..w(scene, 12) as usize {
            let at = w(scene, 52) as usize + INSTANCE * i;
            let tree = &trees[&w(scene, at + 60)];
            let ray = inside(scene, at, ray);
            for k in 0..w(tree, 12) as usize {
                leaf(tree, w(tree, 52) as usize + 64 * k, ray, w(scene, at + 112), &mut hit);
            }
        }
        hit
    }

    /// Everything is held once, by who its parent says, inside the box around it.
    fn sound(b: &[u8], top: bool) -> usize {
        let (count, elements, first) = (w(b, 12) as usize, w(b, 52) as usize, w(b, 40) as usize);
        assert_eq!(w(b, 4) as usize * 64, b.len());
        let mut held = vec![false; count];
        let mut deepest = 0;
        let mut todo = vec![(w(b, 48), NONE, 0)];
        while let Some((pointer, parent, depth)) = todo.pop() {
            let at = place(pointer);
            deepest = deepest.max(depth);
            if pointer & 7 >= 4 {
                // It has places for boxes alone, and starts so far in front.
                let table = w(b, 56) as i32 as isize;
                assert_eq!(w(b, (table + ((at - elements) / 64 * 4) as isize) as usize), parent);
            }
            match pointer & 7 {
                4 | 5 => {
                    assert!(at >= first && at + if pointer & 7 == 4 { 64 } else { 128 } <= b.len());
                    todo.extend((0..4).map(|j| (w(b, at + 4 * j), pointer, depth + 1)).filter(|one| one.0 != NONE));
                }
                kind => {
                    assert_eq!(kind == 6, top);
                    let step = if top { INSTANCE } else { 64 };
                    assert!(at >= elements && (at - elements).is_multiple_of(step) && at < first);
                    assert!(!std::mem::replace(&mut held[(at - elements) / step], true));
                    if top {
                        assert_eq!(w(b, at + 116), parent);
                    }
                }
            }
        }
        assert!(held.iter().all(|&held| held));
        deepest
    }

    /// A tree with up to four triangles around the origin, kept in a frame.
    fn model(rng: &mut Rng, n: usize) -> Vec<u8> {
        let mut b = vec![0; 64 + 64 + 64 * 4 + 128];
        let away = rng.to(-3.0, 3.0);
        let corners: Vec<[V3; 3]> = (0..n).map(|_| std::array::from_fn(|_| [rng.to(-1.0, 1.0) + away, rng.to(-2.0, 2.0), rng.to(-0.5, 0.5)])).collect();
        let around = |three: &[V3; 3]| three.iter().fold(NOTHING, |a, p| merge(a, [p[0], p[1], p[2], p[0], p[1], p[2]]));
        let bounds = corners.iter().fold(NOTHING, |a, three| merge(a, around(three)));
        let params = 0xc000_0000 | 128 | 127 << 8 | 130 << 16;
        let (scale, offset) = frame(params, bounds).unwrap();
        for (at, x) in [(0, OPEN), (4, b.len() as u32 / 64), (12, n as u32), (40, 384), (48, 384 / 8 | 5), (52, 128), (56, 64), (60, params)] {
            put(&mut b, at, x);
        }
        for (i, x) in bounds.into_iter().enumerate() {
            put(&mut b, 16 + 4 * i, x.to_bits());
        }
        put(&mut b, 64 + (384 - 128) / 64 * 4, NONE);
        for j in 0..4 {
            put(&mut b, 384 + 4 * j, if j < n { (128 + 64 * j as u32) / 8 } else { NONE });
        }
        for (j, three) in corners.iter().enumerate() {
            let kept = three.map(|p| -> V3 { std::array::from_fn(|i| (p[i] - offset[i]) * scale[i]) });
            for (k, x) in kept.iter().flatten().enumerate() {
                put(&mut b, 128 + 64 * j + 4 * k, x.to_bits());
            }
            for (at, x) in [(48, 5 << 8 | 1), (52, 70 + j as u32), (56, NONE)] {
                put(&mut b, 128 + 64 * j + at, x);
            }
            for (k, x) in around(&kept).into_iter().enumerate() {
                put(&mut b, 384 + 16 + 24 * j + 4 * k, (x + if k < 3 { -1.0e-4 } else { 1.0e-4 }).to_bits());
            }
        }
        b
    }

    fn desc(rng: &mut Rng, tree: u32, wide: f32) -> [u8; 64] {
        let mut out = [0; 64];
        let (a, b) = (rng.to(0.0, 6.28), rng.to(-1.0, 1.0));
        let size = rng.to(0.3, 2.5);
        let rows = [
            [a.cos() * size, -a.sin() * size, b * 0.3, rng.to(-wide, wide)],
            [a.sin() * size, a.cos() * size, 0.0, rng.to(-wide, wide)],
            [0.0, b * 0.2, size * 1.5, rng.to(-wide * 0.1, wide * 0.1)],
        ];
        for (i, x) in rows.iter().flatten().enumerate() {
            put(&mut out, 4 * i, x.to_bits());
        }
        put(&mut out, 48, 0xff00_0000 | 9);
        put(&mut out, 52, 0x0100_0007);
        out[56..].copy_from_slice(&(u64::from(tree) << 8).to_le_bytes());
        out
    }

    #[test]
    fn ray_box_keeps_small_coordinates_after_cancellation() {
        // At x=128, adding 7e-6 in f32 is lost. The following subtraction
        // of 128 leaves zero. Padding based on the final [-2,0] is just 3e-6.
        let mut desc = [0; 64];
        for (at, value) in [(0, 1.0f32), (4, 1.), (8, -1.), (20, 1.), (40, 1.)] {
            put(&mut desc, at, value.to_bits());
        }
        put(&mut desc, 48, 0x0800_0000);
        put(&mut desc, 56, 0x1000);
        let tree = Known { root: 53, params: 0, bounds: [127., 0., 128., 128., 7e-6, 129.], at: 0x3_139b_ad00 };
        let old = build_scene(&desc, |_| Some(tree), false).bytes;
        let new = build_scene(&desc, |_| Some(tree), true).bytes;
        let at = place(w(&new, 48));
        assert_eq!(&old[..16], &new[..16]);
        assert_eq!(&old[40..at + 16], &new[40..at + 16]);
        let ray = Ray { from: [5e-6, 6e-6, 127.], to: [0., 0., 1.] };
        // At t=1 the inverse gives (127.999999, 6e-6, 128), inside the model.
        assert!(!enters(&old, at, false, 0, ray, 2.));
        assert!(enters(&new, at, false, 0, ray, 2.));
        assert!(f(&new, at + 28) >= 7e-6);
        assert_eq!(sound(&new, true), 1);
    }

    #[test]
    fn ray_instance_keeps_hit_group_mask_id_and_inverse() {
        let mut desc = [0; 64];
        for (at, value) in [(0, 2.0f32), (12, 8.0), (20, 1.0), (40, 1.0)] {
            put(&mut desc, at, value.to_bits());
        }
        put(&mut desc, 48, 0xa512_3456);
        put(&mut desc, 52, 0x0300_0000 | 1247);
        let tree = Known { root: 53, params: 0, bounds: [-1., -1., -1., 1., 1., 1.], at: 0x12_3456_7800 };
        desc[56..].copy_from_slice(&0x1000u64.to_le_bytes());
        let made = scene(&desc, |a| (a == 0x1000).then_some(tree));
        assert_eq!(made.used, 1);
        let at = w(&made.bytes, 52) as usize;
        let instance = &made.bytes[at..at + INSTANCE];
        assert_eq!(w(instance, 48), 0xa512_3456);
        assert_eq!(w(instance, 52), 0x0300_0000 | 1247);
        assert_eq!(w(instance, 56) & 0x1fff_ffff, tree.root);
        assert_eq!(u64::from(w(instance, 60)) << 8, tree.at);
        let ray = inside(instance, 0, Ray { from: [10., 2., 3.], to: [2., 1., 0.] });
        assert_eq!(ray.from, [1., 2., 3.]);
        assert_eq!(ray.to, [1., 1., 0.]);
        desc[51] = 0;
        assert_eq!(scene(&desc, |_| Some(tree)).used, 0);
    }

    #[test]
    fn tree_make_a_ray_finds_what_a_look_at_everything_finds() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let trees: HashMap<u32, Vec<u8>> = (0..40u32).map(|i| (0x100 + i, model(&mut rng, 1 + i as usize % 4))).collect();
        for tree in trees.values() {
            sound(tree, false);
        }
        for n in [0usize, 1, 2, 3, 4, 5, 17, 300, 5000] {
            let wide = (n as f32).sqrt() * 2.0 + 2.0;
            let mut list = Vec::new();
            for i in 0..n {
                // Some are of trees nobody made, some cannot be hit.
                let tree = if i % 11 == 10 { 0x999 } else { 0x100 + i as u32 % 40 };
                let mut one = desc(&mut rng, tree, wide);
                if i % 13 == 12 {
                    one[51] = 0;
                }
                if i % 17 == 16 {
                    one[..16].fill(0);
                }
                list.extend(one);
            }
            let started = std::time::Instant::now();
            let made = scene(&list, |address| trees.get(&((address >> 8) as u32)).and_then(|tree| Known::of(tree).ok()));
            let ms = started.elapsed().as_secs_f64() * 1e3;
            assert!(made.bytes.len() <= scene_size(n), "{n}: {} > {}", made.bytes.len(), scene_size(n));
            assert_eq!(made.used, (0..n).filter(|i| i % 11 != 10 && i % 13 != 12 && i % 17 != 16).count());
            let deepest = if made.used == 0 { 0 } else { sound(&made.bytes, true) };
            assert!(deepest < 30);
            let (mut hits, mut steps) = (0, 0);
            let rays = if n > 1000 { 3_000 } else { 20_000 };
            for _ in 0..rays {
                let from: V3 = [rng.to(-wide, wide), rng.to(-wide, wide), rng.to(-wide * 0.1 - 3.0, wide * 0.1 + 3.0)];
                let ray = Ray { from, to: [rng.to(-1.0, 1.0), rng.to(-1.0, 1.0), rng.to(-1.0, 1.0)] };
                let (found, n) = walk(&made.bytes, &trees, ray);
                assert_eq!(found, all(&made.bytes, &trees, ray));
                hits += usize::from(found.t.is_finite());
                steps += n;
            }
            eprintln!("tree make | instances={n} used={} ms={ms:.3} bytes={} deepest={deepest} hits={hits}/{rays} steps={:.1}", made.used, made.bytes.len(), steps as f64 / f64::from(rays));
        }
    }

    /// What a ray comes to before a scene is made: the empty one, and a record
    /// without an address, where every read gives 0. The node test of the card
    /// (`victory_shader::bvh`) then has nothing to go on with.
    #[test]
    fn ray_light_without_a_tree_is_a_miss() {
        use victory_shader::bvh;
        let mut rng = Rng(0x0dd_ba11);
        let empty = crate::title::empty_scene();
        assert!(empty.len() as u64 <= crate::direct::own_memory::SCENE_BYTES && empty.len().is_multiple_of(64));
        assert_eq!(w(&empty, 48) & 7, 5, "it starts with a box");
        for _ in 0..2_000 {
            let ray = Ray { from: std::array::from_fn(|_| rng.to(-500.0, 500.0)), to: std::array::from_fn(|_| rng.to(-1.0, 1.0)) };
            assert_eq!(walk(&empty, &HashMap::new(), ray), (FAR, 1), "one step, and no address is followed");
            let card = bvh::Ray::new(ray.from, ray.to, 1.0e4);
            let at = place(w(&empty, 48));
            let node: [u32; 28] = std::array::from_fn(|k| w(&empty, at + 4 * k));
            assert_eq!(bvh::intersect(&node, 5, &card, true), [bvh::NONE; 4]);
            for kind in [4, 5] {
                // Boxes of nothing around the origin, whose children are 0: a
                // ray through it goes on to node 0, of kind 0, which is no triangle.
                for child in bvh::intersect(&[0; 28], kind, &card, true) {
                    assert!(child == 0 || child == bvh::NONE);
                }
            }
            let end = bvh::intersect(&[0; 28], 0, &card, true).map(f32::from_bits);
            assert!(!(end[0] / end[1]).is_finite(), "{end:?}");
        }
    }

    #[test]
    fn tree_make_broken_input_is_an_error() {
        assert!(open(&[], &[], &mut Told::default()).is_err());
        let mut head = vec![0u8; 256];
        for (at, x) in [(0, PACKED), (4, 4), (12, 1), (40, 256), (52, 64)] {
            put(&mut head, at, x);
        }
        assert!(open(&head, &[], &mut Told::default()).is_err());
        put(&mut head, 12, u32::MAX);
        assert!(open(&head, &[], &mut Told::default()).is_err());
        assert!(Known::of(&head[..20]).is_err());
        assert!(indices(&[0; 12]).is_err());
        assert_eq!(scene(&[0; 640], |_| None).used, 0);
    }

    #[test]
    fn tree_make_packed_corners() {
        let mut place = [0u8; 32];
        for (i, x) in [1.0f32, 2.0, 3.0, 0.0, 0.5, 0.25, 2.0].into_iter().enumerate() {
            put(&mut place, 4 * i, x.to_bits());
        }
        // x = 0x010203, y = 0x040506, z = 0x0708
        let q: u64 = 0x0708 << 48 | 0x0405 << 32 | 0x01_0203 << 8 | 0x06;
        let want = [1.0 + 0.5 * 66051.0, 2.0 + 0.25 * 263_430.0, 3.0 + 2.0 * 1800.0];
        for (axis, order) in [(0, [2, 1, 0]), (1, [1, 2, 0]), (2, [0, 1, 2])] {
            put(&mut place, 12, axis);
            let of = Geometry { corners: Corners::Packed { bytes: &q.to_le_bytes(), place: &place }, indices: vec![0; 3], transform: &[] };
            assert_eq!(of.corner(0).unwrap(), order.map(|i: usize| want[i]));
            assert!(of.corner(1).is_err());
        }
    }

    /// Trees of the game, if `OW_TREES` names a folder with `packed-*.owp`.
    /// Files without the 32 bytes in front of the vertices: worked out from the
    /// bounds, where the tree has a single geometry.
    #[test]
    fn tree_make_trees_of_the_game() {
        let Some(folder) = std::env::var_os("OW_TREES") else { return };
        let (mut good, mut bad, mut told) = (0, std::collections::BTreeMap::<String, u32>::new(), Told::default());
        let (mut bytes, mut ms) = (0, 0.0);
        let mut files: Vec<_> = std::fs::read_dir(folder).unwrap().filter_map(|file| Some(file.ok()?.path())).filter(|path| path.extension().is_some_and(|e| e == "owp")).collect();
        files.sort();
        for path in files {
            let file = std::fs::read(&path).unwrap();
            if file.len() < 80 || w(&file, 20) as usize != file.len() {
                *bad.entry("a file cut short".into()).or_default() += 1;
                continue;
            }
            let long = |at: usize| u64::from_le_bytes(file[at..at + 8].try_into().unwrap());
            let mut parts: HashMap<(u32, u32), &[u8]> = HashMap::new();
            for i in 0..w(&file, 16) as usize {
                let at = 80 + 32 * i;
                if w(&file, at + 28) == 0 {
                    let from = w(&file, at + 24) as usize;
                    parts.insert((w(&file, at), w(&file, at + 4)), &file[from..from + long(at + 16) as usize]);
                }
            }
            let mut try_axis = |axis: u32, told: &mut Told| -> Result<Vec<u8>, String> {
                let packed = *parts.get(&(1, NONE)).ok_or("no source")?;
                let count = w(&file, 48);
                let bounds = bounds_of(packed)?;
                let mut places = Vec::new();
                for g in 0..count {
                    if let Some(place) = parts.get(&(7, g)) {
                        places.push(place.to_vec());
                        continue;
                    }
                    if count != 1 || parts.contains_key(&(5, g)) {
                        return Err("no place".into());
                    }
                    let corners = parts.get(&(3, g)).ok_or("no vertices")?;
                    let (mut lo, mut hi) = ([u32::MAX; 3], [0; 3]);
                    for q in corners.as_chunks::<8>().0 {
                        let q = u64::from_le_bytes(*q);
                        let whole = [(q >> 8 & 0xff_ffff) as u32, ((q >> 32 & 0xffff) << 8 | q & 0xff) as u32, (q >> 48) as u32];
                        for i in 0..3 {
                            (lo[i], hi[i]) = (lo[i].min(whole[i]), hi[i].max(whole[i]));
                        }
                    }
                    let order = [[2, 1, 0], [1, 2, 0], [0, 1, 2]][axis as usize];
                    let mut place = vec![0; 32];
                    for (to, from) in order.into_iter().enumerate() {
                        let scale = (bounds[to + 3] - bounds[to]) / (hi[from] - lo[from]).max(1) as f32;
                        put(&mut place, 4 * from, (bounds[to] - scale * lo[from] as f32).to_bits());
                        put(&mut place, 16 + 4 * from, scale.to_bits());
                    }
                    put(&mut place, 12, axis);
                    places.push(place);
                }
                let mut geometries = Vec::new();
                for g in 0..count {
                    let list = parts.get(&(4, g)).ok_or("no indices")?;
                    geometries.push(Geometry {
                        corners: Corners::Packed { bytes: parts.get(&(3, g)).ok_or("no vertices")?, place: &places[g as usize] },
                        indices: indices(list)?,
                        transform: parts.get(&(5, g)).copied().unwrap_or(&[]),
                    });
                }
                let started = std::time::Instant::now();
                let out = open(packed, &geometries, told)?;
                ms += started.elapsed().as_secs_f64() * 1e3;
                Ok(out)
            };
            let mut best: Option<(usize, usize, u32)> = None;
            let (mut why, mut each) = (String::new(), Vec::new());
            let guessed = !parts.contains_key(&(7, 0));
            for axis in 0..if guessed { 3 } else { 1 } {
                let mut one = Told::default();
                match try_axis(axis, &mut one) {
                    Ok(out) => {
                        sound(&out, false);
                        bytes += out.len();
                        each.push(one.outside);
                        if best.is_none_or(|best| one.outside < best.0) {
                            best = Some((one.outside, one.given, axis));
                        }
                    }
                    Err(error) => why = error,
                }
            }
            match best {
                Some((outside, given, axis)) => {
                    good += 1;
                    told.given += given;
                    told.outside += outside;
                    if guessed || outside != 0 {
                        eprintln!("tree make | {} axis={axis} guessed={guessed} given={given} outside={outside} of_axes={each:?}", path.file_name().unwrap().to_string_lossy());
                    }
                }
                None => *bad.entry(why).or_default() += 1,
            }
        }
        eprintln!("tree make | opened={good} bytes={bytes} ms={ms:.1} {told:?} | not opened {bad:?}");
    }
}