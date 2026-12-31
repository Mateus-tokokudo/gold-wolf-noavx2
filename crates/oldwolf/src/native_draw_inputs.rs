//! Reads are confined to a graphics context owned by this title thread.
//! Engine functions run here, before borrowing or locking a console list.
use super::{GRAPHICS, Kind, Miss, RootValues, Work};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub(super) static BASE: AtomicUsize = AtomicUsize::new(0);
pub(super) const SHARED: u64 = 0x70_0000_f0ff;
pub(super) const PIPELINE: u64 = 0x80fd_0000;
pub(super) const TARGETS: u64 = 0x50_0000;
/// The one of [`TARGETS`] a new depth state raises.
pub(super) const DEPTH_STATE: u64 = 0x10_0000;
/// The pipeline object set by hand, and the one sent last.
pub(super) const OBJECT_SET: usize = 0x12330;
pub(super) const OBJECT_NOTED: usize = noted::OBJECT;
pub(super) const FIXED: u64 = super::DRAW_MASK & !(SHARED | super::CALL_BACK);

/// What the engine notes of a list when it flushes, beside the values it
/// flushes them from. Its setters hold a new value against the note and take
/// the bit back when the two agree; its flush leaves out a pipeline object and
/// a table it finds noted, and its dispatch a pipeline. A draw that reaches
/// the list without the flush has to leave the same notes ([`Changes::note`]),
/// or the next one keeps what we set in between.
mod noted {
    /// (value, note, bytes) of the fixed state, all set by [`super::Fixed`].
    pub(super) const FIXED: [(usize, usize, usize); 5] = [
        (0x12310, 0x12390, 16), // blend factor
        (0x12338, 0x123b8, 24), // viewport
        (0x12350, 0x123d0, 16), // scissor, as set
        (0x12368, 0x123e8, 4),  // stencil reference, all of it
        (TOPOLOGY.0, TOPOLOGY.1, 1),
    ];
    pub(super) const TOPOLOGY: (usize, usize) = (0x1237d, 0x123fd);
    pub(super) const DEPTH_STATE: (usize, usize) = (0x1236e, 0x123ee);
    /// The bounds as sent: 0 to 1 while the depth state asks for none.
    pub(super) const BOUNDS: usize = 0x123f0;
    /// The pipeline object, set or found by key.
    pub(super) const OBJECT: usize = 0x123b0;
    /// The state behind it, of draws and dispatches alike.
    pub(super) const PIPELINE: usize = 0x32148;
    /// Where the four tables of the draws were bound last.
    pub(super) const TABLES: usize = 0x32180;
}

#[inline]
unsafe fn get<T: Copy>(at: usize) -> T {
    unsafe { (at as *const T).read_unaligned() }
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Table {
    pub(crate) layout: usize,
    pub(crate) slot: usize,
    pub(crate) count: usize,
    pub(crate) ready: u64,
    pub(crate) dirty: bool,
}

impl Table {
    unsafe fn lines(
        &self,
        mut visit: impl FnMut(usize, usize, usize, usize) -> Result<(), Miss>,
    ) -> Result<(), Miss> {
        unsafe {
            let mut next = self.layout + 0x18;
            for (kind, at) in [0xb, 0xd, 0xf].into_iter().enumerate() {
                let n = get::<u8>(self.layout + at);
                for _ in 0..n {
                    let word = get::<u32>(next) as usize;
                    next += 4;
                    let slot = word & 0x7ff;
                    let entry = (word >> 16) & 1023;
                    let null = if word & 0x8000 != 0 {
                        4
                    } else {
                        (word >> 12) & 3
                    };
                    if entry >= self.count || slot >= [1840, 880, 408][kind] {
                        return Err(Miss::Tables);
                    }
                    visit(kind, slot, entry, null)?;
                }
            }
        }
        Ok(())
    }

    // Resolve each upload once, including in check mode. This is the same
    // replacement of the lazy bytes by the object the original flush sees.
    unsafe fn resolve(&self, ctx: usize, resolve: [Resolve; 2]) -> Result<(), Miss> {
        unsafe {
            self.lines(|kind, slot, _, _| {
                if kind == 1 {
                    return Ok(());
                }
                let size = (ctx + if kind == 0 { 0x6200 } else { 0x70c0 } + slot * 2) as *mut u16;
                let bytes = size.read_unaligned();
                if bytes != 0 {
                    let object = (ctx + OBJECTS[kind] + slot * 8) as *mut usize;
                    size.write_unaligned(0);
                    let made =
                        resolve[kind / 2](ctx, slot, object.read_unaligned(), bytes as usize);
                    object.write_unaligned(made);
                }
                Ok(())
            })
        }
    }

    /// Destination is a fresh, exclusive run in the list's descriptor pages.
    pub(crate) unsafe fn fill(&self, ctx: usize, nulls: [usize; 3], to: u64) -> Result<(), Miss> {
        unsafe {
            std::ptr::write_bytes(to as *mut u8, 0, self.count * 32);
            self.lines(|kind, slot, entry, null| {
                let object = get::<usize>(ctx + OBJECTS[kind] + slot * 8);
                let source = if object == 0 {
                    get::<usize>(nulls[kind] + if kind == 2 { 0 } else { null * 8 })
                } else {
                    get::<usize>(object + if kind == 2 { 0x38 } else { 0x18 })
                };
                if source == 0 {
                    return Err(Miss::Tables);
                }
                let record = get::<[u64; 4]>(source);
                ((to as usize + 32 * entry) as *mut [u64; 4]).write_unaligned(record);
                Ok(())
            })
        }
    }

    /// Only declared entries are initialized by the original. Oldwolf
    /// descriptors are identified by the tag and the two payload dwords.
    pub(crate) unsafe fn contents(&self, start: u64) -> Vec<[u32; 3]> {
        let mut out = Vec::with_capacity(self.count);
        unsafe {
            let _ = self.lines(|_, _, entry, _| {
                out.push(get(start as usize + 32 * entry));
                Ok(())
            });
        }
        out
    }
}

const OBJECTS: [usize; 3] = [0x40, 0x39c0, 0x5540];
type Resolve = unsafe extern "system" fn(usize, usize, usize, usize) -> usize;
type Lookup = unsafe extern "system" fn(*const u8, u8) -> usize;

#[repr(align(16))]
struct Key([u8; 32]);

/// The engine's object and the pipeline state behind it.
unsafe fn pipeline(ctx: usize, lookup: Lookup) -> Result<(usize, usize), Miss> {
    unsafe {
        let mut object = get::<usize>(ctx + 0x12330);
        if object == 0 {
            let mut key = Key([0; 32]);
            key.0[..8].copy_from_slice(&get::<[u8; 8]>(ctx + 0x12328));
            key.0[8..16].copy_from_slice(&get::<[u8; 8]>(ctx + 0x12320));
            key.0[16..18].copy_from_slice(&get::<[u8; 2]>(ctx + 0x12378));
            key.0[18..20].copy_from_slice(&get::<[u8; 2]>(ctx + 0x1236e));
            key.0[20] = get(ctx + 0x1236c);
            key.0[21] = get::<u8>(ctx + 0x1237a) & 0x7f;
            key.0[22] = match get::<u8>(ctx + 0x1237d) {
                1 => 1,
                2 | 3 => 2,
                17 => 17,
                32.. => 32,
                _ => 4,
            };
            key.0[23..].copy_from_slice(&get::<[u8; 9]>(ctx + 0x12410));
            object = lookup(key.0.as_ptr(), get(ctx + 0x126e2));
        }
        if object == 0 {
            return Err(Miss::Pipeline);
        }
        let wait = (ctx + 0x126e2) as *const u8;
        if wait.read_volatile() == 1 {
            while ((object + 0x1d) as *const i8).read_volatile() >= 0 && wait.read_volatile() != 0 {
                std::thread::yield_now();
            }
        }
        let pso = ((object + 0x38) as *const usize).read_volatile();
        if pso == 0 {
            Err(Miss::Pipeline)
        } else {
            Ok((object, pso))
        }
    }
}

#[derive(Default, Clone, Copy)]
pub(crate) struct Targets {
    pub(crate) colors: [u64; 8],
    pub(crate) count: usize,
    pub(crate) depth: Option<u64>,
}
impl Targets {
    unsafe fn read(ctx: usize) -> Self {
        let mut out = Self::default();
        unsafe {
            for i in 0..get::<u32>(ctx + 0x1268c).min(8) as usize {
                let view = get::<usize>(ctx + 0x12640 + 8 * i);
                if view == 0 {
                    break;
                }
                out.colors[i] = get(view + 0x20);
                out.count += 1;
            }
            let depth = get::<usize>(ctx + 0x12680);
            if depth != 0 {
                out.depth = Some(get(depth + 0x20));
            }
        }
        out
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Buffer(pub(crate) u64, pub(crate) u32, pub(crate) u32);

#[derive(Default)]
pub(crate) struct Fixed {
    pub(crate) viewport: [f32; 6],
    pub(crate) scissor: [i32; 4],
    pub(crate) blend: [f32; 4],
    pub(crate) stencil: u32,
    pub(crate) bounds: [f32; 2],
    pub(crate) topology: u32,
    pub(crate) vertices: [Buffer; 16],
    pub(crate) count: usize,
    pub(crate) index: Option<Buffer>,
}

/// The kind of primitive a context draws.
pub(super) const KIND: usize = noted::TOPOLOGY.0;

/// The flush sets the kinds 6 (fan) and 19 (quads) as lists of triangles, any
/// other as it is. The indices for it: [`super::Corners`].
unsafe fn topology(ctx: usize) -> u32 {
    match unsafe { get::<u8>(ctx + noted::TOPOLOGY.0) } {
        6 | 19 => 4,
        kind => kind.into(),
    }
}

impl Fixed {
    unsafe fn read(ctx: usize, depth: usize) -> Result<Self, Miss> {
        unsafe {
            let viewport = get::<[f32; 6]>(ctx + 0x12338);
            let [x, y, w, h, _, _] = viewport;
            let [l, t, r, b] = get::<[i32; 4]>(ctx + 0x12350);
            let clip = |v: i32, a: f32, z: f32| v.min((a + z) as i32).max(a as i32);
            let scissor = [
                clip(l, x, w),
                clip(t, y, h),
                clip(l.wrapping_add(r), x, w),
                clip(t.wrapping_add(b), y, h),
            ];
            let state = get::<usize>(depth + 8 * get::<u16>(ctx + 0x1236e) as usize);
            let bounds = if state != 0 && get::<u32>(state + 0x44) != 0 {
                get(ctx + 0x12370)
            } else {
                [0., 1.]
            };
            let mut out = Self {
                viewport,
                scissor,
                blend: get(ctx + 0x12310),
                stencil: get::<u32>(ctx + 0x12368) & 255,
                bounds,
                topology: topology(ctx),
                ..Self::default()
            };
            let buffer = |obj: usize, place: Option<u64>| {
                let stride = u32::from(get::<u16>(obj + 12)) & 4095;
                let len = get::<u32>(obj + 8).checked_mul(stride)?;
                let offset = place.map_or(0, |p| (p >> 32) as u32);
                let field = match place {
                    Some(p) => p as u32,
                    None => match stride {
                        2 => 57,
                        4 => 42,
                        _ => return None,
                    },
                };
                Some(Buffer(
                    get::<u64>(obj + 0x38).checked_add(offset as u64)?,
                    len.checked_sub(offset)?,
                    field,
                ))
            };
            for i in 0..get::<u32>(ctx + 0x12530).min(16) as usize {
                let obj = get::<usize>(ctx + 0x12420 + 8 * i);
                if obj != 0 {
                    out.vertices[out.count] =
                        buffer(obj, Some(get(ctx + 0x12538 + 8 * i))).ok_or(Miss::State)?;
                    out.count += 1;
                }
            }
            let obj = get::<usize>(ctx + 0x12638);
            if obj != 0 {
                out.index = Some(buffer(obj, None).ok_or(Miss::State)?);
            }
            Ok(out)
        }
    }
}

pub(crate) struct Changes {
    pub(crate) problems: super::Misses,
    pub(crate) ctx: usize,
    pub(crate) bits: u64,
    pub(crate) pipeline: Option<usize>,
    object: usize,
    pub(crate) targets: Option<Targets>,
    pub(crate) fixed: Option<Fixed>,
    pub(crate) tables: [Table; 4],
    pub(crate) nulls: [usize; 3],
    pub(crate) roots: Option<RootValues>,
    pub(crate) barriers: u32,
}

impl Changes {
    pub(super) unsafe fn read(ctx: usize, bits: u64, work: Work) -> Self {
        let base = BASE.load(Relaxed);
        unsafe {
            Self::read_with(
                ctx,
                bits,
                work,
                base + 0x75a58d0,
                std::mem::transmute::<usize, Lookup>(base + 0xb5a5d0),
                [0x4d9f1f0, 0x4d9f500].map(|off| std::mem::transmute::<usize, Resolve>(base + off)),
                [base + 0x75e7540, base + 0x75e7570, base + 0x75e7598],
            )
        }
    }

    unsafe fn read_with(
        ctx: usize,
        bits: u64,
        work: Work,
        depth: usize,
        lookup: Lookup,
        resolve: [Resolve; 2],
        nulls: [usize; 3],
    ) -> Self {
        let mut failures = super::Misses::default();
        let mut result = Self {
            problems: super::Misses::default(),
            ctx,
            bits,
            pipeline: None,
            object: 0,
            targets: None,
            fixed: None,
            tables: [Table::default(); 4],
            nulls,
            roots: None,
            barriers: 0,
        };
        unsafe {
            // An object set by hand raises a bit of its own, and the flush
            // goes by the note instead of any bit.
            let set = get::<usize>(ctx + OBJECT_SET);
            let refresh = bits & PIPELINE != 0 || set != 0 && set != get(ctx + noted::OBJECT);
            // A dispatch re-raises the entire shared mask. The list's current
            // PSO may then be compute, even with an unchanged graphics key.
            if (refresh || bits & SHARED == SHARED)
                && let Some((object, pso)) = failures.take(pipeline(ctx, lookup))
            {
                result.object = object;
                result.pipeline = Some(pso);
            }
            if bits & TARGETS != 0 {
                result.targets = Some(Targets::read(ctx));
            }
            // The flush compares the topology whatever the bits say.
            let (kind, note) = noted::TOPOLOGY;
            if bits & FIXED != 0 || get::<u8>(ctx + kind) != get::<u8>(ctx + note) {
                result.fixed = failures.take(Fixed::read(ctx, depth));
            }
            if !matches!(
                work,
                Work::Mesh(_)
                    | Work::Indirect(super::Indirect {
                        kind: Kind::Mesh,
                        ..
                    })
            ) && !matches!(topology(ctx), 4 | 5 | 17)
            {
                failures.add(Miss::Topology);
            }
            let layout = get::<usize>(ctx + 0x12328);
            if layout == 0 {
                failures.add(Miss::Roots);
            } else {
                if refresh || bits & super::INLINE_ROOTS != 0 {
                    result.roots = failures.take(RootValues::read(ctx));
                }
                for (i, t) in result.tables.iter_mut().enumerate() {
                    let slot = get::<u8>(layout + 0x50 + i);
                    if slot == 255 {
                        continue;
                    }
                    let address = get::<usize>(layout + 0x30 + 8 * i);
                    if address == 0 {
                        continue;
                    }
                    let count = get::<u16>(address + 8) as usize;
                    if count == 0 || count > 1024 || slot >= 64 {
                        failures.add(Miss::Tables);
                        continue;
                    }
                    let ready = get::<u64>(ctx + 0x32160 + 8 * i);
                    let dirty = refresh || bits & (0x1011 << i) != 0;
                    *t = Table {
                        layout: address,
                        slot: slot as usize,
                        count,
                        ready,
                        dirty,
                    };
                    if dirty && ready == 0 {
                        failures.take(t.resolve(ctx, resolve));
                    }
                }
            }
            result.barriers = get(ctx + GRAPHICS + 0x1b1a0);
            if result.barriers > (0x1b1a0 - 0xa0) / 16 {
                failures.add(Miss::Barriers);
                result.barriers = 0;
            }
        }
        result.problems = failures;
        result
    }

    /// Leaves the engine's notes as its own flush would have, once the draw is
    /// in the list. `tables` are the addresses bound for it, 0 where none was.
    ///
    /// # Safety
    /// As for reading: the context is this thread's and has not moved since.
    pub(crate) unsafe fn note(&self, tables: [u64; 4]) {
        unsafe fn put<T>(at: usize, value: T) {
            unsafe { (at as *mut T).write_unaligned(value) }
        }
        let ctx = self.ctx;
        unsafe {
            if let Some(pso) = self.pipeline {
                put(ctx + noted::OBJECT, self.object);
                put(ctx + noted::PIPELINE, pso);
            }
            if self.targets.is_some() {
                let (state, note) = noted::DEPTH_STATE;
                put(ctx + note, get::<u16>(ctx + state));
            }
            if let Some(fixed) = &self.fixed {
                for (value, note, bytes) in noted::FIXED {
                    std::ptr::copy_nonoverlapping(
                        (ctx + value) as *const u8,
                        (ctx + note) as *mut u8,
                        bytes,
                    );
                }
                put(ctx + noted::BOUNDS, fixed.bounds);
            }
            for (i, address) in tables.into_iter().enumerate() {
                if address != 0 {
                    put(ctx + noted::TABLES + 8 * i, address);
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::super::{CALL_BACK, DISPATCH_BITS, DRAW_BITS, PENDING, call_back, consume, share};
    use super::*;
    use std::{hint::black_box, time::Instant};

    struct Fake {
        ctx: Vec<u64>,
        layout: [usize; 12],
        table: [u32; 12],
        pipeline: [usize; 8],
        record: [u64; 4],
        object: [usize; 9],
        depth: usize,
        null: [usize; 5],
        color: [usize; 5],
    }
    unsafe extern "system" fn resolve(ctx: usize, slot: usize, obj: usize, size: usize) -> usize {
        unsafe {
            let calls = (ctx + 0x32010) as *mut usize;
            calls.write(calls.read() + 1);
            if slot == 1 && size == 16 { obj } else { 0 }
        }
    }
    unsafe extern "system" fn lookup(key: *const u8, _wait: u8) -> usize {
        unsafe {
            let bytes = key.read() as usize;
            let object = key.add(8).cast::<usize>().read_unaligned();
            if key.addr() % 16 != 0 || key.add(22).read() != 4 || object == 0 {
                return 0;
            }
            if bytes != get::<u8>(object) as usize {
                return 0;
            }
            object
        }
    }
    impl Fake {
        fn new() -> Box<Self> {
            let mut f = Box::new(Self {
                ctx: vec![0; 0x47c00 / 8],
                layout: [0; 12],
                table: [0; 12],
                pipeline: [0; 8],
                record: [11, 22, 33, 44],
                object: [0; 9],
                depth: 0,
                null: [0; 5],
                color: [0; 5],
            });
            f.pipeline[0] = f.layout.as_ptr().addr() & 255;
            f.pipeline[7] = 0x5555;
            f.ctx[0x12320 / 8] = f.pipeline.as_ptr().addr() as u64;
            f.ctx[0x12328 / 8] = f.layout.as_ptr().addr() as u64;
            f.layout[6] = f.table.as_ptr().addr();
            f.layout[10] = 0x0101_0000_ffff_ff00;
            f.ctx[0x47a48 / 8] = 77;
            f.table[2] = 4 | 2 << 24;
            f.table[3] = (1 << 8) | (1 << 24);
            f.table[6..10].copy_from_slice(&[1, 1 << 16, 2 << 16, 3 << 16]);
            f.object[1] = 8 | (4 << 32);
            f.object[3] = f.record.as_ptr().addr();
            f.object[7] = 0x9000;
            f.ctx[0x48 / 8] = f.object.as_ptr().addr() as u64;
            f.null.fill(f.record.as_ptr().addr());
            f.ctx[0x12428 / 8] = f.object.as_ptr().addr() as u64;
            f.ctx[0x12530 / 8] = 2;
            f.ctx[0x12540 / 8] = (4 << 32) | 16;
            f.ctx[0x12638 / 8] = f.object.as_ptr().addr() as u64;
            f.ctx[0x12640 / 8] = f.color.as_ptr().addr() as u64;
            f.color[4] = 0x123456;
            f.ctx[0x12688 / 8] = 1 << 32;
            f.ctx[0x12378 / 8] = 4 << 40;
            f.ctx[0x123f8 / 8] = 4 << 40;
            f.ctx[0x12368 / 8] = 0x1ff;
            f.ctx[0x12358 / 8] = (500 << 32) | 400;
            let c = f.ctx.as_mut_ptr() as usize;
            unsafe {
                ((c + 0x12338) as *mut [f32; 6]).write([1., 2., 80., 90., 0., 1.]);
            }
            f
        }

        fn read(&mut self, bits: u64) -> Changes {
            unsafe {
                let changes = Changes::read_with(
                    self.ctx.as_mut_ptr() as usize,
                    bits,
                    Work::Indexed(4, 1, 0, 0),
                    std::ptr::from_ref(&self.depth).addr(),
                    lookup,
                    [resolve; 2],
                    [self.null.as_ptr().addr(); 3],
                );
                changes.problems.finish().unwrap();
                changes
            }
        }
    }

    #[test]
    fn native_draw_independent_and_combined_state() {
        let mut f = Fake::new();
        for bits in [
            0,
            1,
            0x100,
            0x10000,
            TARGETS,
            super::super::INLINE_ROOTS,
            super::super::DRAW_MASK & !CALL_BACK,
        ] {
            let c = f.read(bits);
            assert_eq!(c.pipeline, (bits & PIPELINE != 0).then_some(0x5555));
            assert_eq!(c.tables[0].dirty, bits & (PIPELINE | 0x1011) != 0);
            assert_eq!(c.targets.is_some(), bits & TARGETS != 0);
            if let Some(t) = c.targets {
                assert_eq!(&t.colors[..t.count], &[0x123456]);
            }
            assert_eq!(c.fixed.is_some(), bits & FIXED != 0);
            if let Some(s) = c.fixed {
                assert_eq!(s.scissor, [1, 2, 81, 92]);
                assert_eq!(s.bounds, [0., 1.]);
                assert_eq!(s.stencil, 255);
                assert_eq!(s.index, Some(Buffer(0x9000, 32, 42)));
                assert_eq!(&s.vertices[..s.count], &[Buffer(0x9004, 28, 16)]);
            }
            if let Some(r) = c.roots {
                assert_eq!(r.constants.unwrap().1.as_slice(), &[77]);
            }
        }
        f.ctx[0x12330 / 8] = f.pipeline.as_ptr().addr() as u64;
        f.ctx[0x12320 / 8] = 0;
        assert_eq!(f.read(PIPELINE).pipeline, Some(0x5555));
    }

    #[test]
    fn native_draw_leaves_the_notes_of_the_engines_flush() {
        let mut f = Fake::new();
        // The last flush saw another viewport, scissor, topology and depth
        // state, and a dispatch came after it.
        f.ctx[0x123b8 / 8..0x123e0 / 8].fill(!0);
        f.ctx[0x123e8 / 8] = 9 << 48;
        f.ctx[0x123f8 / 8] = 5 << 40;
        f.ctx[0x32148 / 8] = 0x7777;
        f.ctx[0x32180 / 8..0x321a0 / 8].fill(0x1100);
        let c = f.read(super::super::DRAW_MASK & !CALL_BACK);
        unsafe { c.note([0x2200, 0, 0x4400, 0]) };
        assert_eq!(f.ctx[0x123b0 / 8], f.pipeline.as_ptr().addr() as u64);
        assert_eq!(f.ctx[0x32148 / 8], 0x5555);
        for (value, note, bytes) in noted::FIXED {
            let at = f.ctx.as_ptr().addr();
            let words = |from: usize| unsafe {
                std::slice::from_raw_parts((at + from) as *const u8, bytes)
            };
            assert_eq!(words(value), words(note), "+{value:#x}");
        }
        assert_eq!(f.ctx[0x123e8 / 8], 0x1ff);
        assert_eq!(f.ctx[0x123f0 / 8], u64::from(1f32.to_bits()) << 32);
        assert_eq!(
            f.ctx[0x32180 / 8..0x321a0 / 8],
            [0x2200, 0x1100, 0x4400, 0x1100]
        );
        // What this draw did not touch keeps its note.
        let c = f.read(1);
        f.ctx[0x32148 / 8] = 0x7777;
        f.ctx[0x12338 / 8] = 0;
        let before = f.ctx[0x123b8 / 8];
        unsafe { c.note([0; 4]) };
        assert_eq!(f.ctx[0x32148 / 8], 0x7777);
        assert_eq!(f.ctx[0x123b8 / 8], before);
        assert_eq!(f.ctx[0x32180 / 8], 0x2200);
    }

    #[test]
    fn native_draw_goes_by_the_notes_where_the_flush_does() {
        let mut f = Fake::new();
        // An object set by hand raises bit 35, none of the key's bits.
        f.ctx[0x12330 / 8] = f.pipeline.as_ptr().addr() as u64;
        assert_eq!((1u64 << 35) & PIPELINE, 0);
        let c = f.read(1 << 35);
        assert_eq!(c.pipeline, Some(0x5555));
        assert!(c.tables[0].dirty && c.roots.is_some());
        unsafe { c.note([0; 4]) };
        let c = f.read(0);
        assert!(c.pipeline.is_none() && c.fixed.is_none() && !c.tables[0].dirty);
        // After a dispatch the note is empty and every bit is up.
        f.ctx[0x123b0 / 8] = 0;
        assert_eq!(f.read(SHARED).pipeline, Some(0x5555));
        // The topology counts without its bit.
        f.ctx[0x123b0 / 8] = f.ctx[0x12330 / 8];
        f.ctx[0x12378 / 8] = 5 << 40;
        assert_eq!(f.read(0).fixed.unwrap().topology, 5);
        // Two more kinds are lists of triangles, noted as they were given.
        for kind in [6, 19] {
            f.ctx[0x12378 / 8] = kind << 40;
            let c = f.read(0);
            assert_eq!(c.fixed.as_ref().unwrap().topology, 4);
            unsafe { c.note([0; 4]) };
            assert_eq!(f.ctx[0x123f8 / 8] >> 40 & 0xff, kind);
        }
    }

    #[test]
    fn native_draw_ready_lazy_empty_and_retained_table() {
        let mut f = Fake::new();
        f.ctx[0x32160 / 8] = 0x9900;
        f.ctx[0x6200 / 8] = 16 << 16;
        let ready = f.read(1);
        assert_eq!(ready.tables[0].ready, 0x9900);
        assert_eq!(f.ctx[0x32010 / 8], 0);
        f.ctx[0x32160 / 8] = 0;
        let c = f.read(1);
        let t = c.tables[0];
        assert_eq!(f.ctx[0x6200 / 8], 0);
        assert_eq!(f.ctx[0x32010 / 8], 1);
        let mut built = [[0u64; 4]; 4];
        let old = [f.record; 4];
        unsafe {
            t.fill(c.ctx, c.nulls, built.as_mut_ptr() as u64).unwrap();
            assert_eq!(built, old);
            assert_eq!(
                t.contents(built.as_ptr() as u64),
                t.contents(old.as_ptr() as u64)
            );
            built[3][0] += 1;
            assert_ne!(
                t.contents(built.as_ptr() as u64),
                t.contents(old.as_ptr() as u64)
            );
        }
        assert!(!f.read(0).tables[0].dirty);
        assert!(f.read(1).tables[0].dirty);
        assert_eq!(f.ctx[0x32010 / 8], 1);
    }

    extern "system" fn nested(ctx: usize, _bits: u64, data: usize) {
        unsafe {
            call_back(ctx);
            let list = get::<usize>(ctx + GRAPHICS + 0x48);
            if list == data {
                let count = list as *mut u64;
                count.write(count.read() + 1);
            }
            ((ctx + PENDING) as *mut u64).write(1 | TARGETS);
        }
    }

    #[test]
    fn native_draw_callback_records_then_legacy_draw_then_dispatch() {
        let mut f = Fake::new();
        let ctx = f.ctx.as_mut_ptr() as usize;
        let mut list = 0u64;
        let status = std::sync::atomic::AtomicU32::new(0);
        f.ctx[0x12198 / 8] = std::ptr::from_ref(&status) as u64;
        f.ctx[0x122c0 / 8] = nested as *const () as u64;
        f.ctx[0x122c8 / 8] = std::ptr::from_mut(&mut list) as u64;
        f.ctx[(GRAPHICS + 0x48) / 8] = f.ctx[0x122c8 / 8];
        f.ctx[PENDING / 8] = CALL_BACK | 0x100;
        f.ctx[(GRAPHICS + 0x1b1a0) / 8] = 1;
        unsafe {
            call_back(ctx);
            let bits = share(ctx);
            let c = f.read(bits);
            assert_eq!(list, 1);
            assert_eq!(bits, TARGETS | 0x101);
            assert_eq!(c.barriers, 1);
            consume(ctx, bits, c.barriers);
            assert_eq!(f.ctx[DRAW_BITS / 8], 0);
            assert_eq!(f.ctx[(GRAPHICS + 0x1b1a0) / 8], 0);
            f.ctx[PENDING / 8] = 0x200;
            let old = share(ctx);
            assert_eq!(old, 0x200);
            f.ctx[DRAW_BITS / 8] = 0;
            assert_eq!(share(ctx), 0);
            assert!(!f.read(0).tables[0].dirty);
            assert_eq!(f.ctx[DISPATCH_BITS / 8] & SHARED, SHARED);
        }
    }

    #[test]
    fn native_draw_rebinds_after_dispatch_and_reports_simultaneous_faults() {
        let mut f = Fake::new();
        assert_eq!(f.read(SHARED).pipeline, Some(0x5555));
        f.table[2] = 0;
        f.ctx[0x12378 / 8] = 0;
        f.ctx[(GRAPHICS + 0x1b1a0) / 8] = u32::MAX as u64;
        let c = unsafe {
            Changes::read_with(
                f.ctx.as_mut_ptr() as usize,
                1,
                Work::Linear(1, 1, 0),
                std::ptr::from_ref(&f.depth).addr(),
                lookup,
                [resolve; 2],
                [0; 3],
            )
        };
        for why in [Miss::Topology, Miss::Barriers, Miss::Tables] {
            assert_ne!(c.problems.0 & (1 << why as usize), 0);
        }
        assert_eq!(c.barriers, 0);
    }

    #[test]
    fn native_draw_timing() {
        let mut f = Fake::new();
        let mut out = [[0u64; 4]; 4];
        for (name, bits) in [("clean", 0), ("table", 1), ("pipeline", 0x10000)] {
            let mut samples = [0u128; 7];
            for ns in &mut samples {
                let start = Instant::now();
                for _ in 0..50000 {
                    f.ctx[PENDING / 8] = black_box(bits);
                    let ctx = f.ctx.as_mut_ptr() as usize;
                    unsafe {
                        call_back(ctx);
                        let raised = share(ctx);
                        let c = black_box(f.read(raised));
                        let table = c.tables[0];
                        if table.dirty {
                            table.fill(ctx, c.nulls, out.as_mut_ptr() as u64).unwrap();
                        }
                        black_box(&out);
                        consume(ctx, raised, c.barriers);
                    }
                }
                *ns = start.elapsed().as_nanos();
            }
            samples.sort_unstable();
            println!(
                "native_draw_timing {name} {:.2} ns",
                samples[3] as f64 / 50000.
            );
        }
    }
}
