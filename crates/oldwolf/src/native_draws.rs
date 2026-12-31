//! Callback and lazy resolution run before locking. Changes are applied to the
//! same graphics state, pipeline, roots and epochs that ordinary calls read.
//! Only after publishing the draw and its barriers do we consume draw bits,
//! propagating shared state to dispatches. On fallback the original owns all
//! outstanding bits and barriers. A served callback or upload is never replayed.
//! Check mode uses private bindings and descriptor pages, restores the list,
//! then lets the original consume the pending work and submit the only draw.
#[path = "native_draw_inputs.rs"]
pub(crate) mod inputs;

use std::sync::{
    OnceLock,
    atomic::{
        AtomicU64, AtomicUsize,
        Ordering::{Acquire, Relaxed, Release},
    },
};

#[path = "native_draw_check.rs"]
pub(crate) mod check;
use super::{IMAGE_SIZE, TIMESTAMP, jump, page_near, write_code};
use crate::live::{self, Id};
use check::Record;

const MESH: &[u8] = &[0x41, 0x56, 0x56, 0x57, 0x53];
const R13: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
const R12: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54];
/// Opens a list for a context: (its graphics part).
static OPEN: AtomicUsize = AtomicUsize::new(0);
/// The flush of the draws: (context, bits to send).
static FLUSH: AtomicUsize = AtomicUsize::new(0);
const STRIDE: usize = 32;

#[derive(Clone, Copy)]
pub(crate) enum Work {
    Mesh(u32),
    Linear(u32, u32, u32),
    Indexed(u32, u32, u32, i32),
    Indirect(Indirect),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Linear,
    Indexed,
    Mesh,
}

/// What the engine would give to ExecuteIndirect: the resource and the place
/// in it. Taken as it is, never looked for by address. Buffers of every kind
/// can lie at one address, and only the resource tells which is meant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Indirect {
    pub(crate) kind: Kind,
    pub(crate) resource: usize,
    pub(crate) offset: u64,
}

/// The one buffer behind all arguments given by address: where the engine
/// keeps its resource and its address.
const ARGUMENTS: usize = 0x75d_f108;
const ARGUMENTS_ADDRESS: usize = 0x75d_f140;

impl Indirect {
    fn at(kind: Kind, address: u64) -> Work {
        let base = inputs::BASE.load(Acquire);
        unsafe { Self::within(kind, address, base + ARGUMENTS, base + ARGUMENTS_ADDRESS) }
    }

    unsafe fn within(kind: Kind, address: u64, resource: usize, start: usize) -> Work {
        unsafe {
            Work::Indirect(Self {
                kind,
                resource: (resource as *const usize).read_unaligned(),
                offset: address.wrapping_sub((start as *const u64).read_unaligned()),
            })
        }
    }

    /// `object` is the engine's own buffer, which can be a part of a resource.
    fn from_buffer(kind: Kind, object: usize, offset: u32) -> Work {
        unsafe {
            let part = ((object + 0x10) as *const u16).read_unaligned() & 0x2040 != 0;
            let start = if part {
                ((object + 0x14) as *const u32).read_unaligned()
            } else {
                0
            };
            Work::Indirect(Self {
                kind,
                resource: ((object + 0x20) as *const usize).read_unaligned(),
                offset: start.wrapping_add(offset).into(),
            })
        }
    }
}

pub(crate) const GRAPHICS: usize = 0x12780;
const DRAW_MASK: u64 = 0x3ff_fffd_ffff;
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);

macro_rules! reasons {
    ($($name:ident),+) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(crate) enum Miss { $($name),+ }
        const REASONS: &[Miss] = &[$(Miss::$name),+];

    };
}
reasons!(
    Zero, Segment, Barriers, Callback, Pipeline, Targets, Tables, Roots, State, Cold, List,
    Disabled, Program, Topology, Arguments, Eager, Capture, Panic, TableRoom
);

static CHECK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn active() -> bool {
    ORIGINAL.load(Relaxed) != 0
}

pub(crate) fn checking() -> bool {
    CHECK.load(Relaxed)
}

#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Misses(u32);
impl From<Miss> for Misses {
    fn from(reason: Miss) -> Self {
        Self(1 << (reason as usize))
    }
}
impl Misses {
    pub(crate) fn add(&mut self, reason: Miss) {
        self.0 |= Self::from(reason).0;
    }
    pub(crate) fn take<T>(&mut self, value: Result<T, Miss>) -> Option<T> {
        match value {
            Ok(value) => Some(value),
            Err(why) => {
                self.add(why);
                None
            }
        }
    }
    pub(crate) fn finish(self) -> Result<(), Self> {
        if self.0 == 0 { Ok(()) } else { Err(self) }
    }
}
// Separate cache lines for writers. A title thread owns one stripe. Reporting
// samples monotonic totals so no reset races a writer's load/store pair.
const N: usize = 5 + REASONS.len();
#[repr(align(64))]
struct Stripe([AtomicU64; N]);
static COUNTERS: [Stripe; 128] = [const { Stripe([const { AtomicU64::new(0) }; N]) }; 128];
static PREVIOUS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static NEXT: AtomicUsize = AtomicUsize::new(0);
thread_local! {static STRIPE:usize=NEXT.fetch_add(1,Relaxed);}
#[inline]
fn count(field: usize) {
    STRIPE.with(|&i| {
        if i < COUNTERS.len() - 1 {
            let v = &COUNTERS[i].0[field];
            v.store(v.load(Relaxed).wrapping_add(1), Relaxed);
        } else {
            COUNTERS[COUNTERS.len() - 1].0[field].fetch_add(1, Relaxed);
        }
    });
}
fn totals() -> [u64; N] {
    let mut sums = [0u64; N];
    for stripe in &COUNTERS[..NEXT.load(Relaxed).min(COUNTERS.len())] {
        for (sum, n) in sums.iter_mut().zip(&stripe.0) {
            *sum = sum.wrapping_add(n.load(Relaxed));
        }
    }
    for (sum, previous) in sums.iter_mut().zip(&PREVIOUS) {
        *sum = sum.wrapping_sub(previous.swap(*sum, Relaxed));
    }
    sums
}
pub(crate) fn count_tables(tables: &[inputs::Table; 4], kept: u8) {
    for (i, t) in tables.iter().enumerate() {
        if t.layout != 0 {
            count(if !t.dirty || kept & (1 << i) != 0 {
                4
            } else if t.ready != 0 {
                2
            } else {
                3
            });
        }
    }
}

pub(crate) type Outcome = Result<Option<Box<Record>>, Misses>;
type Capture = unsafe fn(usize, Work, &inputs::Changes) -> Outcome;
static CAPTURE: OnceLock<Capture> = OnceLock::new();
static VTABLE: AtomicUsize = AtomicUsize::new(0);

/// Learn the interface from a real dispatch before trusting a context's list.
/// No reference to the dispatch or the list survives the call.
pub(crate) unsafe fn register(list: usize, capture: Capture) {
    if ORIGINAL.load(Relaxed) != 0 && CAPTURE.get().is_none() {
        CAPTURE.get_or_init(|| {
            VTABLE.store(unsafe { (list as *const usize).read() }, Release);
            capture
        });
    }
}

const INLINE_ROOTS: u64 = 0x70_0000_0000;

pub(crate) struct RootValues {
    pub(crate) constants: Option<(usize, smallvec::SmallVec<[u32; 64]>)>,
    pub(crate) addresses: smallvec::SmallVec<[(usize, u64); 16]>,
}

impl RootValues {
    /// This build stores (first parameter, count) pairs on the layout and
    /// contiguous inline data on the context. No descriptor tables or lazy
    /// uploads can be reconstructed from these fields.
    unsafe fn read(ctx: usize) -> Result<Self, Miss> {
        unsafe {
            let layout = ((ctx + 0x12328) as *const usize).read_unaligned();
            if layout == 0 {
                return Err(Miss::Roots);
            }
            let pair = |offset: usize| {
                let [slot, n] = ((layout + offset) as *const [u8; 2]).read_unaligned();
                (usize::from(slot), usize::from(n))
            };
            let mut used = 0u64;
            let mut claim = |slot: usize| {
                if slot >= 64 || used & (1u64 << slot) != 0 {
                    return Err(Miss::Roots);
                }
                used |= 1u64 << slot;
                Ok(())
            };
            let (slot, n) = pair(0x56);
            let constants = if n == 0 {
                None
            } else {
                if n > 64 {
                    return Err(Miss::Roots);
                }
                claim(slot)?;
                let words = (0..n)
                    .map(|i| ((ctx + 0x47a48 + 4 * i) as *const u32).read_unaligned())
                    .collect();
                Some((slot, words))
            };
            let mut addresses = smallvec::SmallVec::new();
            for (pair_at, values) in [(0x58, 0xda40usize), (0x5a, 0xda80)] {
                let (first, n) = pair(pair_at);
                if n > 8 {
                    return Err(Miss::Roots);
                }
                for i in 0..n {
                    claim(first + i)?;
                    let address = ((ctx + values + 8 * i) as *const u64).read_unaligned();

                    addresses.push((first + i, address));
                }
            }

            Ok(Self {
                constants,
                addresses,
            })
        }
    }
}

/// The engine wants its passes called before the flush.
const CALL_BACK: u64 = 0x300_0000_0000;
const DISPATCH_MASK: u64 = 0x372_0002_f0ff;
const PENDING: usize = 0x20;
const DRAW_BITS: usize = 0x12520;
const DISPATCH_BITS: usize = 0x12528;

/// Calls the passes that asked for it, once, as the engine's flush begins.
/// Raised bits move to the sets of the draws and of the dispatches, as the
/// flush moves them, so what we do not take still finds every change. Only
/// the call itself is used up. It may record, split the list or raise more:
/// read segment, barriers, list and bits after this, never before.
unsafe fn call_back(ctx: usize) {
    unsafe {
        let get = |at: usize| ((ctx + at) as *const u64).read_unaligned();
        let put = |at: usize, v: u64| ((ctx + at) as *mut u64).write_unaligned(v);
        let share = || {
            let raised = get(PENDING);
            put(DRAW_BITS, get(DRAW_BITS) | raised & DRAW_MASK);
            put(DISPATCH_BITS, get(DISPATCH_BITS) | raised & DISPATCH_MASK);
            put(PENDING, 0);
        };
        if (get(PENDING) | get(DRAW_BITS)) & CALL_BACK == 0 {
            return;
        }
        share();
        let bits = get(DRAW_BITS);
        // Gone before the call: a draw of the callback must not call it again.
        put(DRAW_BITS, bits & !CALL_BACK);
        let callback = get(0x122c0) as usize;
        if callback != 0 {
            let status = &*(get(0x12198) as *const std::sync::atomic::AtomicU32);
            let callback: extern "system" fn(usize, u64, usize) = std::mem::transmute(callback);
            status.fetch_add(0x400_0000, Relaxed);
            callback(ctx, bits, get(0x122c8) as usize);
            status.fetch_sub(0x400_0000, Relaxed);
        }
        share();
        put(DRAW_BITS, get(DRAW_BITS) & !CALL_BACK);
    }
}

/// Merge freshly raised bits before entering any function which might record
/// again. Original fallback sees all changes except a callback already served.
unsafe fn share(ctx: usize) -> u64 {
    unsafe {
        let pending = (ctx + PENDING) as *mut u64;
        let raised = pending.read_unaligned();
        let draw = (ctx + DRAW_BITS) as *mut u64;
        let bits = draw.read_unaligned() | (raised & DRAW_MASK);
        if raised != 0 {
            let other = (ctx + DISPATCH_BITS) as *mut u64;
            other.write_unaligned(other.read_unaligned() | (raised & DISPATCH_MASK));
            draw.write_unaligned(bits);
            pending.write_unaligned(0);
        }
        bits
    }
}

unsafe fn consume(ctx: usize, bits: u64, barriers: u32) {
    unsafe {
        let draw = (ctx + DRAW_BITS) as *mut u64;
        draw.write_unaligned(draw.read_unaligned() & !bits);
        if bits & inputs::SHARED != 0 {
            let other = (ctx + DISPATCH_BITS) as *mut u64;
            other.write_unaligned(other.read_unaligned() | inputs::SHARED);
        }
        if barriers != 0 {
            ((ctx + GRAPHICS + 0x1b1a0) as *mut [u64; 3]).write_unaligned([0; 3]);
        }
        ((ctx + 0x121a4) as *mut u8).write(1);
    }
}

/// The barriers of the bound targets. When the targets or the depth state
/// change, the engine's flush brings each target into the state of one in the
/// tracker of the context, adds the barriers this takes to those that wait
/// and sends them all. The tracker is asked again when the image is read: one
/// it never saw as a target gets no barrier then either, and the read finds
/// what the card has not written back (pale squares on the map, run 1824).
///
/// Ranges and first uses are the tracker's business, so its flush does this
/// part, and only this. Of the two bits that lead there we send the one that
/// leaves setting the targets to us. It would set the pipeline on the way,
/// by its object and the note of it: two equal ones, never looked into, step
/// over that. What the draw needs else is still up in the draw bits.
///
/// # Safety
/// `ctx` is a graphics context of this thread with an open list, and `flush`
/// the function of this build.
unsafe fn move_targets(ctx: usize, flush: unsafe extern "system" fn(usize, u64)) {
    unsafe {
        let object = (ctx + inputs::OBJECT_SET) as *mut usize;
        let note = (ctx + inputs::OBJECT_NOTED) as *mut usize;
        let saved = (object.read_unaligned(), note.read_unaligned());
        object.write_unaligned(1);
        note.write_unaligned(1);
        flush(ctx, inputs::DEPTH_STATE);
        object.write_unaligned(saved.0);
        note.write_unaligned(saved.1);
    }
}

/// The first draw of a context can come before anything has opened its list.
/// Then the entries open it, ahead of the callback, and so do we.
///
/// # Safety
/// `ctx` is a graphics context of this thread, `open` the function of this
/// build.
unsafe fn open_list(ctx: usize, open: unsafe extern "system" fn(usize)) {
    unsafe {
        let graphics = ctx + GRAPHICS;
        if ((graphics + 0x48) as *const usize).read_unaligned() == 0 {
            open(graphics);
        }
    }
}

unsafe fn attempt(ctx: usize, work: Work) -> Outcome {
    let mut issues = Misses::default();
    if matches!(
        work,
        Work::Mesh(0)
            | Work::Linear(0, ..)
            | Work::Linear(_, 0, _)
            | Work::Indexed(0, ..)
            | Work::Indexed(_, 0, ..)
    ) {
        issues.add(Miss::Zero);
    }
    if ctx == 0 {
        issues.add(Miss::Segment);
    }
    if CAPTURE.get().is_none() {
        issues.add(Miss::Cold);
    }
    if issues.0 != 0 {
        return Err(issues);
    }
    unsafe {
        let capture = CAPTURE.get().ok_or(Miss::Cold)?;
        open_list(ctx, std::mem::transmute::<usize, _>(OPEN.load(Acquire)));
        call_back(ctx);
        let bits = share(ctx);
        let list_at = (ctx + GRAPHICS + 0x48) as *const usize;
        let list = list_at.read_unaligned();
        if list == 0
            || !list.is_multiple_of(align_of::<usize>())
            || (list as *const usize).read() != VTABLE.load(Acquire)
        {
            return Err(Miss::List.into());
        }
        if bits & inputs::TARGETS != 0 {
            move_targets(ctx, std::mem::transmute::<usize, _>(FLUSH.load(Acquire)));
        }
        let changes = inputs::Changes::read(ctx, bits, work);
        if list_at.read_unaligned() != list
            || ((ctx + DRAW_BITS) as *const u64).read_unaligned() != bits
            || ((ctx + PENDING) as *const u64).read_unaligned() & DRAW_MASK != 0
        {
            let mut issues = changes.problems;
            issues.add(Miss::Segment);
            return Err(issues);
        }
        let result = capture(list, work, &changes)?;
        if result.is_none() {
            consume(ctx, bits, changes.barriers);
        }

        Ok(result)
    }
}

/// Where the engine keeps the indices it draws quads and fans with.
const QUAD_INDICES: usize = 0x75e_77c8;
const FAN_INDICES: usize = 0x75e_77d0;
/// The bound index buffer of a context, and the draw bit that says it changed.
const INDEX: usize = 0x12638;
const INDEX_CHANGED: u64 = 1 << 24;

/// Unindexed vertices that are the corners of quads (kind 19) or a fan (6).
/// The card draws neither: the flush asks for a list of triangles, and the
/// engine's own draw puts the indices of those triangles in the place of the
/// bound ones, for this draw. So do we. Without them three corners in a row
/// make a triangle, whichever quads they are of (the dotted lines half way
/// between two lamps at night).
struct Corners {
    ctx: usize,
    /// What was bound, to be put back.
    bound: usize,
}

impl Corners {
    /// What `work` is for a list of triangles, with those indices bound.
    /// `Err`: only the engine's draw knows what to do.
    ///
    /// # Safety
    /// `ctx` is a graphics context of this thread, `indices` where the two
    /// buffers are kept, that of the quads first.
    unsafe fn bind(ctx: usize, work: Work, indices: [usize; 2]) -> Result<(Work, Option<Self>), ()> {
        let Work::Linear(count, instances, first) = work else {
            return Ok((work, None));
        };
        // SAFETY: as the caller says.
        unsafe {
            let (indices, triangles) = match ((ctx + inputs::KIND) as *const u8).read() {
                19 => (indices[0], count.wrapping_mul(6) / 4),
                6 => (indices[1], count.wrapping_mul(3).wrapping_sub(6)),
                _ => return Ok((work, None)),
            };
            let indices = (indices as *const usize).read_unaligned();
            if indices == 0 || count < 3 {
                return Err(());
            }
            let corners = Self {
                ctx,
                bound: ((ctx + INDEX) as *const usize).read_unaligned(),
            };
            corners.set(indices);
            Ok((Work::Indexed(triangles, instances, 0, first as i32), Some(corners)))
        }
    }

    unsafe fn set(&self, to: usize) {
        unsafe {
            let index = (self.ctx + INDEX) as *mut usize;
            if index.read_unaligned() != to {
                index.write_unaligned(to);
                let bits = (self.ctx + DRAW_BITS) as *mut u64;
                bits.write_unaligned(bits.read_unaligned() | INDEX_CHANGED);
            }
        }
    }
}

impl Drop for Corners {
    fn drop(&mut self) {
        // SAFETY: made by `bind`, on the thread and for the time of one draw.
        unsafe { self.set(self.bound) }
    }
}

fn route(ctx: usize, work: Work, call: impl FnOnce()) {
    let base = inputs::BASE.load(Acquire);
    let bound = match ctx {
        0 => Ok((work, None)),
        // SAFETY: the engine draws with this context on this thread.
        _ => unsafe { Corners::bind(ctx, work, [base + QUAD_INDICES, base + FAN_INDICES]) },
    };
    // The engine's draw binds the same indices, finds them there and leaves
    // them, so what was bound comes back here on either way.
    let (work, _corners) = match bound {
        Ok((work, corners)) if corners.is_none() || live::on(Id::QuadCorners) => (work, corners),
        _ => {
            count(1);
            return call();
        }
    };
    let result = std::panic::catch_unwind(|| unsafe { attempt(ctx, work) });
    let expected = match result.unwrap_or(Err(Miss::Panic.into())) {
        Ok(None) => {
            count(0);
            return;
        }
        Ok(record) => record,
        Err(why) => {
            count(1);
            let mut bits = why.0;
            while bits != 0 {
                count(5 + bits.trailing_zeros() as usize);
                bits &= bits - 1;
            }
            None
        }
    };
    if checking() {
        check::with_original(expected, call);
    } else {
        call();
    }
}

// Generate the fallback ABI and the installation order from one table.
macro_rules! entries {
    ($($id:literal $rva:literal $bytes:ident $name:ident($ctx:ident $(,$arg:ident:$ty:ty)*) => $work:expr;)+) => {
        $(extern "system" fn $name($ctx: usize, $($arg:$ty),*) {
            route($ctx, $work, || {
                let original: unsafe extern "system" fn(usize, $($ty),*) =
                    unsafe { std::mem::transmute(ORIGINAL.load(Acquire) + STRIDE * $id) };
                unsafe { original($ctx, $($arg),*) };
            });
        })+

        fn sites() -> Vec<(usize, &'static [u8], usize)> {
            let mut sites = Vec::new();
            $(assert_eq!($id, sites.len());
              sites.push(($rva, $bytes, $name as *const () as usize));)+
            sites
        }
    };
}
entries! {
    0 0x555_e640 MESH draw_mesh(ctx, count:u32) => Work::Mesh(count);
    1 0x248_ce00 R13 draw_indexed(ctx, count:u32, instances:u32, first:u32, base:i32) => Work::Indexed(count, instances, first, base);
    2 0xb_fa70 R13 draw(ctx, count:u32, instances:u32, first:u32) => Work::Linear(count, instances, first);
    3 0x27_4750 R13 draw_one(ctx, count:u32, first:u32, base:i32) => Work::Indexed(count, 1, first, base);
    4 0x248_d000 R13 draw_from(ctx, buffer:usize, offset:u32) => Indirect::from_buffer(Kind::Linear, buffer, offset);
    5 0x248_d350 R13 draw_indexed_from(ctx, buffer:usize, offset:u32) => Indirect::from_buffer(Kind::Indexed, buffer, offset);
    6 0x4e3_3e10 R13 draw_mesh_from(ctx, buffer:usize, offset:u32) => Indirect::from_buffer(Kind::Mesh, buffer, offset);
    7 0x248_d1b0 R12 draw_at(ctx, address:u64) => Indirect::at(Kind::Linear, address);
    8 0x248_d500 R12 draw_indexed_at(ctx, address:u64) => Indirect::at(Kind::Indexed, address);
    9 0x555_e800 R12 draw_mesh_at(ctx, address:u64) => Indirect::at(Kind::Mesh, address);
}

pub(super) fn frame() {
    if ORIGINAL.load(Relaxed) == 0 {
        return;
    }
    let frame = FRAMES.fetch_add(1, Relaxed) + 1;
    if !frame.is_multiple_of(30) {
        return;
    }
    let counts = totals();
    let mut old = String::new();
    for &reason in REASONS {
        use std::fmt::Write;
        let n = counts[5 + reason as usize];
        if n != 0 {
            let _ = write!(old, " {reason:?}={n}");
        }
    }
    eprintln!(
        "oldwolf native draws | frame={frame} taken={} old={} reasons=[{old}] ready={} built={} kept={} {}",
        counts[0],
        counts[1],
        counts[2],
        counts[3],
        counts[4],
        check::report()
    );
}

/// Startup only. No title thread can execute the entry during installation.
pub(super) unsafe fn install(base: usize, size: u32, timestamp: u32) {
    if live::int(Id::NativeDraws) == 0 || ORIGINAL.load(Relaxed) != 0 {
        return;
    }
    if timestamp != TIMESTAMP || size != IMAGE_SIZE {
        eprintln!("oldwolf native draws off | unknown build");
        return;
    }
    let sites = sites();
    for &(rva, entry, _) in &sites {
        if unsafe { std::slice::from_raw_parts((base + rva) as *const u8, entry.len()) } != entry {
            eprintln!("oldwolf native draws off | unexpected entry +{rva:#x}");
            return;
        }
    }
    let Some(page) = page_near(base, size as usize) else {
        eprintln!("oldwolf native draws off | no relay page");
        return;
    };
    let Some((code, patches)) = plan(base, page, &sites) else {
        return;
    };
    if !unsafe { write_code(page, &code) } {
        return;
    }
    CHECK.store(live::int(Id::NativeDraws) == 2, Release);
    inputs::BASE.store(base, Release);
    OPEN.store(base + 0x18_8430, Release);
    FLUSH.store(base + 0x3_2520, Release);
    ORIGINAL.store(page, Release);
    if !unsafe { publish(&patches) } {
        ORIGINAL.store(0, Release);
        CHECK.store(false, Release);
        eprintln!("oldwolf native draws off | entry write failed");
    }
}

struct Patch {
    at: usize,
    original: &'static [u8],
    bytes: Vec<u8>,
}

fn plan(
    base: usize,
    page: usize,
    sites: &[(usize, &'static [u8], usize)],
) -> Option<(Vec<u8>, Vec<Patch>)> {
    let mut code = Vec::new();
    let mut patches = Vec::new();
    for &(rva, entry, hook) in sites {
        let at = base + rva;
        let end = code.len() + STRIDE;
        // Whole, position-independent pushes. Jump back after the last push.
        code.extend_from_slice(entry);
        code.extend(jump(page + code.len(), at + entry.len(), 5)?);
        let bytes = jump(at, page + code.len(), entry.len())?;
        patches.push(Patch {
            at,
            original: entry,
            bytes,
        });
        // RIP-relative absolute jump does not clobber argument registers.
        code.extend([0xff, 0x25, 0, 0, 0, 0]);
        code.extend(hook.to_le_bytes());
        if code.len() > end || end > super::PAGE_BYTES {
            return None;
        }
        code.resize(end, 0xcc);
    }
    Some((code, patches))
}

// Secure write access to every entry before changing any of them. Restore in
// reverse order because multiple entries may share the same protection page.
unsafe fn publish(patches: &[Patch]) -> bool {
    use windows_sys::Win32::System::{
        Diagnostics::Debug::FlushInstructionCache,
        Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect},
        Threading::GetCurrentProcess,
    };
    let mut protections = Vec::with_capacity(patches.len());
    unsafe {
        for p in patches {
            let mut old = 0;
            if VirtualProtect(p.at as _, p.bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                break;
            }
            protections.push((p, old));
        }
        let mut ok = protections.len() == patches.len();
        if ok {
            for p in patches {
                std::ptr::copy_nonoverlapping(p.bytes.as_ptr(), p.at as *mut u8, p.bytes.len());
            }
            ok = FlushInstructionCache(GetCurrentProcess(), std::ptr::null(), 0) != 0;
            if !ok {
                for p in patches {
                    std::ptr::copy_nonoverlapping(
                        p.original.as_ptr(),
                        p.at as *mut u8,
                        p.original.len(),
                    );
                }
                FlushInstructionCache(GetCurrentProcess(), std::ptr::null(), 0);
            }
        }
        for (p, old) in protections.into_iter().rev() {
            let mut ignored = 0;
            VirtualProtect(p.at as _, p.bytes.len(), old, &mut ignored);
        }
        ok
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relays_return_after_the_stolen_pushes() {
        let base = 0x140000000usize;
        let page = base + IMAGE_SIZE as usize;
        let sites = sites();
        let (code, patches) = plan(base, page, &sites).unwrap();
        let target = |at: usize, bytes: &[u8]| {
            assert_eq!(bytes[0], 0xe9);
            (at + 5)
                .wrapping_add_signed(i32::from_le_bytes(bytes[1..5].try_into().unwrap()) as isize)
        };
        for (i, (&(rva, entry, hook), patch)) in sites.iter().zip(&patches).enumerate() {
            let offset = i * STRIDE;
            let back = offset + entry.len();
            assert_eq!(&code[offset..back], entry);
            assert_eq!(target(page + back, &code[back..]), base + rva + entry.len());
            assert_eq!(patch.bytes.len(), entry.len());
            assert_eq!(target(patch.at, &patch.bytes), page + back + 5);
            assert_eq!(&code[back + 11..back + 19], &hook.to_le_bytes());
        }
    }

    #[test]
    fn indirect_draws_read_from_what_the_engine_would_pass() {
        let key = |work| match work {
            Work::Indirect(key) => key,
            _ => unreachable!(),
        };
        let is = |kind, resource, offset| Indirect {
            kind,
            resource,
            offset,
        };
        // Resource at +0x20. The start at +0x14 counts for a part only.
        let from = |flags: u64, offset| {
            let object = [0, 0, 0x100 << 32 | flags, 0, 0x7000];
            let at = std::ptr::from_ref(&object) as usize;
            key(Indirect::from_buffer(Kind::Mesh, at, offset))
        };
        assert_eq!(from(0, 16), is(Kind::Mesh, 0x7000, 16));
        assert_eq!(from(0x40, 16), is(Kind::Mesh, 0x7000, 0x110));
        assert_eq!(from(0x2000, 16), is(Kind::Mesh, 0x7000, 0x110));
        // The engine adds the two in 32 bits.
        assert_eq!(from(0x40, u32::MAX).offset, 0xff);
        let (resource, start) = (0x8000usize, 0x4000u64);
        let within = |address| unsafe {
            key(Indirect::within(
                Kind::Indexed,
                address,
                std::ptr::from_ref(&resource) as usize,
                std::ptr::from_ref(&start) as usize,
            ))
        };
        assert_eq!(within(0x4030), is(Kind::Indexed, 0x8000, 0x30));
        // An address ahead of the buffer reaches past its end.
        assert!(within(0x3ff0).offset > u64::from(u32::MAX));
    }

    #[test]
    fn quads_and_fans_are_drawn_with_the_engines_indices() {
        let mut ctx = vec![0u64; (INDEX + 8) / 8];
        let at = ctx.as_mut_ptr() as usize;
        let kept = [0x1111usize, 0x2222];
        let indices = [&raw const kept[0] as usize, &raw const kept[1] as usize];
        let read = |offset: usize| unsafe { ((at + offset) as *const u64).read_volatile() };
        let write = |offset: usize, v: u64| unsafe { ((at + offset) as *mut u64).write_volatile(v) };
        let kind = |v: u8| unsafe { ((at + inputs::KIND) as *mut u8).write_volatile(v) };
        write(INDEX, 0x3333);
        for (of, count, triangles, object) in [(19, 56, 84, 0x1111), (19, 48, 72, 0x1111), (6, 7, 15, 0x2222)] {
            kind(of);
            write(DRAW_BITS, 0);
            let (work, corners) = unsafe { Corners::bind(at, Work::Linear(count, 2, 8), indices) }.unwrap();
            assert!(matches!(work, Work::Indexed(n, 2, 0, 8) if n == triangles));
            assert_eq!((read(INDEX), read(DRAW_BITS)), (object, INDEX_CHANGED));
            write(DRAW_BITS, 0);
            drop(corners);
            assert_eq!((read(INDEX), read(DRAW_BITS)), (0x3333, INDEX_CHANGED));
        }
        // Every other draw is what it was, and so is the context.
        write(DRAW_BITS, 0);
        for (of, work) in [(4, Work::Linear(6, 1, 0)), (19, Work::Indexed(6, 1, 0, 0)), (17, Work::Linear(3, 1, 0))] {
            kind(of);
            let (same, corners) = unsafe { Corners::bind(at, work, indices) }.unwrap();
            assert!(corners.is_none());
            assert_eq!(std::mem::discriminant(&same), std::mem::discriminant(&work));
        }
        // Too early for the buffers, or nothing to draw: the engine's business.
        kind(19);
        let none = [0usize; 2];
        let none = [&raw const none[0] as usize; 2];
        assert!(unsafe { Corners::bind(at, Work::Linear(4, 1, 0), none) }.is_err());
        assert!(unsafe { Corners::bind(at, Work::Linear(2, 1, 0), indices) }.is_err());
        assert_eq!((read(INDEX), read(DRAW_BITS)), (0x3333, 0));
    }

    #[test]
    fn a_context_without_a_list_opens_one_and_no_other_does() {
        unsafe extern "system" fn open(graphics: usize) {
            unsafe {
                let list = (graphics + 0x48) as *mut usize;
                list.write_unaligned(list.read_unaligned() + 0x9000);
            }
        }
        let mut ctx = vec![0u64; (GRAPHICS + 0x50) / 8];
        for _ in 0..2 {
            unsafe { open_list(ctx.as_mut_ptr() as usize, open) };
            assert_eq!(ctx[(GRAPHICS + 0x48) / 8], 0x9000);
        }
    }

    #[test]
    fn context_roots_are_copied_and_reject_overlapping_parameters() {
        let mut layout = [0u8; 96];
        layout[0x56..0x5c].copy_from_slice(&[2, 1, 3, 1, 4, 1]);
        let mut ctx = vec![0u8; 0x47b48];
        ctx[0x12328..0x12330].copy_from_slice(&layout.as_ptr().addr().to_le_bytes());
        ctx[0x47a48..0x47a4c].copy_from_slice(&7u32.to_le_bytes());
        ctx[0xda40..0xda48].copy_from_slice(&8u64.to_le_bytes());
        ctx[0xda80..0xda88].copy_from_slice(&9u64.to_le_bytes());
        let values = unsafe { RootValues::read(ctx.as_ptr().addr()) }.unwrap();
        assert_eq!(values.constants, Some((2, smallvec::smallvec![7])));
        assert_eq!(values.addresses.as_slice(), &[(3, 8), (4, 9)]);
        layout[0x58] = 2;
        std::hint::black_box(&layout);
        assert!(matches!(
            unsafe { RootValues::read(ctx.as_ptr().addr()) },
            Err(Miss::Roots)
        ));
    }

    extern "system" fn raises(ctx: usize, bits: u64, data: usize) {
        unsafe {
            let seen = &mut *(data as *mut [u64; 3]);
            let at = |o: usize| ((ctx + o) as *const u64).read_unaligned();
            *seen = [seen[0] + 1, bits, at(DRAW_BITS) & CALL_BACK];
            // A table of both pipes, and the wish to be called again.
            ((ctx + PENDING) as *mut u64).write_unaligned(1 | CALL_BACK);
        }
    }

    #[test]
    fn the_callback_runs_once_and_every_other_bit_stays() {
        let mut ctx = vec![0u64; 0x12600 / 8];
        let status = AtomicU64::new(5);
        let mut seen = [0u64; 3];
        let base = ctx.as_mut_ptr().addr();
        let put = |at: usize, v: u64| unsafe { ((base + at) as *mut u64).write(v) };
        let get = |at: usize| unsafe { ((base + at) as *const u64).read() };
        put(0x12198, std::ptr::from_ref(&status).addr() as u64);
        put(0x122c0, raises as *const () as u64);
        put(0x122c8, std::ptr::from_mut(&mut seen).addr() as u64);

        put(PENDING, 0x50_0000);
        unsafe { call_back(base) };
        assert_eq!(
            (get(PENDING), get(DRAW_BITS)),
            (0x50_0000, 0),
            "nobody asked"
        );

        put(PENDING, 0x50_0000 | 0x2_0000 | CALL_BACK);
        put(DRAW_BITS, 0x1_0000);
        unsafe { call_back(base) };
        let seen = unsafe { std::ptr::from_ref(&seen).read_volatile() };
        assert_eq!(seen, [1, 0x51_0000 | CALL_BACK, 0]);
        assert_eq!(get(PENDING), 0);
        assert_eq!(get(DRAW_BITS), 0x51_0001);
        assert_eq!(
            get(DISPATCH_BITS),
            0x2_0001 | CALL_BACK,
            "the dispatches still ask"
        );
        assert_eq!(status.load(Relaxed), 5);

        put(0x122c0, 0);
        put(DRAW_BITS, CALL_BACK | 2);
        unsafe { call_back(base) };
        assert_eq!(get(DRAW_BITS), 2, "no callback: nothing to wait for");
    }

    /// Its part of the engine's flush: one waiting barrier, then all sent.
    unsafe extern "system" fn flush(ctx: usize, bits: u64) {
        unsafe {
            let word = |at: usize| (ctx + at) as *mut u64;
            assert_eq!(bits, inputs::TARGETS & !(1 << 22));
            // Equal and not zero: the pipeline is neither looked up nor set.
            let object = word(inputs::OBJECT_SET).read();
            assert!(object != 0 && object == word(inputs::OBJECT_NOTED).read());
            word(0x8).write(word(0x8).read() + 1 + word(GRAPHICS + 0x1b1a0).read());
            word(GRAPHICS + 0x1b1a0).write(0);
        }
    }

    #[test]
    fn the_targets_move_with_what_waits_and_the_pipeline_stays() {
        for (object, note) in [(0u64, 0u64), (0, 0x7000), (0x7000, 0), (0x7000, 0x8000)] {
            let mut ctx = vec![0u64; 0x47c00 / 8];
            ctx[inputs::OBJECT_SET / 8] = object;
            ctx[inputs::OBJECT_NOTED / 8] = note;
            ctx[DRAW_BITS / 8] = inputs::TARGETS;
            ctx[(GRAPHICS + 0x1b1a0) / 8] = 3;
            unsafe { move_targets(ctx.as_mut_ptr() as usize, flush) };
            assert_eq!(ctx[1], 4);
            assert_eq!(ctx[(GRAPHICS + 0x1b1a0) / 8], 0);
            assert_eq!(ctx[inputs::OBJECT_SET / 8], object);
            assert_eq!(ctx[inputs::OBJECT_NOTED / 8], note);
            // Left up: the key of the pipeline goes by these bits too.
            assert_eq!(ctx[DRAW_BITS / 8], inputs::TARGETS);
        }
    }

    #[test]
    fn native_draw_preserves_compute_and_does_not_consume_later_changes() {
        let mut ctx = vec![0u64; 0x31000 / 8];
        let at = ctx.as_mut_ptr() as usize;
        ctx[PENDING / 8] = 0x2_0000 | 1 | inputs::TARGETS;
        let bits = unsafe { share(at) };
        assert_eq!(bits, inputs::TARGETS | 1);
        ctx[DRAW_BITS / 8] |= 8;
        unsafe {
            consume(at, bits, 0);
        }
        assert_eq!(ctx[DRAW_BITS / 8], 8);
        assert_eq!(ctx[DISPATCH_BITS / 8], 0x2_0000 | inputs::SHARED);
        ctx[DRAW_BITS / 8] = 0;
        ctx[PENDING / 8] = 0x2_0000;
        assert_eq!(unsafe { share(at) }, 0);
    }
}
