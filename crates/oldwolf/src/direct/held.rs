//! What the commands of a list use, held once by their list (`LIST_HOLDS`).
//!
//! Each draw had a count of its own on all it names: the buffer behind each root
//! and vertex view, the targets, the program, the heaps, the device. Nearly all roots lie in
//! the same few buffers, so every title thread that recorded, and every thread
//! that let go of a list, added and took away at the same few numbers, some
//! thirty times a draw, and each time the line went from one core to another.
//! The commands of a list are freed together, so one count for the list does.

use std::{
    cell::{Cell, RefCell},
    mem::ManuallyDrop,
    ops::Deref,
    sync::{
        Arc, Weak,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
};

use crate::{com::Ref, memory::Buffer};

use super::{Device, ViewHeap, bindless::NativeCompute, descriptors::Attachment, graphics::native::NativeGraphics};

/// An owner, with a count of its own or lent by the list.
pub(super) struct Held<P> {
    one: ManuallyDrop<P>,
    own: bool,
}

impl<P> Held<P> {
    pub(super) fn own(one: P) -> Self {
        Self { one: ManuallyDrop::new(one), own: true }
    }

    /// # Safety
    /// `one`, or another count of the same, outlives what is returned.
    pub(in crate::direct) unsafe fn lent(one: &P) -> Self {
        // SAFETY: never dropped, and by the caller's word what it points to stays.
        Self { one: ManuallyDrop::new(unsafe { std::ptr::read(one) }), own: false }
    }
}

impl<P> Deref for Held<P> {
    type Target = P;

    fn deref(&self) -> &P {
        &self.one
    }
}

impl<P> Drop for Held<P> {
    fn drop(&mut self) {
        if self.own {
            // SAFETY: once, here, and only what has a count of its own.
            unsafe { ManuallyDrop::drop(&mut self.one) };
        }
    }
}

/// Whether a buffer lives that nobody here has to keep.
pub(super) enum Alive {
    Weak(Weak<Buffer>),
    List(Held<Arc<Buffer>>),
}

impl Alive {
    pub(super) fn of(buffer: &Held<Arc<Buffer>>) -> Self {
        if buffer.own {
            Self::Weak(Arc::downgrade(&buffer.one))
        } else {
            // SAFETY: by the same list as `buffer`.
            Self::List(unsafe { Held::lent(&buffer.one) })
        }
    }

    pub(super) fn is_gone(&self) -> bool {
        match self {
            Self::Weak(buffer) => buffer.upgrade().is_none_or(|buffer| buffer.is_dead()),
            Self::List(buffer) => buffer.is_dead(),
        }
    }
}

/// So many are looked through for one that is not where it was last.
const LOOKED_THROUGH: usize = 64;
const PLACES: usize = 64;

pub(super) struct Kept<P> {
    all: Vec<P>,
    /// By key, where in `all` it was put or found last.
    places: [u32; PLACES],
}

impl<P> Default for Kept<P> {
    fn default() -> Self {
        Self { all: Vec::new(), places: [0; PLACES] }
    }
}

impl<P: Listed> Kept<P> {
    fn place(key: usize) -> usize {
        ((key as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize
    }

    fn find(&mut self, key: usize) -> Option<&P> {
        let place = &mut self.places[Self::place(key)];
        if self.all.get(*place as usize).is_none_or(|one| one.key() != key) {
            // Of more only the last: another count for the same does no harm.
            let from = self.all.len().saturating_sub(LOOKED_THROUGH);
            *place = (from + self.all[from..].iter().position(|one| one.key() == key)?) as u32;
        }
        self.all.get(*place as usize)
    }

    fn add(&mut self, one: P) -> &P {
        self.places[Self::place(one.key())] = self.all.len() as u32;
        self.all.push(one);
        &self.all[self.all.len() - 1]
    }
}

/// What a list can hold.
pub(super) trait Listed: Clone {
    fn key(&self) -> usize;
    fn kept(holds: &Holds) -> &RefCell<Kept<Self>>;
}

macro_rules! listed {
    ($($what:ty: $field:ident, $one:ident => $key:expr;)*) => {
        /// What the commands recorded so far use.
        pub(super) struct Holds {
            on: bool,
            lent: Cell<u64>,
            $($field: RefCell<Kept<$what>>,)*
        }

        /// The same once the list is closed, for as long as its commands.
        #[derive(Default)]
        #[allow(dead_code)]
        pub(super) struct ForCommands {
            $($field: Vec<$what>,)*
        }

        impl Holds {
            pub(in crate::direct) fn with(on: bool) -> Self {
                Self { on, lent: Cell::new(0), $($field: RefCell::default(),)* }
            }

            pub(in crate::direct) fn take_buffers(&mut self) -> Vec<Arc<Buffer>> {
                self.lent.set(0);
                std::mem::take(self.buffers.get_mut()).all
            }

            /// For the commands taken out of the list. What is recorded next has
            /// nothing yet.
            pub(super) fn take(&mut self) -> ForCommands {
                let mut held = 0;
                let kept = ForCommands {
                    $($field: {
                        let all = std::mem::take(self.$field.get_mut()).all;
                        held += all.len() as u64;
                        all
                    },)*
                };
                if held != 0 {
                    WORK[0].fetch_add(1, Relaxed);
                    WORK[1].fetch_add(held, Relaxed);
                    WORK[2].fetch_add(self.lent.take(), Relaxed);
                }
                kept
            }
        }

        $(impl Listed for $what {
            fn key(&self) -> usize {
                let $one = self;
                $key
            }

            fn kept(holds: &Holds) -> &RefCell<Kept<Self>> {
                &holds.$field
            }
        })*
    };
}

listed! {
    Arc<Buffer>: buffers, one => Arc::as_ptr(one).addr();
    Arc<Attachment>: targets, one => Arc::as_ptr(one).addr();
    Arc<NativeGraphics>: graphics, one => Arc::as_ptr(one).addr();
    Arc<NativeCompute>: computes, one => Arc::as_ptr(one).addr();
    Ref<Device>: devices, one => std::ptr::from_ref::<Device>(one).addr();
    Ref<ViewHeap>: heaps, one => std::ptr::from_ref::<ViewHeap>(one).addr();
    Ref<super::root::Signature>: signatures, one => std::ptr::from_ref::<super::root::Signature>(one).addr();
}

/// Lists closed with something held, what they held, and how often it was lent.
static WORK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(super) fn report(frame: u64, frames: f64) {
    super::spares::report(frame, frames.max(1.0));
    let [lists, held, lent] = std::array::from_fn(|i| WORK[i].swap(0, Relaxed) as f64 / frames.max(1.0));
    eprintln!(
        "oldwolf core2 held by lists per frame | frame={frame} on={} | lists={lists:.1} held={held:.0} lent={lent:.0}",
        u8::from(on()),
    );
}

fn on() -> bool {
    crate::live::on(crate::live::Id::ListHolds)
}

impl Default for Holds {
    /// For commands that are in no list: each has its own counts.
    fn default() -> Self {
        Self::with(false)
    }
}

impl Holds {
    /// For a list that begins. The switch counts from the next one on.
    pub(super) fn begin() -> Self {
        Self::with(on())
    }

    fn lend<P: Listed>(&self, one: &P) -> Held<P> {
        self.lent.set(self.lent.get() + 1);
        // SAFETY: `one` is in the list of what this one has, which goes where the
        // commands go and is freed with them.
        unsafe { Held::lent(one) }
    }

    pub(super) fn of<P: Listed>(&self, one: &P) -> Held<P> {
        if !self.on {
            return Held::own(one.clone());
        }
        let mut kept = P::kept(self).borrow_mut();
        if let Some(kept) = kept.find(one.key()) {
            return self.lend(kept);
        }
        self.lend(kept.add(one.clone()))
    }

    /// The same for one that has a count already.
    pub(super) fn take_in<P: Listed>(&self, one: P) -> Held<P> {
        if !self.on {
            return Held::own(one);
        }
        let mut kept = P::kept(self).borrow_mut();
        if let Some(kept) = kept.find(one.key()) {
            return self.lend(kept);
        }
        self.lend(kept.add(one))
    }

    /// The buffer a `Weak` names, if the list has it: then it lives.
    pub(super) fn known(&self, buffer: &Weak<Buffer>) -> Option<Held<Arc<Buffer>>> {
        if !self.on {
            return None;
        }
        // While there is a `Weak` nothing else can be made at its address.
        self.buffers.borrow_mut().find(buffer.as_ptr().addr()).map(|kept| self.lend(kept))
    }
}

/// The lock that keeps the title's memory mapped as it is, for a title thread
/// that records (`TITLE_LANES`): each has a line of its own to count itself in.
pub(super) fn title_memory_reading() -> std::sync::RwLockReadGuard<'static, ()> {
    use std::sync::atomic::AtomicUsize;
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    thread_local!(static MINE: usize = NEXT.fetch_add(1, Relaxed));
    let lane = if crate::live::on(crate::live::Id::TitleLanes) { MINE.with(|&mine| mine) } else { 0 };
    victory_hle::oldwolf_graphics::lock_title_memory_in(lane)
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Listed for Arc<u64> {
        fn key(&self) -> usize {
            Arc::as_ptr(self).addr()
        }

        fn kept(_: &Holds) -> &RefCell<Kept<Self>> {
            unreachable!("asked by hand")
        }
    }

    /// Nobody reads in any lane while something changes.
    #[test]
    fn held_lanes_all_wait_for_a_change() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        use victory_hle::oldwolf_graphics::{lock_title_memory_exclusive, lock_title_memory_in};
        static CHANGING: AtomicBool = AtomicBool::new(false);
        static READ: AtomicU64 = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for lane in 0..3 {
                scope.spawn(move || {
                    for round in 0..20_000 {
                        let _reading = lock_title_memory_in(lane * 7 + round % 2);
                        assert!(!CHANGING.load(SeqCst));
                        READ.fetch_add(1, Relaxed);
                    }
                });
            }
            scope.spawn(|| {
                for _ in 0..2_000 {
                    let _changing = lock_title_memory_exclusive();
                    CHANGING.store(true, SeqCst);
                    std::hint::spin_loop();
                    CHANGING.store(false, SeqCst);
                }
            });
        });
        assert_eq!(READ.load(Relaxed), 60_000);
    }

    /// Roots say the same with the buffer held by the list, which counts it once,
    /// and hear of it when it is dead.
    #[test]
    fn gpu_held_roots_say_what_counted_ones_say() {
        use crate::{direct::{bindless::{self, RootBuffers}, record_bench::{make_bench_device, make_buf}, root, descriptors::ViewsAccess}, spirv::lower::PushWord};
        use victory_shader::native::RootType;
        let device = make_bench_device();
        let all: Vec<_> = (0..3).map(|_| make_buf(&device, 4096)).collect();
        let at: Vec<u64> = all.iter().map(|buffer| unsafe {
            crate::direct::gpu_address((&**buffer as *const crate::direct::Resource).cast_mut().cast::<std::ffi::c_void>() as crate::com::This)
        }).collect();
        let mut bound = root::Bound::default();
        (0..3).for_each(|slot| bound.test_set_address(slot, at[slot] + 64 * slot as u64));
        let word = |index: u32, slot: u8| PushWord { index, root: RootType::Descriptor, slot, dword: index % 2, offset: 0 };
        let words: Vec<PushWord> = (0..6).map(|index| word(index, (index / 2) as u8)).collect();
        let views = ViewsAccess::new(&device.views, true);
        let ask = |holds: &Holds| {
            let mut push = [0u32; 6];
            let mut buffers = RootBuffers::default();
            bindless::resolve_push(
                &device, &views, &bound, [0, 0], "held", &words, 0, &mut push, &mut Vec::new(), &mut buffers, holds, false,
            )
            .expect("resolved");
            (push, buffers)
        };
        let mut holds = Holds::with(true);
        let (counted, plain) = (Holds::default(), ask(&Holds::default()));
        let lent: Vec<_> = (0..40).map(|round| ask(if round % 3 == 0 { &counted } else { &holds })).collect();
        assert!(lent.iter().all(|(push, buffers)| *push == plain.0 && buffers.writable_roots_live()));
        let list = holds.take();
        assert!(list.buffers.len() <= 3, "{} for three", list.buffers.len());
        assert!(holds.buffers.borrow().all.is_empty() && lent.iter().all(|(_, buffers)| buffers.writable_roots_live()));
        drop(lent);
        drop(list);
    }

    /// Whatever is asked in whatever order, the answer is the one asked for, and
    /// nothing is lost or let go of twice.
    #[test]
    fn held_by_the_list_finds_what_was_asked() {
        let all: Vec<Arc<u64>> = (0..300).map(Arc::new).collect();
        let mut kept = Kept::<Arc<u64>>::default();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut lent = Vec::new();
        for round in 0..20_000u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Most of them are the same few.
            let one = &all[(seed >> 20) as usize % if round % 8 == 0 { all.len() } else { 9 }];
            let found = match kept.find(one.key()) {
                Some(found) => found.clone(),
                None => kept.add(one.clone()).clone(),
            };
            assert!(Arc::ptr_eq(&found, one));
            if round % 50 == 0 {
                // SAFETY: `kept` lives to the end of the test.
                lent.push((unsafe { Held::lent(kept.find(one.key()).expect("just put there")) }, **one));
            }
        }
        assert!(lent.iter().all(|(held, is)| ***held == *is));
        let counts: usize = all.iter().map(|one| Arc::strong_count(one) - 1).sum();
        assert_eq!(counts, kept.all.len(), "the lent ones count for nothing");
        drop(lent);
        drop(kept);
        assert!(all.iter().all(|one| Arc::strong_count(one) == 1));
        let own = Held::own(all[0].clone());
        assert_eq!(Arc::strong_count(&all[0]), 2);
        drop(own);
        assert_eq!(Arc::strong_count(&all[0]), 1);
    }
}