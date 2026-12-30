//! Real, shader-visible console descriptor slots. A page belongs to one list
//! until that recorded list retires. Only page acquisition touches the bitmap.
//! The descriptor registry owns the backing allocation for the device lifetime.

use std::{
    cell::UnsafeCell,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering::*},
    },
};

const PAGE: usize = 128;
/// Heavy city scenes want about three times the 1 << 17 of before: up to 70 %
/// of their draws found no page and took the slow way (runs 1827 to 1835).
pub(super) const SLOTS: u32 = 3 << 17;
/// The title's one visible view heap.
const TITLE_VIEWS: u32 = 1_245_184;
// Both fit the set as it is, with room for some small heaps.
const _: () = assert!(TITLE_VIEWS + SLOTS + 16_384 <= super::bindless::CANONICAL_VIEWS);
const WORDS: usize = SLOTS as usize / (PAGE * 64);
const _: () = assert!(WORDS * PAGE * 64 == SLOTS as usize);

#[repr(C, align(32))]
struct Slot(UnsafeCell<[u32; 8]>);

pub(super) struct Pool {
    slots: Box<[Slot]>,
    used: [AtomicU64; WORDS],
    next: AtomicUsize,
}

// SAFETY: Only one list may write a leased page, before publishing commands.
// Existing descriptor readers see immutable slots until the list retires.
unsafe impl Sync for Pool {}

impl Pool {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            slots: (0..SLOTS).map(|_| Slot(UnsafeCell::new([0; 8]))).collect(),
            used: std::array::from_fn(|_| AtomicU64::new(0)),
            next: AtomicUsize::new(0),
        })
    }
    fn start(&self) -> u64 {
        self.slots.as_ptr().addr() as u64
    }

    pub(super) fn register(
        device: &super::Device,
        views: &mut super::descriptors::Tables,
    ) -> Option<Arc<Self>> {
        if let Some(pool) = &views.draw_tables {
            return Some(pool.clone());
        }
        let pool = Self::new();
        let desc = super::ViewHeapDesc {
            kind: 0,
            count: SLOTS,
            flags: 1,
            nodes: 0,
        };
        if !views.register(device, pool.start(), desc) {
            return None;
        }
        if views.global(pool.start()).is_none() {
            views.unregister(pool.start());
            return None;
        }
        views.draw_tables = Some(pool.clone());
        Some(pool)
    }

    fn acquire(self: &Arc<Self>, count: usize) -> Option<Lease> {
        let pages = count.div_ceil(PAGE);
        if !(1..=8).contains(&pages) {
            return None;
        }
        let cursor = self.next.fetch_add(1, Relaxed);
        for i in 0..WORDS {
            let word = (cursor + i) % WORDS;
            let used = &self.used[word];
            let mut bits = used.load(Relaxed);
            loop {
                let mut free = !bits;
                for shift in 1..pages {
                    free &= (!bits) >> shift;
                }
                if free == 0 {
                    break;
                }
                let bit = free.trailing_zeros() as usize;
                let mask = ((1u64 << pages) - 1) << bit;
                match used.compare_exchange_weak(bits, bits | mask, Acquire, Relaxed) {
                    Err(new) => bits = new,
                    Ok(_) => {
                        return Some(Lease {
                            pool: self.clone(),
                            word,
                            mask,
                            next: (64 * word + bit) * PAGE,
                            left: pages * PAGE,
                        });
                    }
                }
            }
        }
        None
    }
}

struct Lease {
    pool: Arc<Pool>,
    word: usize,
    mask: u64,
    next: usize,
    left: usize,
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.pool.used[self.word].fetch_and(!self.mask, Release);
    }
}

#[derive(Default)]
pub(super) struct Pages(Vec<Lease>);

impl Pages {
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }
    pub(super) fn take(&mut self, pool: &Arc<Pool>, count: usize) -> Option<u64> {
        if count == 0 {
            return None;
        }
        if self
            .0
            .last()
            .is_none_or(|p| p.left < count || !Arc::ptr_eq(pool, &p.pool))
        {
            self.0.push(pool.acquire(count)?);
        }
        let lease = self.0.last_mut()?;
        let start = pool.slots[lease.next].0.get().addr() as u64;
        lease.next += count;
        lease.left -= count;
        Some(start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_draw_pages_stay_disjoint_until_retirement() {
        let pool = Pool::new();
        let mut a = Pages::default();
        let mut b = Pages::default();
        let first = a.take(&pool, 130).unwrap();
        assert_eq!(a.take(&pool, 1), Some(first + 130 * 32));
        unsafe {
            (first as *mut u64).write(0x1234);
        }
        let mut pages = 0;
        while let Some(at) = b.take(&pool, PAGE) {
            assert!(at < first || at >= first + 2 * PAGE as u64 * 32);
            pages += 1;
        }
        assert_eq!(pages, SLOTS as usize / PAGE - 2);
        assert_eq!(unsafe { (first as *const u64).read() }, 0x1234);
        a.clear();
        assert_eq!(b.take(&pool, 130), Some(first));
        assert!(b.take(&pool, 1025).is_none());
    }
}
