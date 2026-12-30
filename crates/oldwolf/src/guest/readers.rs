//! Who on the card can read a page of a region (`PAGES_BY_READER`).
//!
//! The title maps other memory over pages that show something (`after_use`),
//! in the order of its queue. Such a bind waited for everything submitted: any
//! of it may read the pages as they were. The driver holds the next submits
//! until the card is through with all of it, and then the card starts from
//! nothing (run 1760: 7 to 9 ms for each bind that waits, and up to one of them
//! in every frame).
//!
//! Most of these pages are in the heaps of the title's streamed textures. No
//! shader reads those: the card samples images of ours, and only the copies
//! into them read the pages. They hold what they read ([`InUse`]) until the
//! card is past them. All others get their address from `span`, which marks the
//! memory it is about for good ([`Marks`]), or from `resolve`: how far a shader
//! reads from a root address nobody knows, so all from there to the end of the
//! region is marked.
//!
//! So a page without a mark that no copy holds is read by nobody, and other
//! memory can be there at once. In doubt it waits as before.
//!
//! In the game that found nothing (run 1761): the textures lie in one region with
//! buffers, and one look at a buffer marks all behind it. So `UNREAD_PAGES_BESIDE`
//! asks more closely:
//! - the exact bytes of every buffer the card was given are noted, by the page and
//!   for good ([`given`]);
//! - a root address says no length if no buffer of the title is known there: 16 MiB
//!   from it on count;
//! - ray tracing reads by addresses we never see. So a page counts as unread only
//!   if a live texture of the title lies there and no live buffer does.

use std::cell::RefCell;

use super::*;

/// A mark is about this much: 2 MiB.
const CHUNK_SHIFT: u32 = 21;

/// A page.
const PAGE_SHIFT: u32 = SPARSE_PAGE.trailing_zeros();
/// What a root address may be good for that names no buffer we know.
const NO_LENGTH: usize = 16 << 20;
/// Maximum byte range a D3D12 root CBV can read (4096 float4 constants).
const ROOT_CBV_MAX: usize = 65536;

/// Where in a region the card may read through an address handed out before.
#[derive(Default)]
pub(super) struct Marks<const SHIFT: u32 = CHUNK_SHIFT>(OnceLock<Box<[AtomicU64]>>);
/// The same page by page.
pub(super) type Pages = Marks<PAGE_SHIFT>;

/// Per-64 KiB-page lifetime stamps `(frame << 32) | work` for `UNREAD_PAGES_LIFETIME`.
///
/// Unlike [`Pages`], a page marked here expires once the GPU has completed all
/// work up to `work` AND (when `frame > 0`) all submits through `frame + 1`, so
/// pages reused later for streamed textures are no longer permanently pinned to
/// the main sparse-bind queue.
#[derive(Default)]
pub(super) struct Stamps(OnceLock<StampMap>);

/// The page value is the maximum of all stamps covering it. Keep one
/// additional maximum per 16 pages for updates covering the entire group.
/// Edges and short reads still update the individual pages. This reduces
/// a 16 MiB root read to 16-32 atomic probes without rounding its bounds.
const GROUP: usize = 16;

struct StampMap {
    pages: Box<[AtomicU64]>,
    groups: Box<[AtomicU64]>,
}

impl StampMap {
    fn new(count: usize) -> Self {
        let zeros = |n: usize| (0..n).map(|_| AtomicU64::new(0)).collect();
        Self { pages: zeros(count), groups: zeros(count / GROUP) }
    }

    #[inline]
    fn raise(slots: &[AtomicU64], stamp: u64) {
        for slot in slots {
            if slot.load(Ordering::Relaxed) < stamp {
                slot.fetch_max(stamp, Ordering::Release);
            }
        }
    }

    /// Half-open page indices. A region never changes size.
    #[inline]
    fn set(&self, first: usize, end: usize, stamp: u64, grouped: bool) {
        if end - first >= GROUP && grouped {
            let lo = first.div_ceil(GROUP);
            let hi = end / GROUP;
            Self::raise(&self.pages[first..lo * GROUP], stamp);
            Self::raise(&self.groups[lo..hi], stamp);
            Self::raise(&self.pages[hi * GROUP..end], stamp);
        } else {
            Self::raise(&self.pages[first..end], stamp);
        }
    }

    #[inline]
    fn get(&self, page: usize) -> Option<u64> {
        let page_slot = self.pages.get(page)?;
        let Some(group) = self.groups.get(page / GROUP) else {
            return Some(page_slot.load(Ordering::Acquire));
        };
        // Both maxima survive a live switch. Sample the page on either
        // side of the group read. A stable page gives the exact maximum
        // at that read, even if both kinds of writer are active. Values
        // never decrease, so there is no ABA. Test expiry only afterwards.
        let mut before = page_slot.load(Ordering::Acquire);
        loop {
            let whole = group.load(Ordering::Acquire);
            let after = page_slot.load(Ordering::Acquire);
            if before == after {
                return Some(whole.max(after));
            }
            before = after;
        }
    }
}

#[inline]
pub(super) fn pack_stamp(frame: u32, work: u64) -> u64 {
    (u64::from(frame) << 32) | (work.min(u64::from(u32::MAX)) & 0xFFFF_FFFF)
}

#[inline]
fn current_stamp() -> u64 {
    let frame = crate::copy_backing::frame_number().min(u64::from(u32::MAX)) as u32;
    let work = super::last_work_global().saturating_add(1);
    pack_stamp(frame, work)
}

impl Stamps {
    /// Stamps every 64 KiB page intersecting `[from, to)` within a region of
    /// `size` bytes. Fast-path returns on a single relaxed load when the page
    /// is already stamped for the current frame/work value.
    #[inline]
    pub(super) fn set(&self, size: usize, from: usize, to: usize, stamp: u64) {
        self.set_mode(size, from, to, stamp, crate::live::on(crate::live::Id::GroupPageStamps));
    }

    #[inline]
    fn set_mode(&self, size: usize, from: usize, to: usize, stamp: u64, grouped: bool) {
        let end = to.min(size);
        if from >= end || stamp == 0 {
            return;
        }
        let slots = self.0.get_or_init(|| StampMap::new(size.div_ceil(SPARSE_PAGE)));
        slots.set(from >> PAGE_SHIFT, end.div_ceil(SPARSE_PAGE), stamp, grouped);
    }

    /// Whether any 64 KiB page intersecting `[from, to)` may still be read by
    /// in-flight or currently-recording GPU work (`done`, `done_frame`).
    pub(super) fn any_after(&self, from: usize, to: usize, done: u64, done_frame: u32) -> bool {
        let Some(slots) = self.0.get() else { return false };
        let first = from >> PAGE_SHIFT;
        let last = (to.max(from + 1) - 1) >> PAGE_SHIFT;
        for page in first..=last {
            let Some(packed) = slots.get(page) else { return true };
            if packed == 0 {
                continue;
            }
            let stamp_frame = (packed >> 32) as u32;
            let stamp_work = packed & 0xFFFF_FFFF;
            if stamp_work > done {
                return true;
            }
            if stamp_frame != 0 && u64::from(done_frame) < u64::from(stamp_frame) + 2 {
                return true;
            }
        }
        false
    }
}

impl<const SHIFT: u32> Marks<SHIFT> {
    /// The words with the chunks of `[from, to)`, and those in each.
    fn words(from: usize, to: usize) -> impl Iterator<Item = (usize, u64)> {
        let first = from >> SHIFT;
        let last = (to.max(from + 1) - 1) >> SHIFT;
        (first / 64..=last / 64).map(move |word| {
            let low = first.max(word * 64) - word * 64;
            let high = last.min(word * 64 + 63) - word * 64;
            (word, (u64::MAX << low) & (u64::MAX >> (63 - high)))
        })
    }

    /// `[from, to)` of a region of `size` bytes is handed out.
    pub(super) fn set(&self, size: usize, from: usize, to: usize) {
        let chunks = size.div_ceil(1 << SHIFT);
        let bits = self.0.get_or_init(|| (0..chunks.div_ceil(64)).map(|_| AtomicU64::new(0)).collect());
        for (word, these) in Self::words(from, to.min(size)) {
            let Some(bits) = bits.get(word) else { return };
            // Nearly always there already: only looked at.
            if bits.load(Ordering::Acquire) & these != these {
                bits.fetch_or(these, Ordering::SeqCst);
            }
        }
    }

    fn any(&self, from: usize, to: usize) -> bool {
        self.0.get().is_some_and(|bits| {
            Self::words(from, to).any(|(word, these)| bits.get(word).is_none_or(|b| b.load(Ordering::SeqCst) & these != 0))
        })
    }
}

/// What the copies of textures hold: the region, from, to.
static HELD: Mutex<BTreeMap<u64, (usize, usize, usize)>> = Mutex::new(BTreeMap::new());

fn held() -> std::sync::MutexGuard<'static, BTreeMap<u64, (usize, usize, usize)>> {
    HELD.lock().unwrap_or_else(|p| p.into_inner())
}

/// Pages a copy reads or writes, as long as this lives: until the card is past
/// the copy, beside the buffers it needs.
#[derive(Debug)]
pub(crate) struct InUse(u64);

impl InUse {
    fn new(region: &Arc<Region>, from: usize, to: usize) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        held().insert(id, (Arc::as_ptr(region).addr(), from, to));
        Self(id)
    }
}

impl Drop for InUse {
    fn drop(&mut self) {
        held().remove(&self.0);
    }
}

thread_local! {
    static COPY: RefCell<Option<Vec<InUse>>> = const { RefCell::new(None) };
}

/// What `look` resolves is for a copy of a texture, or only looked for. Who
/// gives it to the card keeps what comes back with it.
pub(crate) fn for_a_copy<R>(look: impl FnOnce() -> R) -> (R, Vec<InUse>) {
    let before = COPY.replace(Some(Vec::new()));
    let found = look();
    (found, COPY.replace(before).unwrap_or_default())
}

/// `[from, to)` of `region` goes to somebody who gives it to the card.
pub(super) fn handed_out(region: &Arc<Region>, from: usize, to: usize) {
    handed_out_bounded(region, from, to, false);
}

/// Like [`handed_out`], but when `is_cbv` is true and the length is unknown
/// (`<= 4`), caps the marked range at the D3D12 root CBV hardware maximum
/// (`64 KiB`) instead of poisoning 16 MiB of neighbouring texture pages.
pub(super) fn handed_out_bounded(region: &Arc<Region>, from: usize, to: usize, is_cbv: bool) {
    let copy = COPY.with_borrow_mut(|copy| {
        copy.as_mut().map(|holds| holds.push(InUse::new(region, from, to))).is_some()
    });
    if copy {
        return;
    }
    let known_len = to - from > 4 || is_cbv;
    let to_known = if to - from > 4 {
        to
    } else if is_cbv {
        (from + ROOT_CBV_MAX).min(region.end)
    } else {
        NO_LENGTHS.fetch_add(1, Ordering::Relaxed);
        (from + NO_LENGTH).min(region.end)
    };
    given_marked(region, from, to_known, known_len);
    let size = region.end - region.base;
    if size >= 1 << 30 && !region.marks.any(size - 1, size) {
        // The heaps of streamed textures are the large ones.
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 40 {
            eprintln!(
                "oldwolf region read by address | region={:#x}..{:#x} from={from:#x} bytes={:#x}",
                region.base, region.end, to - from,
            );
        }
    }
    region.marks.set(size, from - region.base, size);
}

/// Root addresses without a length, since the start.
pub(crate) static NO_LENGTHS: AtomicU64 = AtomicU64::new(0);

/// The card gets `[from, to)` of `region`, and may read it from now on.
#[inline]
pub(super) fn given(region: &Region, from: usize, to: usize) {
    given_marked(region, from, to, true);
}

#[inline]
fn given_marked(region: &Region, from: usize, to: usize, known_len: bool) {
    let size = region.end - region.base;
    let rel_from = from - region.base;
    let rel_to = to.min(region.end) - region.base;
    let stamp = current_stamp();
    region.given.set(size, rel_from, rel_to);
    region.given_stamps.set(size, rel_from, rel_to, stamp);
    if known_len {
        region.given_known_stamps.set(size, rel_from, rel_to, stamp);
    }
}

/// A live title buffer at `[start, end)` was just removed. Stamp its pages so
/// any in-flight batch still reading it via a persistent descriptor finishes
/// before those pages can be considered unread under `UNREAD_PAGES_LIFETIME`.
pub(crate) fn buffer_removed(start: usize, end: usize) {
    if !super::enabled() || start >= end {
        return;
    }
    super::with_snapshot(|snap| {
        let Some(region) = super::region_of(&snap.regions, start, end) else { return };
        let size = region.end - region.base;
        let rel_from = start - region.base;
        let rel_to = end.min(region.end) - region.base;
        let stamp = current_stamp();
        region.given_stamps.set(size, rel_from, rel_to, stamp);
        region.given_known_stamps.set(size, rel_from, rel_to, stamp);
    });
}

/// What pages are for that get other memory while work runs which was submitted
/// before: nobody reads them; the card was given an address there, a copy of a
/// texture reads them, a buffer of the title lies there, no texture does, the
/// card owns them.
pub(crate) const FOR: [&str; 6] = ["nobody", "an_address", "a_copy", "a_buffer", "no_texture", "card_owns"];
/// Such pages since the start by [`FOR`], then binds of the main queue that are
/// there for nothing but unread pages.
pub(crate) static UNREAD: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Who reads the page `[from, to)`: a place in [`FOR`]. `lies`: what of the title's is there.
fn who(
    region: &Arc<Region>,
    from: usize,
    to: usize,
    done: u64,
    done_frame: u32,
    lifetime: bool,
    lies: impl Fn(u64, u64) -> Lies,
) -> usize {
    let address_live = if lifetime {
        region.given_stamps.any_after(from - region.base, to - region.base, done, done_frame)
    } else {
        region.given.any(from - region.base, to - region.base)
    };
    if address_live {
        return 1;
    }
    let this = Arc::as_ptr(region).addr();
    if held().values().any(|&(region, a, b)| region == this && a < to && from < b) {
        return 2;
    }
    if hot::has_slot(region, from, to) {
        return 5;
    }
    match lies(from as u64, to as u64) {
        Lies::Textures => 0,
        Lies::Buffer => 3,
        Lies::Unknown => 4,
    }
}

pub(crate) use crate::direct::Lies;

fn lies(from: u64, to: u64) -> Lies {
    #[cfg(test)]
    if let Some(from_test) = tests::LIES.with(|l| l.get()) {
        return from_test(from, to);
    }
    crate::direct::lies_at(from, to)
}

/// The pages of `[from, to)`, one by one.
fn pages(from: usize, to: usize) -> impl Iterator<Item = (usize, usize)> {
    let next = |at: usize| (at / SPARSE_PAGE + 1) * SPARSE_PAGE;
    std::iter::successors((from < to).then(|| (from, next(from).min(to))), move |&(_, at)| {
        (at < to).then(|| (at, next(at).min(to)))
    })
}

/// Whether nobody on the card reads any page of `[from, to)`.
pub(super) fn all_unread(region: &Arc<Region>, from: usize, to: usize, done: u64, done_frame: u32) -> bool {
    let lifetime = crate::live::on(crate::live::Id::UnreadPagesLifetime);
    pages(from, to).all(|(a, b)| who(region, a, b, done, done_frame, lifetime, lies) == 0)
}

/// The pages of `parts` that nobody on the card reads, side by side ones as one.
pub(super) fn unread(region: &Arc<Region>, parts: &[(usize, usize)], done: u64, done_frame: u32) -> Vec<(usize, usize)> {
    let lifetime = crate::live::on(crate::live::Id::UnreadPagesLifetime);
    let mut found: Vec<(usize, usize)> = Vec::new();
    for (from, to) in parts.iter().flat_map(|&(from, to)| pages(from, to)) {
        let who = who(region, from, to, done, done_frame, lifetime, lies);
        UNREAD[who].fetch_add(1, Ordering::Relaxed);
        if who != 0 {
            continue;
        }
        match found.last_mut().filter(|last| last.1 == from) {
            Some(last) => last.1 = to,
            None => found.push((from, to)),
        }
    }
    found
}

/// Classifies each 64 KiB page of an unordered remap `[from, to)` while
/// `last > done`: returns `[nobody, only_16m_stamp, real_reader]`.
/// - `real_reader`: live known-length address stamp, active texture copy,
///   VRAM hot slot, live buffer, or unknown non-texture residency.
/// - `only_16m_stamp`: live texture page touched only by a `NO_LENGTH` 16 MiB
///   root-address stamp (no known-length reader).
/// - `nobody`: live texture page with no active reader stamp at all.
pub(super) fn classify_unordered(region: &Arc<Region>, from: usize, to: usize, done: u64, done_frame: u32) -> [u64; 3] {
    let this = Arc::as_ptr(region).addr();
    let held_guard = held();
    let mut out = [0u64; 3];
    for (a, b) in pages(from, to) {
        let rel_a = a - region.base;
        let rel_b = b - region.base;
        let real_known = region.given_known_stamps.any_after(rel_a, rel_b, done, done_frame);
        let copy_held = held_guard.values().any(|&(r, x, y)| r == this && x < b && a < y);
        let has_hot = hot::has_slot(region, a, b);
        let what = lies(a as u64, b as u64);
        if real_known || copy_held || has_hot || !matches!(what, Lies::Textures) {
            out[2] += 1;
        } else if region.given_stamps.any_after(rel_a, rel_b, done, done_frame) {
            out[1] += 1;
        } else {
            out[0] += 1;
        }
    }
    out
}

/// Since the start, pieces of pages that get other memory: nobody reads them,
/// a copy does, a shader may.
pub(crate) static READ_BY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether work of the card can still read `[from, to)` as it is.
pub(super) fn may_read(region: &Arc<Region>, from: usize, to: usize) -> bool {
    let who = if region.marks.any(from - region.base, to - region.base) {
        2
    } else {
        let this = Arc::as_ptr(region).addr();
        usize::from(held().values().any(|&(region, a, b)| region == this && a < to && from < b))
    };
    READ_BY[who].fetch_add(1, Ordering::Relaxed);
    who != 0
}

#[cfg(test)]
#[path = "stamp_tests.rs"]
mod stamp_tests;

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    thread_local! {
        /// What lies where, for a test.
        pub(in super::super) static LIES: std::cell::Cell<Option<fn(u64, u64) -> Lies>> = const { std::cell::Cell::new(None) };
    }

    /// A page is unread only with a texture and no buffer there, no address given
    /// out for any byte of it, and no copy under way.
    #[test]
    fn a_page_is_unread_only_if_nothing_speaks_against_it() {
        const P: usize = SPARSE_PAGE;
        let _serial = super::super::tests::SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        let region = after_use::tests::region();
        // Textures at 0..40, a buffer at 20..22, nothing behind 40.
        LIES.set(Some(|from, to| match (from / P as u64, (to - 1) / P as u64) {
            (a, b) if a < 22 && b >= 20 => Lies::Buffer,
            (a, _) if a < 40 => Lies::Textures,
            _ => Lies::Unknown,
        }));
        let all = |parts: &[(usize, usize)]| unread(&region, &parts.iter().map(|&(a, b)| (a * P, b * P)).collect::<Vec<_>>(), 0, 0)
            .iter().map(|&(a, b)| (a / P, b / P)).collect::<Vec<_>>();
        assert_eq!(all(&[(0, 10), (18, 45)]), [(0, 10), (18, 20), (22, 40)]);
        assert!(all_unread(&region, 0, 20 * P, 0, 0) && !all_unread(&region, 0, 21 * P, 0, 0) && !all_unread(&region, 39 * P, 41 * P, 0, 0));
        // The last byte of page 3 and the first of page 4, and nothing around them.
        given(&region, 4 * P - 1, 4 * P + 1);
        assert_eq!(all(&[(0, 10)]), [(0, 3), (5, 10)]);
        let ((), copy) = for_a_copy(|| handed_out(&region, 6 * P + 100, 6 * P + 200));
        assert_eq!(all(&[(0, 10)]), [(0, 3), (5, 6), (7, 10)]);
        drop(copy);
        assert_eq!(all(&[(0, 10)]), [(0, 3), (5, 10)], "a copy leaves no mark");
        // By an address with a length: that much. Without one: far.
        handed_out(&region, 30 * P, 31 * P + 1);
        assert_eq!(all(&[(22, 40)]), [(22, 30), (32, 40)]);
        handed_out(&region, 36 * P + 8, 36 * P + 12);
        assert_eq!(all(&[(22, 40)]), [(22, 30), (32, 36)]);
        assert_eq!(all(&[]), []);
        LIES.set(None);
    }

    /// What noting a buffer costs a recorder, which does it for each descriptor.
    #[test]
    #[ignore = "a speed"]
    fn noting_speed() {
        let region = after_use::tests::region();
        let (count, size) = (4_000_000usize, region.end - region.base);
        let begin = std::time::Instant::now();
        for n in 0..count {
            let at = n.wrapping_mul(0x9E37_79B9) % (size - 4096);
            given(std::hint::black_box(&region), at, at + 256);
        }
        println!("given: {:.2} ns each", begin.elapsed().as_nanos() as f64 / count as f64);
    }

    /// A mark is about every chunk it touches and no other, wherever the words
    /// of the list begin.
    #[test]
    fn marks_are_about_the_chunks_they_touch() {
        const CHUNK: usize = 1 << CHUNK_SHIFT;
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut random = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) as usize % n
        };
        for _ in 0..200 {
            let chunks = 1 + random(300);
            let size = chunks * CHUNK - random(2) * (CHUNK / 2);
            let marks = Marks::<CHUNK_SHIFT>::default();
            assert!(!marks.any(0, size));
            let mut plain = vec![false; chunks];
            for _ in 0..random(6) {
                let from = random(size);
                let most = [1, CHUNK, 70 * CHUNK][random(3)];
                let to = (from + 1 + random(most)).min(size);
                marks.set(size, from, to);
                plain[from / CHUNK..=(to - 1) / CHUNK].fill(true);
            }
            for _ in 0..40 {
                let from = random(size);
                let to = (from + 1 + random(3 * CHUNK)).min(size);
                let any = plain[from / CHUNK..=(to - 1) / CHUNK].contains(&true);
                assert_eq!(marks.any(from, to), any, "{from:#x}..{to:#x} of {size:#x}");
            }
        }
    }

    /// Who asks for a copy holds the pages while it lives and marks nothing;
    /// anybody else marks them for good.
    #[test]
    fn a_copy_holds_its_pages_and_a_shader_marks_them() {
        const P: usize = SPARSE_PAGE;
        let _serial = super::super::tests::SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        let region = after_use::tests::region();
        let other = after_use::tests::region();
        let ((), copy) = for_a_copy(|| handed_out(&region, 3 * P, 5 * P));
        assert!(may_read(&region, 4 * P, 9 * P) && may_read(&region, 0, 4 * P));
        assert!(!may_read(&region, 5 * P, 9 * P) && !may_read(&region, 0, 3 * P) && !may_read(&other, 0, 64 * P));
        let ((), second) = for_a_copy(|| handed_out(&region, 4 * P, 5 * P));
        drop(copy);
        assert!(!may_read(&region, 3 * P, 4 * P) && may_read(&region, 4 * P, 5 * P), "the other one has it still");
        drop(second);
        assert!(!may_read(&region, 0, 64 * P));
        // One inside the other: each has its own.
        let ((_, inner), outer) = for_a_copy(|| {
            handed_out(&region, 0, P);
            for_a_copy(|| handed_out(&region, P, 2 * P))
        });
        assert_eq!((inner.len(), outer.len()), (1, 1));
        drop((inner, outer));
        handed_out(&region, 40 * P, 41 * P);
        assert!(may_read(&region, 32 * P, 33 * P), "2 MiB around it");
        assert!(may_read(&region, 63 * P, 64 * P), "all behind it");
        assert!(!may_read(&region, 0, 32 * P) && !may_read(&other, 0, 64 * P));
    }

    /// Lifetime stamps block pages until both GPU work and the 2-frame recorder
    /// margin complete, and root CBVs with unknown length only mark 64 KiB.
    #[test]
    fn lifetime_stamps_expire_and_root_cbv_stays_bounded() {
        const P: usize = SPARSE_PAGE;
        let _serial = super::super::tests::SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        let prev = crate::live::int(crate::live::Id::UnreadPagesLifetime);
        crate::live::set_for_test(crate::live::Id::UnreadPagesLifetime, 1);
        let region = after_use::tests::region();
        LIES.set(Some(|from, _| if from < (40 * P) as u64 { Lies::Textures } else { Lies::Unknown }));

        // 1. Work-only stamp (frame = 0): active until done >= work.
        region.given_stamps.set(region.end - region.base, 2 * P, 4 * P, pack_stamp(0, 10));
        assert!(!all_unread(&region, 2 * P, 4 * P, 9, 0), "still in flight at done=9");
        assert!(all_unread(&region, 2 * P, 4 * P, 10, 0), "expired at done=10");

        // 2. Frame + work stamp: requires both done >= work AND done_frame >= frame + 2.
        region.given_stamps.set(region.end - region.base, 5 * P, 6 * P, pack_stamp(100, 50));
        assert!(!all_unread(&region, 5 * P, 6 * P, 49, 105), "work not done");
        assert!(!all_unread(&region, 5 * P, 6 * P, 60, 100), "same frame not expired");
        assert!(!all_unread(&region, 5 * P, 6 * P, 60, 101), "frame+1 still guarded");
        assert!(all_unread(&region, 5 * P, 6 * P, 50, 102), "expired at frame+2 & done>=work");

        // 3. Root CBV with len=4 marks only 64 KiB (at most 2 pages when unaligned), not 16 MiB.
        let before_no_len = NO_LENGTHS.load(Ordering::Relaxed);
        handed_out_bounded(&region, 10 * P, 10 * P + 4, true);
        assert_eq!(NO_LENGTHS.load(Ordering::Relaxed), before_no_len, "root CBV does not count as no-length");
        assert!(!all_unread(&region, 10 * P, 11 * P, 0, 0), "CBV page marked");
        assert!(all_unread(&region, 11 * P, 20 * P, 0, 0), "neighbouring texture pages stay unread");

        LIES.set(None);
        crate::live::set_for_test(crate::live::Id::UnreadPagesLifetime, prev);
    }

    /// `classify_unordered` distinguishes real known-length readers (buffers,
    /// root CBVs, active copies, non-texture pages) from `NO_LENGTH` 16 MiB root
    /// stamps and genuinely unread (`nobody`) pages.
    #[test]
    fn classify_unordered_distinguishes_real_reader_16m_and_nobody() {
        const P: usize = SPARSE_PAGE;
        let _serial = super::super::tests::SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        let region = after_use::tests::region();
        // Pages 0..40 are live textures, 40..44 live buffer, 44..64 unknown.
        LIES.set(Some(|from, _| match from / P as u64 {
            0..40 => Lies::Textures,
            40..44 => Lies::Buffer,
            _ => Lies::Unknown,
        }));
        // Unstamped texture pages -> nobody
        assert_eq!(classify_unordered(&region, 0, 4 * P, 0, 0), [4, 0, 0]);
        // Known-length read on pages 4..6 -> real_reader
        handed_out_bounded(&region, 4 * P, 6 * P, false);
        assert_eq!(classify_unordered(&region, 4 * P, 6 * P, 0, 0), [0, 0, 2]);
        // Root CBV (len=4, is_cbv=true) on page 8 -> real_reader
        handed_out_bounded(&region, 8 * P, 8 * P + 4, true);
        assert_eq!(classify_unordered(&region, 8 * P, 9 * P, 0, 0), [0, 0, 1]);
        // Active texture copy on page 10 -> real_reader (and clears on drop)
        let ((), copy) = for_a_copy(|| handed_out(&region, 10 * P, 11 * P));
        assert_eq!(classify_unordered(&region, 10 * P, 11 * P, 0, 0), [0, 0, 1]);
        drop(copy);
        assert_eq!(classify_unordered(&region, 10 * P, 11 * P, 0, 0), [1, 0, 0]);
        // Unknown-length root SRV (len=4, is_cbv=false) at page 20 blasts 16 MiB (20..64)
        // in given_stamps ONLY (not given_known_stamps):
        //   - texture pages 20..30 -> only_16m_stamp
        //   - buffer pages 40..44 -> real_reader
        //   - unknown pages 44..46 -> real_reader
        handed_out_bounded(&region, 20 * P, 20 * P + 4, false);
        assert_eq!(classify_unordered(&region, 20 * P, 30 * P, 0, 0), [0, 10, 0]);
        assert_eq!(classify_unordered(&region, 40 * P, 46 * P, 0, 0), [0, 0, 6]);
        // Mixed range [0..6) = 4 nobody + 2 real_reader
        assert_eq!(classify_unordered(&region, 0, 6 * P, 0, 0), [4, 0, 2]);
        LIES.set(None);
    }
}
