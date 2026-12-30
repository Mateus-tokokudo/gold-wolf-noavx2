//! Per-copy upload history indexed by Windows write epochs.
use super::*;

use std::sync::atomic::Ordering::Acquire;

const ALL_PAGES: u16 = u16::MAX;
static HISTORY_BLOCKS: AtomicU64 = AtomicU64::new(0);
static DEDUP_SAVED_BYTES: AtomicU64 = AtomicU64::new(0);

fn fallback_hash_dedup() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_FALLBACK_HASH_DEDUP").is_none_or(|v| v != "0"))
}

pub(super) fn take_dedup_saved_bytes() -> u64 {
    DEDUP_SAVED_BYTES.swap(0, Relaxed)
}

pub(super) fn history_blocks() -> u64 {
    HISTORY_BLOCKS.load(Relaxed)
}

#[derive(Default)]
pub(super) struct History {
    blocks: BTreeMap<u64, Block>,
}

impl Drop for History {
    fn drop(&mut self) {
        if crate::image_memory::shared_budget() {
            HISTORY_BLOCKS.fetch_sub(self.blocks.len() as u64, Relaxed);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct PageHash([u64; 2]);

#[inline]
fn fast_page_hash(bytes: &[u8]) -> PageHash {
    const K0: u64 = 0xa076_1d64_78bd_642f;
    const K1: u64 = 0xe703_7ed1_a0b4_28db;
    const K2: u64 = 0x8ebc_6af0_9c88_c6e3;
    const K3: u64 = 0x5899_65cc_7537_4cc3;
    #[inline(always)]
    fn mix(a: u64, b: u64) -> u64 {
        let p = u128::from(a).wrapping_mul(u128::from(b));
        (p as u64) ^ ((p >> 64) as u64)
    }
    let mut s0 = K0 ^ (bytes.len() as u64);
    let mut s1 = K1 ^ (bytes.len() as u64).rotate_left(32);
    let mut chunks = bytes.chunks_exact(32);
    for c in chunks.by_ref() {
        let w0 = u64::from_le_bytes(c[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(c[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(c[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(c[24..32].try_into().unwrap());
        s0 = mix(s0 ^ w0, K2 ^ w1);
        s1 = mix(s1 ^ w2, K3 ^ w3);
    }
    let rem = chunks.remainder();
    let mut tail = rem.chunks_exact(8);
    for c in tail.by_ref() {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        s0 = mix(s0 ^ w, K2);
        s1 = mix(s1 ^ w.rotate_left(29), K3);
    }
    let left = tail.remainder();
    if !left.is_empty() {
        let mut buf = [0u8; 8];
        buf[..left.len()].copy_from_slice(left);
        let w = u64::from_le_bytes(buf);
        s0 = mix(s0 ^ w, K0);
        s1 = mix(s1 ^ (left.len() as u64), K1);
    }
    PageHash([mix(s0, s1 ^ K0), mix(s1, s0 ^ K1)])
}

struct Block {
    group: Option<&'static write_watch::Group>,
    private_tracking_epoch: u64,
    observed: u64,
    stale: u16,
    completed: [u64; write_watch::PAGES],
    fallback_hashes: Option<Box<[Option<PageHash>; write_watch::PAGES]>>,
}

impl Block {
    fn new(base: u64, aligned: bool) -> Self {
        if crate::image_memory::shared_budget() {
            HISTORY_BLOCKS.fetch_add(1, Relaxed);
        }
        Self {
            private_tracking_epoch: write_watch::private_tracking_epoch(),
            group: aligned.then(|| write_watch::watch(base)).flatten(),
            observed: 0,
            stale: ALL_PAGES,
            completed: [0; write_watch::PAGES],
            fallback_hashes: None,
        }
    }

    fn refresh_tracking(&mut self, base: u64) {
        if self.group.is_some_and(write_watch::Group::is_complete) {
            return;
        }
        let epoch = write_watch::private_tracking_epoch();
        if self.private_tracking_epoch == epoch {
            return;
        }
        self.private_tracking_epoch = epoch;
        if let Some(group) = write_watch::watch(base).filter(|group| group.is_complete()) {
            self.group = Some(group);
            self.observed = 0;
            self.stale = ALL_PAGES;
            self.completed.fill(0);
            self.fallback_hashes = None;
        }
    }

    fn dirty(&mut self, wanted: u16) -> u16 {
        let Some(group) = self.group else {
            return wanted;
        };
        let revision = group.revision.load(Acquire);
        if revision != self.observed {
            // Record the revision before reading page epochs. A concurrent
            // change will invalidate this result on the next submission.
            self.observed = revision;
            self.stale = 0;
            for (page, (completed, current)) in
                self.completed.iter().zip(&group.versions).enumerate()
            {
                if *completed != current.load(Acquire) {
                    self.stale |= 1 << page;
                }
            }
        }
        wanted & self.stale
    }
}

pub(super) struct Upload {
    block: u64,
    group: Option<&'static write_watch::Group>,
    mask: u16,
    epochs: [u64; write_watch::PAGES],
    fallback_hashes: Vec<(u8, PageHash)>,
}

pub(super) fn completed(entry: &Entry, uploads: &[Upload]) {
    let mut history = entry.history.lock().unwrap_or_else(|e| e.into_inner());
    let refresh_tracking = crate::guest::root_host::compact_private_imports();
    for upload in uploads {
        let block = history
            .blocks
            .get_mut(&upload.block)
            .expect("prepared copy block");
        let same_group = std::ptr::eq(
            upload.group.map_or(std::ptr::null(), std::ptr::from_ref),
            block.group.map_or(std::ptr::null(), std::ptr::from_ref),
        );
        let mut tracked = upload.mask;
        while tracked != 0 {
            let page = tracked.trailing_zeros() as usize;
            tracked &= tracked - 1;
            if same_group {
                block.completed[page] = upload.epochs[page];
            }
            if refresh_tracking && let Some(hashes) = block.fallback_hashes.as_mut() {
                hashes[page] = None;
            }
        }
        if !upload.fallback_hashes.is_empty() {
            let hashes = block
                .fallback_hashes
                .get_or_insert_with(|| Box::new([None; write_watch::PAGES]));
            for &(page, hash) in &upload.fallback_hashes {
                hashes[usize::from(page)] = Some(hash);
            }
        }
        // Force one epoch refresh after completion. In particular, do not
        // clear a dirty bit if a title write raced the snapshot.
        block.observed = 0;
    }
}

/// Whether `upload` would copy guest bytes into any page of `ranges`
/// (copy-relative) if the batch were prepared now. Conservative: a page that
/// the fallback hash might still skip counts as uploaded.
pub(super) fn would_upload(entry: &Entry, ranges: &[Range<u64>]) -> bool {
    let aligned = entry.base.is_multiple_of(PAGE);
    let origin = if aligned { entry.base / WINDOW * WINDOW } else { entry.base };
    let bias = entry.base - origin;
    let compact_imports = aligned && crate::guest::root_host::compact_private_imports();
    let mut history = entry.history.lock().unwrap_or_else(|e| e.into_inner());
    for range in ranges {
        let start = range.start + bias;
        let end = range.end + bias;
        for index in start / WINDOW..end.div_ceil(WINDOW) {
            let at = index * WINDOW;
            let first = (start.max(at) - at) / PAGE;
            let stop = (end.min(at + WINDOW) - at).div_ceil(PAGE);
            let wanted = (((1u32 << stop) - 1) ^ ((1u32 << first) - 1)) as u16;
            let base = origin + at;
            let Some(block) = history.blocks.get_mut(&base) else {
                return true;
            };
            if compact_imports {
                block.refresh_tracking(base);
            }
            let dirty = if compact_imports && block.group.is_some_and(|group| !group.is_complete()) {
                wanted
            } else {
                block.dirty(wanted)
            };
            if dirty != 0 {
                return true;
            }
        }
    }
    false
}

fn invalidate_fallback_hashes(entry: &Entry, ranges: &[Range<u64>]) {
    if ranges.is_empty() {
        return;
    }
    let aligned = entry.base.is_multiple_of(PAGE);
    let origin = if aligned {
        entry.base / WINDOW * WINDOW
    } else {
        entry.base
    };
    let bias = entry.base - origin;
    let mut history = entry.history.lock().unwrap_or_else(|e| e.into_inner());
    for range in ranges {
        let start = range.start + bias;
        let end = range.end + bias;
        for index in start / WINDOW..end.div_ceil(WINDOW) {
            let at = index * WINDOW;
            let Some(block) = history.blocks.get_mut(&(origin + at)) else {
                continue;
            };
            let Some(hashes) = block.fallback_hashes.as_mut() else {
                continue;
            };
            let first = ((start.max(at) - at) / PAGE) as usize;
            let stop = ((end.min(at + WINDOW) - at).div_ceil(PAGE) as usize).min(write_watch::PAGES);
            for slot in &mut hashes[first..stop] {
                *slot = None;
            }
        }
    }
}

fn read_guest(entry: &Entry, address: u64, bytes: &mut [u8]) -> Result<()> {
    if !entry.sparse {
        return read(address, bytes);
    }
    let mut offset = 0;
    while offset < bytes.len() {
        let at = address + offset as u64;
        let count = (PAGE - at % PAGE).min((bytes.len() - offset) as u64) as usize;
        let part = &mut bytes[offset..offset + count];
        if let Err(error) = read(at, part) {
            if guest::classify_guest_range(at, count as u64) != GuestRangeKind::Unmapped {
                return Err(error);
            }
            part.fill(0);
        }
        offset += count;
    }
    Ok(())
}

fn fill_upload_bytes(
    output: &mut [u8],
    first_page: u64,
    snapshot_pages: u16,
    snapshot: &[u8],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<()>,
) -> Result<()> {
    let mut offset = 0;
    while offset < output.len() {
        let page = first_page + offset as u64 / PAGE;
        let remaining = snapshot_pages >> page;
        let from_snapshot = remaining & 1 != 0;
        let pages = if from_snapshot { remaining.trailing_ones() } else { remaining.trailing_zeros() };
        let end = (offset + pages as usize * PAGE as usize).min(output.len());
        let bytes = &mut output[offset..end];
        if from_snapshot {
            let begin = (page * PAGE) as usize;
            bytes.copy_from_slice(&snapshot[begin..begin + bytes.len()]);
        } else {
            read(offset as u64, bytes)?;
        }
        offset = end;
    }
    Ok(())
}

fn remember_fallback_upload(
    hashes: &mut Vec<(u8, PageHash)>,
    writes: &[Range<u64>],
    page: u8,
    span: Range<u64>,
    hash: PageHash,
) {
    // The upload precedes the main command buffer. Any later GPU write to
    // this page makes its original snapshot invalid as a backing hash.
    let next = writes.partition_point(|write| write.end <= span.start);
    if writes.get(next).is_none_or(|write| span.end <= write.start) {
        hashes.push((page, hash));
    }
}

fn upload(
    entry: &Arc<Entry>,
    buffer: &Buffer,
    ranges: &[Range<u64>],
    writes: &[Range<u64>],
    gpu: &Arc<Gpu>,
    cmd: vk::CommandBuffer,
    prepared: &mut Prepared,
) -> Result<()> {
    let _time = timing::measure(timing::Phase::Uploads);
    let aligned = entry.base.is_multiple_of(PAGE);
    // Buffer offsets describe whole pages for the normal aligned case. The
    // rare unaligned sparse copy uses buffer-relative pages conservatively.
    let origin = if aligned {
        entry.base / WINDOW * WINDOW
    } else {
        entry.base
    };
    let bias = entry.base - origin;
    let mut history = entry.history.lock().unwrap_or_else(|e| e.into_inner());
    let mut group_uploads = Vec::new();
    let mut copies = Vec::new();
    let mut source = vk::Buffer::null();
    let mapping = (fast_sync() && entry.host_mapped()).then(|| buffer.mapping()).flatten();
    let compact_imports = aligned && crate::guest::root_host::compact_private_imports();
    let dedup_fallback = fallback_hash_dedup();
    thread_local! {
        static FALLBACK_SCRATCH: std::cell::RefCell<Box<[u8; WINDOW as usize]>> =
            std::cell::RefCell::new(vec![0u8; WINDOW as usize].into_boxed_slice().try_into().unwrap());
    }
    FALLBACK_SCRATCH.with(|scratch_cell| -> Result<()> {
    let mut fallback_snapshot = scratch_cell.borrow_mut();
    let mut groups = ranges
        .iter()
        .flat_map(|range| {
            let start = range.start + bias;
            let end = range.end + bias;
            (start / WINDOW..end.div_ceil(WINDOW)).map(move |index| {
                let at = index * WINDOW;
                let first = (start.max(at) - at) / PAGE;
                let stop = (end.min(at + WINDOW) - at).div_ceil(PAGE);
                let mask = (((1u32 << stop) - 1) ^ ((1u32 << first) - 1)) as u16;
                (at, mask)
            })
        })
        .peekable();
    while let Some((offset, mut wanted)) = groups.next() {
        while let Some(&(next, mask)) = groups.peek() {
            if next != offset {
                break;
            }
            wanted |= mask;
            groups.next();
        }
        let base = origin + offset;
        let block = history
            .blocks
            .entry(base)
            .or_insert_with(|| Block::new(base, aligned));
        if compact_imports {
            block.refresh_tracking(base);
        }
        let mut dirty = if compact_imports && block.group.is_some_and(|group| !group.is_complete()) {
            wanted
        } else {
            block.dirty(wanted)
        };
        if dirty == 0 {
            continue;
        }
        let (tracked, epochs) = if let Some(group) = block.group {
            let failed = group.arm_upload(dirty);
            if failed != 0 {
                write_watch::note_fallback_arm_failed();
            }
            (
                dirty & !failed,
                std::array::from_fn(|i| {
                    if dirty & (1 << i) != 0 {
                        group.versions[i].load(Acquire)
                    } else {
                        0
                    }
                }),
            )
        } else {
            write_watch::note_fallback_no_group();
            (0, [0; write_watch::PAGES])
        };
        let mut fallback_hashes = Vec::new();
        let snapshot_pages = if dedup_fallback { dirty & !tracked } else { 0 };
        if snapshot_pages != 0 {
            // Read each contiguous run of untracked pages into the reusable
            // thread-local snapshot used for both hashes and any resulting upload.
            let mut rem = snapshot_pages;
            while rem != 0 {
                let first = rem.trailing_zeros() as u64;
                let count = (rem >> first).trailing_ones() as u64;
                let start = offset + first * PAGE - bias;
                let len = (entry.bytes - start).min(count * PAGE) as usize;
                let begin = (first * PAGE) as usize;
                read_guest(entry, entry.base + start, &mut fallback_snapshot[begin..begin + len])?;
                rem &= !((((1u32 << count) - 1) << first) as u16);
            }
            rem = snapshot_pages;
            while rem != 0 {
                let p = rem.trailing_zeros() as u64;
                rem &= !(1u16 << p);
                let start = offset + p * PAGE - bias;
                let len = (entry.bytes - start).min(PAGE);
                let padded = len.next_multiple_of(4) as usize;
                let begin = (p * PAGE) as usize;
                let slice = &fallback_snapshot[begin..begin + len as usize];
                if let Some(mapped) = mapping {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            mapped.cast::<u8>().as_ptr().add(start as usize),
                            padded,
                        )
                    };
                    if &dst[..len as usize] == slice
                        && dst[len as usize..].iter().all(|&b| b == 0)
                    {
                        DEDUP_SAVED_BYTES.fetch_add(len, Relaxed);
                    } else {
                        dst[..len as usize].copy_from_slice(slice);
                        dst[len as usize..].fill(0);
                        if crate::memory_trace::watched(entry.base + start, len) {
                            crate::memory_trace::event(
                                "guest-upload-source",
                                entry.base + start,
                                len,
                                buffer.copy_id,
                            );
                        }
                        prepared.upload += len;
                    }
                    dirty &= !(1u16 << p);
                } else {
                    let hash = fast_page_hash(slice);
                    let same = block
                        .fallback_hashes
                        .as_ref()
                        .is_some_and(|hashes| hashes[p as usize] == Some(hash));
                    if same {
                        dirty &= !(1u16 << p);
                        DEDUP_SAVED_BYTES.fetch_add(len, Relaxed);
                    } else {
                        remember_fallback_upload(&mut fallback_hashes, writes, p as u8, start..start + len, hash);
                    }
                }
            }
        }
        while dirty != 0 {
            let first = dirty.trailing_zeros() as u64;
            let count = if entry.sparse {
                1
            } else {
                (dirty >> first).trailing_ones() as u64
            };
            let upload_mask = (((1u32 << count) - 1) << first) as u16;
            dirty &= !upload_mask;
            let start = offset + first * PAGE - bias;
            let len = (entry.bytes - start).min(count * PAGE);
            let padded = len.next_multiple_of(4);
            let staging = if mapping.is_none() { Some(prepared.take(gpu, padded)?) } else { None };
            let pointer = match (mapping, &staging) {
                (Some(mapping), _) => unsafe { mapping.cast::<u8>().as_ptr().add(start as usize) },
                (_, Some(staging)) => staging.pointer(),
                _ => unreachable!(),
            };
            let bytes = unsafe { std::slice::from_raw_parts_mut(pointer, padded as usize) };
            let data = &mut bytes[..len as usize];
            if snapshot_pages & upload_mask != 0 {
                fill_upload_bytes(data, first, snapshot_pages, &fallback_snapshot[..], |offset, bytes| {
                    read_guest(entry, entry.base + start + offset, bytes)
                })?;
            } else {
                read_guest(entry, entry.base + start, data)?;
            }
            if crate::memory_trace::watched(entry.base + start, len) {
                crate::memory_trace::event("guest-upload-source", entry.base + start, len, buffer.copy_id);
            }
            bytes[len as usize..].fill(0);
            if let Some(staging) = staging {
                if !fast_sync() {
                    unsafe { copy(&gpu.device, cmd, staging.buffer.handle, staging.offset, buffer.handle, start, padded); }
                } else {
                    if source != staging.buffer.handle {
                        if !copies.is_empty() {
                            unsafe { gpu.device.cmd_copy_buffer(cmd, source, buffer.handle, &copies) };
                            copies.clear();
                        }
                        source = staging.buffer.handle;
                    }
                    copies.push(vk::BufferCopy {
                        src_offset: staging.offset, dst_offset: start, size: padded,
                    });
                }
            }
            prepared.upload += len;
        }
        if tracked != 0 || !fallback_hashes.is_empty() {
            group_uploads.push(Upload {
                block: base,
                group: block.group,
                mask: tracked,
                epochs,
                fallback_hashes,
            });
        }
    }
    if !copies.is_empty() {
        unsafe { gpu.device.cmd_copy_buffer(cmd, source, buffer.handle, &copies) };
    }
    if !group_uploads.is_empty() {
        prepared.epochs.push((entry.clone(), group_uploads));
    }
    Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_page_hash_avalanche_and_tail_sensitivity() {
        let mut page = vec![0x5au8; 4096];
        let base = fast_page_hash(&page);
        assert_eq!(base, fast_page_hash(&page));
        for pos in [0usize, 7, 31, 32, 1024, 4095] {
            page[pos] ^= 1;
            assert_ne!(base, fast_page_hash(&page), "missed bit flip at {pos}");
            page[pos] ^= 1;
        }
        assert_ne!(fast_page_hash(b"abc"), fast_page_hash(b"abd"));
        assert_ne!(fast_page_hash(b"abc"), fast_page_hash(b"abc\0"));
    }

    #[test]
    fn fallback_upload_hash_is_not_retired_for_gpu_written_pages() {
        let writes = [PAGE - 4..PAGE + 4, 3 * PAGE + 8..3 * PAGE + 12];
        let hash = fast_page_hash(b"CPU bytes before GPU writes");
        let mut hashes = Vec::new();
        for (page, span) in [
            (0, 0..PAGE),
            (1, PAGE..2 * PAGE),
            (2, 2 * PAGE..3 * PAGE),
            (3, 3 * PAGE..3 * PAGE + 12),
        ] {
            remember_fallback_upload(&mut hashes, &writes, page, span, hash);
        }
        assert_eq!(hashes, [(2, hash)]);
    }

    #[test]
    fn fallback_upload_reuses_hashed_bytes_and_only_reads_tracked_pages() {
        let page = PAGE as usize;
        let mut snapshot = vec![0; WINDOW as usize];
        snapshot[page..3 * page].fill(0x48);
        snapshot[4 * page..4 * page + 19].fill(0x63);
        let mut output = vec![0; 3 * page + 19];
        let mut reads = Vec::new();

        fill_upload_bytes(&mut output, 1, 0b1_0110, &snapshot, |offset, data| {
            reads.push((offset, data.len()));
            data.fill(0x9e);
            Ok(())
        })
        .unwrap();

        assert_eq!(reads, [(2 * PAGE, page)]);
        assert_eq!(&output[..2 * page], &snapshot[page..3 * page]);
        assert!(output[2 * page..3 * page].iter().all(|&b| b == 0x9e));
        assert_eq!(&output[3 * page..], &snapshot[4 * page..4 * page + 19]);
    }

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    /// Offline: ReadProcessMemory vs VirtualQuery + memcpy vs plain memcpy,
    /// shaped like fps36 world uploads (91.6 MB/frame over ~218 batches, runs
    /// of 1..16 pages). Run with --ignored --nocapture.
    #[test]
    #[ignore = "benchmark"]
    fn bench_guest_read_paths() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        const SIZE: usize = 128 << 20;
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!base.is_null());
        unsafe { std::ptr::write_bytes(base.cast::<u8>(), 0x5a, SIZE) };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut runs = Vec::new();
        let mut total = 0usize;
        while total < 91_600_000 {
            let pages = (next() % 16 + 1) as usize;
            let len = pages * PAGE as usize;
            let at = (next() as usize % (SIZE / PAGE as usize - 16)) * PAGE as usize;
            runs.push((base.addr() as u64 + at as u64, len));
            total += len;
        }
        let mut out = vec![0u8; 16 * PAGE as usize];
        let time = |name: &str, f: &mut dyn FnMut(u64, &mut [u8])| {
            for _ in 0..2 {
                let started = std::time::Instant::now();
                for &(at, len) in &runs {
                    f(at, &mut out[..len]);
                }
                let ms = started.elapsed().as_secs_f64() * 1000.0;
                println!("bench {name}: {ms:.2} ms for {} runs, {total} bytes", runs.len());
            }
        };
        let mut time = time;
        time("read_process_memory", &mut |at, buf| read(at, buf).unwrap());
        time("virtual_query_memcpy", &mut |at, buf| {
            let mut info = MEMORY_BASIC_INFORMATION::default();
            let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            assert!(got != 0);
            unsafe { std::ptr::copy_nonoverlapping(at as *const u8, buf.as_mut_ptr(), buf.len()) };
        });
        time("memcpy", &mut |at, buf| unsafe {
            std::ptr::copy_nonoverlapping(at as *const u8, buf.as_mut_ptr(), buf.len())
        });
        time("hash_only", &mut |at, buf| {
            let src = unsafe { std::slice::from_raw_parts(at as *const u8, buf.len()) };
            for page in src.chunks(PAGE as usize) {
                std::hint::black_box(fast_page_hash(page));
            }
        });
        // Upload arm cost: one VirtualProtect(READONLY) per run, then the
        // restore the title's first write would trigger.
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        let protect = |at: u64, len: usize, p: u32| {
            let mut old = 0;
            assert!(unsafe { VirtualProtect(at as *const _, len, p, &mut old) } != 0);
        };
        for _ in 0..2 {
            let started = std::time::Instant::now();
            for &(at, len) in &runs {
                protect(at, len, PAGE_READONLY);
            }
            let arm = started.elapsed().as_secs_f64() * 1000.0;
            let started = std::time::Instant::now();
            for &(at, len) in &runs {
                protect(at, len, PAGE_READWRITE);
            }
            let restore = started.elapsed().as_secs_f64() * 1000.0;
            println!("bench virtual_protect: arm {arm:.2} ms, restore {restore:.2} ms for {} runs", runs.len());
        }
        time("virtual_query_only", &mut |at, _| {
            let mut info = MEMORY_BASIC_INFORMATION::default();
            assert!(unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } != 0);
        });
        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
    }

    #[test]
    #[ignore = "requires OLDWOLF_COPY_BACKING=1"]
    fn retired_private_import_rebinds_the_upload_watch() {
        assert!(write_watch::enabled());
        struct Pages(*mut std::ffi::c_void);
        impl Drop for Pages {
            fn drop(&mut self) {
                write_watch::freeing(self.0.addr(), WINDOW as usize);
                unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
            }
        }
        let pointer = unsafe {
            VirtualAlloc(std::ptr::null(), WINDOW as usize, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        };
        assert!(!pointer.is_null());
        let pages = Pages(pointer);
        let base = pages.0.addr() as u64;
        assert!(base.is_multiple_of(WINDOW));
        write_watch::register_private(base as usize, WINDOW as usize);
        let mut block = Block::new(base, true);
        let original = block.group.expect("original watch");
        assert_eq!(original.arm(1), 0);
        block.completed[0] = original.versions[0].load(Acquire);
        assert_eq!(block.dirty(1), 0);

        write_watch::exclude_in_place(base, base + WINDOW);
        block.fallback_hashes = Some(Box::new([Some(fast_page_hash(b"old")); write_watch::PAGES]));
        block.refresh_tracking(base);
        assert!(!original.is_complete());
        assert!(!write_watch::owns_protection(base, base + PAGE));

        write_watch::include_after_in_place(base);
        block.refresh_tracking(base);
        let replacement = block.group.expect("replacement watch");
        assert!(!std::ptr::eq(original, replacement));
        assert_eq!(block.dirty(1), 1);
        assert!(block.fallback_hashes.is_none());
        assert_eq!(replacement.arm(1), 0);
    }
}

pub(super) fn prepare(
    entry: &Arc<Entry>,
    buffer: &Arc<Buffer>,
    usage: &mut Usage,
    [batch, id]: [u64; 2],
    gpu: &Arc<Gpu>,
    commands: [vk::CommandBuffer; 2],
    mut delta: Option<&mut delta::Runtime>,
    prepared: &mut Prepared,
) -> Result<()> {
    let writes = merge(&mut usage.write, entry.bytes);
    if entry.raw_root {
        raw_root::refresh(entry, buffer, batch, gpu, commands[0], prepared)?;
    } else {
        let reads = merge(&mut usage.read, entry.bytes);
        upload(entry, buffer, &reads, &writes, gpu, commands[0], prepared)?;
    }
    let _time = timing::measure(timing::Phase::Readbacks);
    let mapped = crate::image_memory::scratch_budget() && entry.host_mapped() && buffer.mapping().is_some();
    let upload_mapped = fast_sync() && entry.host_mapped() && buffer.mapping().is_some();
    usage.mapped |= mapped || upload_mapped;
    let mut payload = Vec::new();
    if fallback_hash_dedup() && !upload_mapped && !entry.raw_root {
        invalidate_fallback_hashes(entry, &writes);
    }
    for range in writes {
        if let Some(seed) = prepared.roots.get_mut(&id) {
            seed.declare(range.clone());
        }
        let absolute = entry.base + range.start..entry.base + range.end;
        let mut cursor = absolute.start;
        let mut labels: Vec<_> = crate::direct::labels::words(absolute.clone()).into_iter()
            .map(|word| (word.address..word.address + word.bytes as u64, word, 0usize))
            .collect();
        if crate::direct::labels::have_section_words() {
            entry.append_spans(range.clone(), |copy_offset, section, first, last| {
                if section == 0 {
                    return;
                }
                for (physical, word) in crate::direct::labels::section_words(section, first..last) {
                    let start = physical.max(first);
                    let stop = (physical + word.bytes as u64).min(last);
                    let copied = entry.base + copy_offset + start - first;
                    labels.push((copied..copied + stop - start, word, (start - physical) as usize));
                }
            });
        }
        labels.sort_unstable_by_key(|(span, _, _)| (span.start, std::cmp::Reverse(span.end)));
        for (span, word, word_offset) in labels {
            let start = cursor.max(span.start);
            let stop = absolute.end.min(span.end);
            if start >= stop {
                continue;
            }
            let mut previous = [0; 8];
            if read(word.address, &mut previous[..word.bytes]).is_err() {
                continue;
            }
            if cursor < start {
                payload.push(cursor - entry.base..start - entry.base);
            }
            let offset = start - entry.base;
            let count = (stop - start) as usize;
            if let Some(seed) = prepared.roots.get(&id) {
                let at = word_offset + (start - span.start) as usize;
                previous[at..at + count].copy_from_slice(seed.bytes(offset, count));
            }
            let source = if mapped {
                prepared.mapped_compare += count as u64;
                Destination::Mapped(buffer.clone())
            } else {
                let at = offset & !3;
                let padded = (stop - entry.base).next_multiple_of(4) - at;
                let slice = prepared.take(gpu, padded)?;
                unsafe { copy(&gpu.device, commands[1], buffer.handle, at, slice.buffer.handle, slice.offset, padded) };
                prepared.readback += padded;
                prepared.exact_download += padded;
                Destination::Staged(slice, (offset - at) as usize)
            };
            prepared.label_writes.push(LabelWrite {
                entry: entry.clone(), id, word, start, word_offset: word_offset + (start - span.start) as usize,
                count, previous, source,
            });
            cursor = stop;
        }
        if cursor < absolute.end {
            payload.push(cursor - entry.base..range.end);
        }
    }
    for range in payload {
        let len = range.end - range.start;
        let address = entry.base + range.start;
        let gpu_only = !entry.raw_root && len >= 2 << 20 && !usage.explicit_write && !usage.force_publish
            && super::defer_gpu_only_readback() && guest::gpu_only_copy_range(entry.base, entry.bytes)
            && !crate::direct::has_observed_wait(address, len);
        if gpu_only {
            prepared.deferred_gpu_only += len;
            continue;
        }
        let before = prepared.compared;
        let mut start = range.start;
        // Only a direct upload has already reached the destination. Never
        // snapshot a mapping ahead of a pending transfer or a raw-root seed.
        // Full CPU snapshots multiply memory traffic across world batches.
        // Keep this path available for explicit diagnostic comparisons only.
        if mapped && upload_mapped && !entry.raw_root && buffer.cached_system_mapping
            && len >= 256 << 10
            && delta::host_enabled()
            && let Some(runtime) = &mut delta
        {
            let mapping = buffer.mapping().expect("cached copy mapping").cast::<u8>();
            while start < range.end {
                let size = (range.end - start).min(STAGE_BLOCK);
                if prepared.exact_snapshot_bytes + size > STAGE_LIMIT {
                    break;
                }
                // SAFETY: upload() completed on this mapping, usage was
                // clipped to entry.bytes and submission has not started yet.
                let data = unsafe {
                    std::slice::from_raw_parts(mapping.as_ptr().add(start as usize), size as usize)
                };
                let Some(snapshot) = runtime.host_snapshot(data) else { break };
                prepared.written.push(Written {
                    entry: entry.clone(), id, start, len: size as usize,
                    destination: Destination::Mapped(buffer.clone()),
                    previous: Baseline::Cached(snapshot),
                });
                prepared.exact_snapshot_bytes += size;
                prepared.mapped_compare += size;
                start += size;
            }
            PUBLISH_SNAPSHOT_PEAK.fetch_max(prepared.exact_snapshot_bytes, Relaxed);
        }
        let cached = start - range.start;
        if start < range.end && let Some(runtime) = &mut delta {
            start = runtime.add(entry, buffer, start..range.end, prepared)?;
        }
        if len >= 8 << 20 {
            static LARGE: AtomicU64 = AtomicU64::new(0);
            let n = LARGE.fetch_add(1, Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                eprintln!("oldwolf copy destination | n={n} batch={batch} copy={id} guest={address:#x} bytes={len} delta={} exact={} cached={cached} host={mapped} transfer={}",
                    prepared.compared - before, range.end - start, usage.explicit_write);
            }
        }
        if start < range.end && !mapped && !entry.raw_root {
            use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
            unsafe {
                barrier(&gpu.device, commands[0], S::COPY, A::TRANSFER_WRITE, S::COPY, A::TRANSFER_READ);
            }
        }
        while start < range.end {
            let step = if entry.sparse {
                PAGE - (entry.base + start) % PAGE
            } else {
                WINDOW - 4
            };
            let end = (start + step).min(range.end);
            let at = start / 4 * 4;
            let padded = end.next_multiple_of(4) - at;
            let len = end - start;
            if crate::image_memory::scratch_budget() && prepared.exact_snapshot_bytes + len > STAGE_LIMIT {
                return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY).context("guest copy snapshot batch needs splitting");
            }
            // Compare against the bytes the GPU actually saw. A second guest
            // snapshot after uploading can catch a newer CPU value, and then
            // mistake untouched old GPU bytes for a shader write.
            let previous = if let Some(seed) = prepared.roots.get(&id) {
                Baseline::Staged(seed.slice(start), 0)
            } else if mapped {
                let mapping = buffer.mapping().expect("mapped copy");
                let data = unsafe { std::slice::from_raw_parts(mapping.as_ptr().cast::<u8>().add(start as usize), len as usize) };
                Baseline::Coherent(data.into())
            } else {
                let slice = prepared.take(gpu, padded)?;
                unsafe { copy(&gpu.device, commands[0], buffer.handle, at, slice.buffer.handle, slice.offset, padded) };
                prepared.exact_before += padded;
                prepared.readback += padded;
                prepared.exact_download += padded;
                Baseline::Staged(slice, (start - at) as usize)
            };
            let destination = if mapped {
                // The title writes this coherent mapping directly. Compare it
                // on the CPU after the host-read barrier and fence.
                prepared.mapped_compare += len;
                Destination::Mapped(buffer.clone())
            } else {
                let slice = prepared.take(gpu, padded)?;
                unsafe {
                    copy(
                        &gpu.device, commands[1], buffer.handle, at,
                        slice.buffer.handle, slice.offset, padded,
                    );
                }
                prepared.readback += padded;
                prepared.exact_download += padded;
                Destination::Staged(slice, (start - at) as usize)
            };
            if crate::image_memory::shared_budget() {
                prepared.exact_snapshot_bytes += len;
                PUBLISH_SNAPSHOT_PEAK.fetch_max(prepared.exact_snapshot_bytes, Relaxed);
            }
            prepared.written.push(Written { entry: entry.clone(), id, start, len: len as usize, destination, previous });
            start = end;
        }
    }
    Ok(())
}

enum Destination {
    Mapped(Arc<Buffer>),
    Staged(Slice, usize),
}

enum Baseline {
    Cached(Arc<Vec<u8>>),
    Coherent(Box<[u8]>),
    Staged(Slice, usize),
}

pub(super) struct Written {
    entry: Arc<Entry>,
    id: u64,
    start: u64,
    len: usize,
    destination: Destination,
    previous: Baseline,
}

impl Written {
    pub(super) fn publish(self, publication: &mut Publication, roots: &mut raw_root::Seeds) {
        let address = self.entry.base + self.start;
        let len = self.len;
        let previous = match &self.previous {
            Baseline::Cached(bytes) => bytes.as_slice(),
            Baseline::Coherent(bytes) => bytes,
            Baseline::Staged(slice, skip) => unsafe { std::slice::from_raw_parts(slice.pointer().add(*skip), len) },
        };
        let bytes = unsafe {
            let source = match &self.destination {
                Destination::Mapped(buffer) => buffer.mapping().expect("mapped copy destination")
                    .as_ptr().cast::<u8>().add(self.start as usize),
                Destination::Staged(slice, skip) => slice.pointer().add(*skip),
            };
            std::slice::from_raw_parts(source, len)
        };
        if !self.entry.unchanged_data(self.start..self.start + len as u64) {
            return;
        }
        if let Some(seed) = roots.get_mut(&self.id) {
            seed.publish(self.start, previous, bytes, publication);
        } else if matches!(self.previous, Baseline::Cached(_)) {
            // Publication compares every page, then uses the same byte CAS
            // for changed tiles. Avoid two extra full-range comparisons.
            publication.write(address, bytes, previous);
            if crate::memory_trace::watched(address, len as u64) && bytes != previous {
                crate::memory_trace::event("gpu-exact-copy-difference", address, len as u64, self.id);
            }
            return;
        } else if bytes != previous {
            publication.write(address, bytes, previous);
        } else {
            return;
        }
        if bytes != previous {
            crate::memory_trace::event("gpu-exact-copy-difference", address, len as u64, self.id);
        }
    }
}

pub(super) struct LabelWrite {
    entry: Arc<Entry>,
    id: u64,
    word: crate::direct::labels::Word,
    start: u64,
    word_offset: usize,
    count: usize,
    previous: [u8; 8],
    source: Destination,
}

pub(super) fn publish_labels(downloads: Vec<LabelWrite>, roots: &mut raw_root::Seeds) {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    let mut words = BTreeMap::<u64, Vec<LabelWrite>>::new();
    for download in downloads {
        let offset = download.start - download.entry.base;
        if download.entry.unchanged_data(offset..offset + download.count as u64) {
            words.entry(download.word.address).or_default().push(download);
        }
    }
    for (address, downloads) in words {
        let width = downloads[0].word.bytes;
        if !crate::direct::labels::writable(address, width as u64) {
            eprintln!("oldwolf label copy publish refused | address={address:#x} copy={}", downloads[0].id);
            continue;
        }
        let mut patches = [None; 8];
        for download in &downloads {
            let source = unsafe {
                match &download.source {
                    Destination::Mapped(buffer) => buffer.mapping().expect("mapped label source").as_ptr()
                        .cast::<u8>().add((download.start - download.entry.base) as usize),
                    Destination::Staged(slice, skip) => slice.pointer().add(*skip).cast_const(),
                }
            };
            let bytes = unsafe { std::slice::from_raw_parts(source, download.count) };
            let at = download.word_offset;
            for (index, &byte) in bytes.iter().enumerate() {
                let old = download.previous[at + index];
                if let Some(seed) = roots.get_mut(&download.id) {
                    seed.label_examined(old, byte);
                }
                if old != byte {
                    let offset = download.start - download.entry.base + index as u64;
                    patches[at + index] = Some((old, byte, download.id, offset));
                }
            }
        }
        let (current, write) = unsafe {
            let load = if width == 8 {
                AtomicU64::from_ptr(address as *mut u64).load(Ordering::Acquire)
            } else {
                u64::from(AtomicU32::from_ptr(address as *mut u32).load(Ordering::Acquire))
            };
            let write = |old: u64, new: u64| {
                if width == 8 {
                    AtomicU64::from_ptr(address as *mut u64)
                        .compare_exchange(old, new, Ordering::AcqRel, Ordering::Acquire)
                } else {
                    AtomicU32::from_ptr(address as *mut u32)
                        .compare_exchange(old as u32, new as u32, Ordering::AcqRel, Ordering::Acquire)
                        .map(u64::from).map_err(u64::from)
                }
            };
            (load, write)
        };
        let mut observed = current;
        loop {
            let mut next = observed.to_le_bytes();
            let mut copy = None;
            let mut changed = 0;
            for (byte, patch) in next.iter_mut().zip(patches) {
                if let Some((old, new, id, _)) = patch && *byte == old {
                    *byte = new;
                    copy = Some(id);
                    changed += 1;
                }
            }
            let Some(copy) = copy else { break };
            match write(observed, u64::from_le_bytes(next)) {
                Ok(_) => {
                    COMMITTED.fetch_add(changed, Relaxed);
                    let current = observed.to_le_bytes();
                    for (&byte, patch) in current.iter().zip(patches) {
                        if let Some((old, new, id, offset)) = patch
                            && byte == old
                            && let Some(seed) = roots.get_mut(&id)
                        {
                            seed.label_published(offset, new);
                        }
                    }
                    crate::guest::host_write_observed(address as usize, width);
                    crate::direct::labels::note_write(address, width as u64, "gpu-copy-label", Some(copy));
                    crate::memory_trace::event("gpu-copy-label", address, width as u64, copy);
                    break;
                }
                Err(newer) => observed = newer,
            }
        }
    }
}

fn publish_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_PUBLISH_BATCH").is_none_or(|v| v != "0"))
}

#[derive(Default)]
pub(super) struct Publication {
    page: Option<u64>,
    writable: bool,
    committed: u64,
    first: u64,
    end: u64,
    scratch: Vec<u8>,
    /// `None` reads OLDWOLF_PUBLISH_BATCH (=0 announces every page at once).
    batch: Option<bool>,
    /// A Win32 region inside the current `write_count` range already found
    /// committed and writable by the title (or armed read-only by us).
    region: Option<(u64, u64)>,
    /// Written ranges announced together by `flush`.
    ranges: Vec<(u64, u64)>,
}

impl Publication {
    #[cfg(test)]
    fn with_batch(batch: bool) -> Self {
        Self { batch: Some(batch), ..Self::default() }
    }

    fn batch(&mut self) -> bool {
        *self.batch.get_or_insert_with(publish_batch)
    }

    pub(super) fn write(&mut self, address: u64, bytes: &[u8], previous: &[u8]) {
        self.write_count(address, bytes, previous, None);
    }

    pub(super) fn write_count(
        &mut self, address: u64, bytes: &[u8], previous: &[u8], preseed: Option<&[u8]>,
    ) -> (u64, u64) {
        let mut count_written = 0;
        let mut count_equal_preseed = 0;
        // Leave each page independently validated, so an inaccessible sparse
        // page cannot suppress writes to the subsequent committed pages. The
        // region cache lives for this one copy range only, whose lease the
        // caller has just checked.
        self.region = None;
        let mut begin = 0;
        while begin < bytes.len() {
            let at = address + begin as u64;
            let count = (PAGE - at % PAGE).min((bytes.len() - begin) as u64) as usize;
            let end = begin + count;
            let next = &bytes[begin..end];
            let old = &previous[begin..end];
            if next != old {
                let preseed = preseed.map(|data| &data[begin..end]);
                let (written, equal) = if fast_sync() {
                    self.write_page(at, next, old, preseed)
                } else {
                    publish_page(at, next, old, preseed, &mut self.scratch)
                };
                count_written += written;
                count_equal_preseed += equal;
            }
            begin = end;
        }
        self.region = None;
        (count_written, count_equal_preseed)
    }

    fn write_page(
        &mut self, address: u64, bytes: &[u8], previous: &[u8], preseed: Option<&[u8]>,
    ) -> (u64, u64) {
        let page = address / PAGE * PAGE;
        if self.page != Some(page) {
            self.close_page();
            self.writable = self.page_writable(address, bytes.len() as u64);
            self.page = Some(page);
            // Open an armed page before the byte CAS so the write does not
            // trap into the vectored handler; the handler stays the fallback
            // when another thread arms the page in between.
            if self.writable && self.batch() && write_watch::protected_by_us(address) {
                write_watch::open_range(address as usize, bytes.len(), false);
            }
        }
        if !self.writable {
            // A sparse resource can start/end partway through a mapped page.
            return publish_page(address, bytes, previous, preseed, &mut self.scratch);
        }
        // The copy submission holds the title mapping lock. Use byte CAS to
        // preserve a concurrent CPU edit even after any prior byte was read.
        // First writes to watched pages still go through the title's VEH.
        let committed_before = self.committed;
        let mut equal_preseed = 0;
        for (block, (next, old)) in bytes.chunks(32).zip(previous.chunks(32)).enumerate() {
            if next == old {
                continue;
            }
            for (i, (&next, &old)) in next.iter().zip(old).enumerate() {
                if next == old {
                    continue;
                }
                let at = address + (block * 32 + i) as u64;
                let cell = unsafe { std::sync::atomic::AtomicU8::from_ptr(at as *mut u8) };
                if cell.compare_exchange(old, next, Relaxed, Relaxed).is_ok() {
                    if self.committed == 0 {
                        self.first = at;
                        self.end = at + 1;
                    } else {
                        self.first = self.first.min(at);
                        self.end = self.end.max(at + 1);
                    }
                    self.committed += 1;
                    equal_preseed += u64::from(preseed.is_some_and(|data| data[block * 32 + i] == next));
                }
            }
        }
        (self.committed - committed_before, equal_preseed)
    }

    /// `cpu_access` for one page piece. VirtualQuery costs tens of
    /// microseconds on a large uniform region, so with batching on the first
    /// answer is kept for the rest of that region within this copy range.
    fn page_writable(&mut self, address: u64, bytes: u64) -> bool {
        if !self.batch() {
            return crate::direct::cpu_access(address, bytes, true);
        }
        if let Some((start, end)) = self.region
            && address >= start
            && address + bytes <= end
        {
            return true;
        }
        if !crate::direct::cpu_access(address, bytes, true) {
            return false;
        }
        self.region = writable_region(address);
        true
    }

    fn close_page(&mut self) {
        if self.committed != 0 {
            COMMITTED.fetch_add(self.committed, Relaxed);
            if self.batch() {
                match self.ranges.last_mut() {
                    Some(last) if last.1 == self.first => last.1 = self.end,
                    _ => self.ranges.push((self.first, self.end)),
                }
            } else {
                crate::direct::note_wait_write(self.first, self.end - self.first, "gpu-copy-publication");
                guest::host_write_observed(self.first as usize, (self.end - self.first) as usize);
            }
            self.committed = 0;
        }
        self.page = None;
    }

    /// Announce every written range: label producers first, then one guest
    /// bridge pass for page versions, watch invalidation and fence wakes.
    /// Callers publish label words only after this returns.
    pub(super) fn flush(&mut self) {
        self.close_page();
        if self.ranges.is_empty() {
            return;
        }
        for &(first, end) in &self.ranges {
            crate::direct::note_wait_write(first, end - first, "gpu-copy-publication");
        }
        guest::host_writes_observed(&self.ranges);
        self.ranges.clear();
    }
}

/// The Win32 region around `address` when every byte of it passes the same
/// test `cpu_access` applies: committed, no guard or no-access page, title
/// writable, or read-only only because our write watch armed it.
fn writable_region(address: u64) -> Option<(u64, u64)> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        PAGE_WRITECOPY, VirtualQuery,
    };
    let mut info = MEMORY_BASIC_INFORMATION::default();
    let got = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
    let start = info.BaseAddress.addr() as u64;
    let end = start.saturating_add(info.RegionSize as u64);
    let writable = info.Protect
        & (PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)
        != 0
        || (info.Protect == PAGE_READONLY && write_watch::owns_protection(start, end));
    (got != 0
        && end > address
        && info.State == MEM_COMMIT
        && info.Protect & (PAGE_GUARD | PAGE_NOACCESS | PAGE_EXECUTE) == 0
        && writable
        && matches!(
            crate::guest::classify_guest_range(start, end - start),
            crate::guest::GuestRangeKind::LiveXMem | crate::guest::GuestRangeKind::HostCommitted
        ))
        .then_some((start, end))
}

fn publish_page(
    address: u64, bytes: &[u8], previous: &[u8], preseed: Option<&[u8]>, scratch: &mut Vec<u8>,
) -> (u64, u64) {
    if bytes == previous || !crate::direct::cpu_access(address, bytes.len() as u64, true) {
        return (0, 0);
    }
    scratch.resize(bytes.len(), 0);
    if read(address, scratch).is_err() {
        return (0, 0);
    }
    write_watch::open_range(address as usize, bytes.len(), false);
    let mut published = 0;
    let mut equal_preseed = 0;
    let mut cursor = 0;
    while cursor < bytes.len() {
        // Preserve both CPU edits and bytes the GPU left unchanged.
        while cursor < bytes.len()
            && (scratch[cursor] != previous[cursor] || bytes[cursor] == previous[cursor])
        {
            cursor += 1;
        }
        let start = cursor;
        while cursor < bytes.len()
            && scratch[cursor] == previous[cursor]
            && bytes[cursor] != previous[cursor]
        {
            cursor += 1;
        }
        let stop = cursor;
        if start == stop {
            continue;
        }
        let at = address + start as u64;
        let mut written = 0;
        unsafe {
            WriteProcessMemory(
                GetCurrentProcess(),
                at as *mut _,
                bytes[start..stop].as_ptr().cast(),
                stop - start,
                &mut written,
            );
        }
        let written = written.min(stop - start);
        published += written as u64;
        if let Some(data) = preseed {
            equal_preseed += bytes[start..start + written].iter().zip(&data[start..start + written])
                .filter(|(a, b)| a == b).count() as u64;
        }
    }
    if published != 0 {
        COMMITTED.fetch_add(published, Relaxed);
        guest::host_write_observed(address as usize, bytes.len());
    }
    (published, equal_preseed)
}

#[cfg(test)]
mod publication_tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    struct Region {
        base: u64,
        size: usize,
        stamps: Vec<(u64, write_watch::RangeStamp)>,
    }

    impl Drop for Region {
        fn drop(&mut self) {
            self.stamps.clear();
            write_watch::freeing(self.base as usize, self.size);
            unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
        }
    }

    impl Region {
        /// Committed private memory holding `content`, registered with the
        /// write watch, every page armed by a stamp.
        fn new(content: &[u8]) -> Self {
            let size = content.len();
            let pointer = unsafe {
                VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
            };
            assert!(!pointer.is_null());
            let base = pointer.addr() as u64;
            unsafe { std::ptr::copy_nonoverlapping(content.as_ptr(), pointer.cast(), size) };
            write_watch::register_private(base as usize, size);
            let stamps = (0..size as u64 / PAGE)
                .map(|page| {
                    let at = base + page * PAGE;
                    (at, write_watch::RangeStamp::capture(at, PAGE).expect("armed page"))
                })
                .collect::<Vec<_>>();
            assert!(write_watch::protected_by_us(base), "pages must be armed");
            Self { base, size, stamps }
        }

        fn bytes(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.base as *const u8, self.size) }
        }

        fn poke(&self, offset: usize, value: u8) {
            unsafe { std::ptr::write_volatile((self.base as *mut u8).add(offset), value) };
        }

        fn changed_pages(&self) -> Vec<bool> {
            self.stamps.iter().map(|(_, stamp)| stamp.changed()).collect()
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// `previous` and `next` for `pages` pages, `changed` of them scattered,
    /// 32 changed bytes each at a random offset.
    fn plan(pages: usize, changed: usize, rng: &mut Rng) -> (Vec<u8>, Vec<u8>, Vec<usize>) {
        let previous: Vec<u8> = (0..pages * PAGE as usize).map(|_| rng.next() as u8).collect();
        let mut next = previous.clone();
        let mut chosen: Vec<usize> = (0..pages).collect();
        for i in 0..pages {
            let j = i + (rng.next() as usize) % (pages - i);
            chosen.swap(i, j);
        }
        chosen.truncate(changed);
        chosen.sort_unstable();
        for &page in &chosen {
            let offset = page * PAGE as usize + (rng.next() as usize) % (PAGE as usize - 32);
            for byte in &mut next[offset..offset + 32] {
                *byte = byte.wrapping_add(1 + (rng.next() % 255) as u8);
            }
        }
        (previous, next, chosen)
    }

    fn publish(region: &Region, next: &[u8], previous: &[u8], batch: bool) -> (u64, std::time::Duration) {
        let mut publication = Publication::with_batch(batch);
        let started = std::time::Instant::now();
        let (written, _) = publication.write_count(region.base, next, previous, None);
        publication.flush();
        (written, started.elapsed())
    }

    #[test]
    #[ignore = "requires OLDWOLF_COPY_BACKING=1 OLDWOLF_TEXTURE_DIRTY_INDEX=0"]
    fn publish_batch_writes_the_same_bytes_and_versions() {
        assert!(fast_sync());
        for round in 0..8u64 {
            let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ round);
            let (previous, next, chosen) = plan(256, 64, &mut rng);
            let old = Region::new(&previous);
            let new = Region::new(&previous);
            // Title edits made after the GPU read its input: some on bytes the
            // GPU changed, some on bytes it left alone. Both must survive.
            let mut edits = Vec::new();
            for _ in 0..200 {
                let offset = (rng.next() as usize) % previous.len();
                let value = previous[offset].wrapping_add(1 + (rng.next() % 255) as u8);
                edits.push((offset, value));
            }
            for &(offset, value) in &edits {
                old.poke(offset, value);
                new.poke(offset, value);
            }
            let (old_written, _) = publish(&old, &next, &previous, false);
            let (new_written, _) = publish(&new, &next, &previous, true);
            assert_eq!(old_written, new_written);
            assert_eq!(old.bytes(), new.bytes(), "round {round}");
            let mut expected = next.clone();
            for &(offset, value) in &edits {
                expected[offset] = value;
            }
            assert_eq!(new.bytes(), expected.as_slice(), "round {round}");
            let written_pages: Vec<bool> = (0..256)
                .map(|page| {
                    let range = page * PAGE as usize..(page + 1) * PAGE as usize;
                    (range.start..range.end).any(|i| {
                        next[i] != previous[i] && !edits.iter().any(|&(at, _)| at == i)
                    })
                })
                .collect();
            for (page, (&old_changed, &new_changed)) in
                old.changed_pages().iter().zip(&new.changed_pages()).enumerate()
            {
                if written_pages[page] {
                    assert!(old_changed && new_changed, "page {page} version must rise");
                }
            }
            assert!(chosen.iter().all(|&page| page < 256));
        }
    }

    #[test]
    #[ignore = "requires OLDWOLF_COPY_BACKING=1 OLDWOLF_TEXTURE_DIRTY_INDEX=0"]
    fn publish_batch_keeps_concurrent_title_edits() {
        assert!(fast_sync());
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let (previous, next, _) = plan(256, 128, &mut rng);
        let region = Region::new(&previous);
        let targets: Vec<usize> = (0..previous.len())
            .filter(|&i| next[i] != previous[i] && previous[i] != 0xA5)
            .step_by(3)
            .collect();
        let base = region.base as usize;
        let title = {
            let targets = targets.clone();
            std::thread::spawn(move || {
                for &offset in &targets {
                    let cell = unsafe { std::sync::atomic::AtomicU8::from_ptr((base + offset) as *mut u8) };
                    cell.store(0xA5, Relaxed);
                }
            })
        };
        publish(&region, &next, &previous, true);
        title.join().unwrap();
        let bytes = region.bytes();
        for &offset in &targets {
            assert_eq!(bytes[offset], 0xA5, "title edit at {offset} was overwritten");
        }
        for i in 0..bytes.len() {
            if !targets.contains(&i) {
                assert_eq!(bytes[i], next[i], "byte {i}");
            }
        }
    }

    #[test]
    #[ignore = "benchmark; requires OLDWOLF_COPY_BACKING=1 OLDWOLF_TEXTURE_DIRTY_INDEX=0"]
    fn publish_batch_benchmark() {
        assert!(fast_sync());
        const PAGES: usize = 4096;
        const CHANGED: usize = 1024;
        for batch in [false, true, false, true] {
            let mut rng = Rng(0xfeed_beef_dead_cafe);
            let (previous, next, _) = plan(PAGES, CHANGED, &mut rng);
            let region = Region::new(&previous);
            let (written, elapsed) = publish(&region, &next, &previous, batch);
            assert_eq!(written, (CHANGED * 32) as u64);
            eprintln!(
                "publish benchmark | batch={} pages={CHANGED} us_total={} us_per_page={:.2}",
                batch as u8,
                elapsed.as_micros(),
                elapsed.as_secs_f64() * 1e6 / CHANGED as f64
            );
        }
    }
}
