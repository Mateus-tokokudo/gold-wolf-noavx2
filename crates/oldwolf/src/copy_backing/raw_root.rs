//! Refresh bounded raw-root windows from live title bytes before GPU work.
use super::*;
use dirty::Publication;

pub(super) type Seeds = BTreeMap<u64, Seed>;

pub(super) struct Seed {
    entry: Arc<Entry>,
    id: u64,
    batch: u64,
    live: Slice,
    preseed_host: Option<Box<[u8]>>,
    declared: Vec<Range<u64>>,
    totals: Totals,
}

#[derive(Default)]
struct Totals {
    prefixes: u64,
    seeded: u64,
    declared: u64,
    examined: u64,
    changed: u64,
    unchanged: u64,
    baseline_mismatch: u64,
    published: u64,
    published_with_preseed: u64,
    equal_preseed: u64,
    outside_compared: u64,
    outside_changed: u64,
    first_outside: Option<u64>,
}

#[derive(Default)]
struct Trace {
    windows: BTreeMap<(u64, u64, u64), Totals>,
    omitted: u64,
}

static TRACE: Mutex<Trace> = Mutex::new(Trace { windows: BTreeMap::new(), omitted: 0 });

fn trace_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_TRACE_ROOT_WRITEBACK").is_some_and(|v| v == "1"))
}

pub(super) fn refresh(
    entry: &Arc<Entry>, buffer: &Buffer, batch: u64, gpu: &Arc<Gpu>,
    before: vk::CommandBuffer, prepared: &mut Prepared,
) -> Result<()> {
    let bytes = entry.bytes;
    let padded = bytes.next_multiple_of(4);
    ensure!(padded <= STAGE_BLOCK && !entry.sparse, "invalid raw-root window");
    let live = prepared.take(gpu, padded)?;
    let seed = unsafe { std::slice::from_raw_parts_mut(live.pointer(), padded as usize) };
    read(entry.base, &mut seed[..bytes as usize])?;
    seed[bytes as usize..].fill(0);
    let mapping = buffer.mapping();
    let preseed_host = if trace_enabled() && entry.raw_seeded.load(Relaxed) {
        mapping.map(|p| unsafe {
            std::slice::from_raw_parts(p.as_ptr().cast::<u8>(), bytes as usize).into()
        })
    } else { None };
    if let Some(mapped) = mapping {
        unsafe { mapped.as_ptr().cast::<u8>().copy_from_nonoverlapping(live.pointer(), padded as usize) };
    } else {
        unsafe { copy(&gpu.device, before, live.buffer.handle, live.offset, buffer.handle, 0, padded) };
    }
    prepared.upload += bytes;
    prepared.roots.insert(buffer.copy_id, Seed {
        entry: entry.clone(),
        id: buffer.copy_id,
        batch,
        live,
        preseed_host,
        declared: Vec::new(),
        totals: Totals { prefixes: 1, seeded: bytes, ..Totals::default() },
    });
    Ok(())
}

impl Seed {
    pub(super) fn bytes(&self, offset: u64, len: usize) -> &[u8] {
        debug_assert!(offset + len as u64 <= self.entry.bytes);
        unsafe { std::slice::from_raw_parts(self.live.pointer().add(offset as usize), len) }
    }

    pub(super) fn slice(&self, offset: u64) -> Slice {
        Slice { buffer: self.live.buffer.clone(), offset: self.live.offset + offset }
    }

    pub(super) fn declare(&mut self, range: Range<u64>) {
        self.totals.declared += range.end - range.start;
        if trace_enabled() {
            self.declared.push(range);
        }
    }

    fn audit_outside_declared(&mut self) {
        let Some(backing) = self.entry.buffer.upgrade() else { return };
        let Some(mapping) = backing.mapping() else { return };
        let bytes = self.entry.bytes as usize;
        let after = unsafe { std::slice::from_raw_parts(mapping.as_ptr().cast::<u8>(), bytes) };
        let before = self.bytes(0, bytes);
        let mut first = 0;
        let mut compared = 0;
        let mut changed = 0;
        let mut first_changed = None;
        for range in self.declared.iter().cloned().chain(std::iter::once(self.entry.bytes..self.entry.bytes)) {
            let end = range.start as usize;
            let a = &before[first..end];
            let b = &after[first..end];
            compared += (end - first) as u64;
            if a != b {
                for (i, (a, b)) in a.iter().zip(b).enumerate() {
                    if a != b {
                        changed += 1;
                        first_changed.get_or_insert(self.entry.base + (first + i) as u64);
                    }
                }
            }
            first = range.end as usize;
        }
        self.totals.outside_compared = compared;
        self.totals.outside_changed = changed;
        self.totals.first_outside = first_changed;
    }

    pub(super) fn label_examined(&mut self, before: u8, after: u8) {
        self.totals.examined += 1;
        self.totals.changed += u64::from(before != after);
        self.totals.unchanged += u64::from(before == after);
    }

    pub(super) fn label_published(&mut self, at: u64, new: u8) {
        self.totals.published += 1;
        if let Some(previous) = self.preseed_host.as_ref() {
            self.totals.published_with_preseed += 1;
            self.totals.equal_preseed += u64::from(previous[at as usize] == new);
        }
    }

    pub(super) fn publish(&mut self, start: u64, before: &[u8], after: &[u8], publication: &mut Publication) {
        let trace = trace_enabled();
        let live = self.bytes(start, after.len());
        let mut examined = 0;
        let mut changed = 0;
        let mut mismatch = 0;
        let mut published = 0;
        let mut equal_preseed = 0;
        // A changed GPU byte is eligible only if its before value matches
        // the bytes uploaded for this prefix. Preserve any newer CPU edit
        // with Publication's compare/exchange against those same seed bytes.
        let coherent_baseline = before == live;
        let mut cursor = 0;
        while cursor < after.len() {
            let first = cursor;
            if coherent_baseline {
                cursor = after.len();
            } else {
                if before[cursor] != live[cursor] {
                    mismatch += 1;
                    cursor += 1;
                    continue;
                }
                while cursor < after.len() && before[cursor] == live[cursor] {
                    cursor += 1;
                }
            }
            let next = &after[first..cursor];
            let old = &live[first..cursor];
            if trace {
                examined += next.len() as u64;
                changed += next.iter().zip(old).filter(|(a, b)| a != b).count() as u64;
            }
            let address = self.entry.base + start + first as u64;
            let shadow = self.preseed_host.as_ref()
                .map(|prior| &prior[start as usize + first..start as usize + cursor]);
            let (committed, equal) = publication.write_count(address, next, old, shadow);
            published += committed;
            equal_preseed += equal;
        }
        if mismatch != 0 {
            eprintln!("oldwolf raw root baseline mismatch | batch={} copy={} address={:#x} bytes={mismatch}",
                self.batch, self.id, self.entry.base + start);
        }
        self.totals.examined += examined + mismatch;
        self.totals.changed += changed;
        self.totals.unchanged += examined - changed;
        self.totals.baseline_mismatch += mismatch;
        self.totals.published += published;
        self.totals.equal_preseed += equal_preseed;
        if self.preseed_host.is_some() {
            self.totals.published_with_preseed += published;
        }
    }

    pub(super) fn retired(mut self) {
        self.entry.raw_seeded.store(true, Relaxed);
        if !trace_enabled() {
            return;
        }
        self.audit_outside_declared();
        let mut trace = TRACE.lock().unwrap_or_else(|e| e.into_inner());
        let key = (self.entry.base, self.entry.bytes, self.id);
        if trace.windows.len() == 256 && !trace.windows.contains_key(&key) {
            trace.omitted += 1;
            return;
        }
        let totals = trace.windows.entry(key).or_default();
        let one = self.totals;
        totals.prefixes += one.prefixes;
        totals.seeded += one.seeded;
        totals.declared += one.declared;
        totals.examined += one.examined;
        totals.changed += one.changed;
        totals.unchanged += one.unchanged;
        totals.baseline_mismatch += one.baseline_mismatch;
        totals.published += one.published;
        totals.published_with_preseed += one.published_with_preseed;
        totals.equal_preseed += one.equal_preseed;
        totals.outside_compared += one.outside_compared;
        totals.outside_changed += one.outside_changed;
        if totals.first_outside.is_none() {
            totals.first_outside = one.first_outside;
        }
    }
}

pub(super) fn flush_trace(phase: &str) {
    if !trace_enabled() {
        return;
    }
    let Ok(mut trace) = TRACE.try_lock() else { return };
    let frame = FRAME.load(Relaxed);
    let Trace { windows, omitted } = std::mem::take(&mut *trace);
    drop(trace);
    for ((base, bytes, id), t) in windows {
        eprintln!("oldwolf raw root writeback | frame={frame} phase={phase} copy={id} window={base:#x}+{bytes:#x} prefixes={} seeded={} declared={} examined={} changed={} unchanged={} baseline_mismatch={} published={} published_with_preseed={} published_equal_preseed={} outside_compared={} outside_changed={} first_outside={:#x?}",
            t.prefixes, t.seeded, t.declared, t.examined, t.changed, t.unchanged, t.baseline_mismatch, t.published,
            t.published_with_preseed, t.equal_preseed, t.outside_compared, t.outside_changed, t.first_outside);
    }
    if omitted != 0 {
        eprintln!("oldwolf raw root trace overflow | frame={frame} omitted_prefixes={omitted}");
    }
}
