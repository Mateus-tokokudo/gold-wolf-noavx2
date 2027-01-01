use std::ptr;

use super::{Device, List, ViewHeap, output, validate_creation};
use crate::com::{self, HResult, Header, Iid, Ref, Table, This, guid};
use anyhow::{Context, Result, ensure};

pub(super) const IID: Iid = guid(
    0xc54a6b66,
    0x72df,
    0x4ee8,
    [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
);

#[repr(C)]
pub(super) struct Signature {
    header: Header,
    device: Ref<Device>,
    layout: Layout,
}

static METHODS: Table<8> = {
    let mut t = com::base::<Signature, 8, 9>();
    t[7] = parent as *const ();
    Table(t)
};

// SAFETY: Signature starts with Header and uses only METHODS.
unsafe impl com::Object for Signature {
    const IIDS: &'static [Iid] = &[IID];

    fn matches_table(table: *const *const ()) -> bool {
        table == METHODS.0.as_ptr()
    }
}

pub(super) unsafe fn belongs_to(root: This, device: &Device) -> bool {
    unsafe { Ref::<Signature>::borrow_raw(root) }
        .is_some_and(|signature| ptr::eq(&*signature.device, device))
}

unsafe extern "system" fn parent(this: This, iid: *const Iid, out: *mut This) -> HResult {
    let signature = unsafe { &*this.cast::<Signature>() };
    let device = (&*signature.device as *const Device).cast_mut().cast();
    unsafe { com::query::<Device>(device, iid, out) }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Class {
    Srv,
    Uav,
    Cbv,
    Sampler,
}

#[derive(Debug)]
struct Range {
    class: Class,
    register: u32,
    space: u32,
    count: u32,
    offset: u32,
    descriptors_volatile: bool,
}

/// The ranges of a descriptor table, and what every draw asks of them.
struct TableRanges {
    ranges: Vec<Range>,
    known: Option<Known>,
}

/// Worked out once per signature (`OLDWOLF_ROOT_TABLES=1`): tables have up to some hundred ranges,
/// and each draw went through all of them for each entry its programs use.
struct Known {
    /// Of each entry, the first range that has it.
    classes: Box<[Option<Class>]>,
    /// [`Bound::indexed_table`] for [`INDEXED`] entries: the span, and the entries shaders may write.
    span: u32,
    written: Box<[(u32, u32)]>,
}

const INDEXED: u32 = super::bindless::DYNAMIC_SPAN;

impl std::ops::Deref for TableRanges {
    type Target = [Range];

    fn deref(&self) -> &[Range] {
        &self.ranges
    }
}

impl TableRanges {
    fn new(ranges: Vec<Range>, know: bool) -> Self {
        let known = know.then(|| {
            let end = ranges.iter().map(|r| r.offset.saturating_add(r.count)).max().unwrap_or(0).min(1024);
            let mut written: Vec<(u32, u32)> = Vec::new();
            let span = written_entries(&ranges, INDEXED, |first, count| match written.last_mut() {
                Some((start, known)) if *start + *known == first => *known += count,
                _ => written.push((first, count)),
            });
            Known { classes: (0..end).map(|k| entry_class(&ranges, k)).collect(), span, written: written.into() }
        });
        Self { ranges, known }
    }
}

fn root_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_ROOT_TABLES").is_some_and(|v| v == "1"))
}

fn entry_class(ranges: &[Range], k: u32) -> Option<Class> {
    ranges.iter().find_map(|r| {
        let rel = k.checked_sub(r.offset)?;
        (r.count == u32::MAX || rel < r.count).then_some(r.class)
    })
}

fn view_span(ranges: &[Range], cap: u32) -> u32 {
    ranges
        .iter()
        .filter(|r| !matches!(r.class, Class::Sampler))
        .map(|r| r.offset.saturating_add(r.count.min(cap)))
        .max()
        .unwrap_or(0)
        .min(cap)
}

fn written_entries(ranges: &[Range], cap: u32, mut written: impl FnMut(u32, u32)) -> u32 {
    let span = view_span(ranges, cap);
    let end = |range: &Range| if range.count == u32::MAX { span } else { range.offset.saturating_add(range.count).min(span) };
    for (index, range) in ranges.iter().enumerate() {
        let (first, last) = (range.offset, end(range));
        if range.class != Class::Uav || first >= last {
            continue;
        }
        // An entry is of the first range that has it.
        if ranges[..index].iter().any(|other| other.offset < last && end(other) > first) {
            (first..last)
                .filter(|&entry| !ranges[..index].iter().any(|other| other.offset <= entry && entry < end(other)))
                .for_each(|entry| written(entry, 1));
        } else {
            written(first, last - first);
        }
    }
    span
}

enum Param {
    Table(TableRanges),
    Constants {
        register: u32,
        space: u32,
        count: u32,
    },
    Address {
        class: Class,
        register: u32,
        space: u32,
    },
}

struct Layout {
    params: Vec<(u32, Param)>,
    serialized: Box<[u8]>,
}

fn word(bytes: &[u8], index: usize) -> Result<u32> {
    let end = index.checked_add(4).context("word offset overflow")?;
    let value = bytes.get(index..end).context("truncated root signature")?;
    Ok(u32::from_le_bytes(value.try_into().unwrap()))
}

fn table(bytes: &[u8], start: usize, count: usize, stride: usize) -> Result<&[u8]> {
    let end = start
        .checked_add(count.checked_mul(stride).context("table size overflow")?)
        .context("table end overflow")?;
    bytes
        .get(start..end)
        .context("truncated root signature table")
}

fn rts0(bytes: &[u8]) -> Result<&[u8]> {
    ensure!(
        bytes.starts_with(b"DXBC") && word(bytes, 24)? as usize == bytes.len(),
        "invalid DXBC root signature container"
    );
    let parts = table(bytes, 32, word(bytes, 28)? as usize, 4)?;
    let mut found = None;
    for i in (0..parts.len()).step_by(4) {
        let at = word(parts, i)? as usize;
        let part = table(bytes, at, 1, 8)?;
        if &part[..4] == b"RTS0" {
            ensure!(found.is_none(), "duplicate RTS0 chunks");
            found = Some(table(bytes, at + 8, word(part, 4)? as usize, 1)?);
        }
    }
    found.context("DXBC container lacks an RTS0 chunk")
}

fn decode(bytes: &[u8]) -> Result<Layout> {
    decode_payload(rts0(bytes)?)
}

pub(super) fn check_capture(bytes: &[u8]) -> Result<()> {
    if !bytes.is_empty() {
        decode_payload(bytes)?;
    }
    Ok(())
}

// The creation ABI keeps the signature live through the call. Store the
// RTS0 payload including ranges and static samplers, never COM pointers.
pub(super) unsafe fn with_payload(root: This, f: impl FnOnce(&[u8])) {
    if let Some(sig) = unsafe { Ref::<Signature>::borrow_raw(root) } {
        f(&sig.layout.serialized);
    } else {
        f(&[]);
    }
}

fn decode_payload(bytes: &[u8]) -> Result<Layout> {
    let version = word(bytes, 0)?;
    ensure!(
        (1..=3).contains(&version),
        "unsupported root signature version {version}"
    );
    let count = word(bytes, 4)? as usize;
    ensure!(count <= 64, "root signature exceeds 64 parameters");
    let params = table(bytes, word(bytes, 8)? as usize, count, 12)?;
    // Qualify the static sampler records; shader pipeline layouts consume
    // their values separately when creating immutable samplers.
    table(
        bytes,
        word(bytes, 16)? as usize,
        word(bytes, 12)? as usize,
        if version >= 3 { 56 } else { 52 },
    )?;
    let mut result = Vec::with_capacity(count);
    for index in (0..params.len()).step_by(12) {
        let kind = word(params, index)?;
        let visibility = word(params, index + 4)?;
        let offset = word(params, index + 8)? as usize;
        let entry = match kind {
            0 => {
                let length = word(bytes, offset)? as usize;
                let stride = if version == 1 { 20 } else { 24 };
                let ranges = table(bytes, word(bytes, offset + 4)? as usize, length, stride)?;
                let mut result = Vec::with_capacity(length);
                let mut append = 0u64;
                for at in (0..ranges.len()).step_by(stride) {
                    let class = match word(ranges, at)? {
                        0 => Class::Srv,
                        1 => Class::Uav,
                        2 => Class::Cbv,
                        3 => Class::Sampler,
                        other => anyhow::bail!("unknown descriptor range type {other}"),
                    };
                    let count = word(ranges, at + 4)?;
                    let offset = word(ranges, at + stride - 4)?;
                    let offset = if offset == u32::MAX {
                        u32::try_from(append)?
                    } else {
                        offset
                    };
                    append = u64::from(offset) + u64::from(count);
                    result.push(Range {
                        class,
                        count,
                        offset,
                        register: word(ranges, at + 8)?,
                        space: word(ranges, at + 12)?,
                        descriptors_volatile: version == 1 || word(ranges, at + 16)? & 1 != 0,
                    });
                }
                Param::Table(TableRanges::new(result, root_tables()))
            }
            1 => Param::Constants {
                register: word(bytes, offset)?,
                space: word(bytes, offset + 4)?,
                count: word(bytes, offset + 8)?,
            },
            2..=4 => {
                if version >= 2 {
                    word(bytes, offset + 8)?;
                }
                Param::Address {
                    class: [Class::Cbv, Class::Srv, Class::Uav][(kind - 2) as usize],
                    register: word(bytes, offset)?,
                    space: word(bytes, offset + 4)?,
                }
            }
            other => anyhow::bail!("unknown root parameter type {other}"),
        };
        if let Param::Constants { count, .. } = entry {
            ensure!(count <= 64, "too many root constants");
        }
        result.push((visibility, entry));
    }
    Ok(Layout {
        params: result,
        serialized: bytes.into(),
    })
}

pub(super) unsafe extern "system" fn create(
    this: This,
    nodes: u32,
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if let Err(hr) = unsafe { validate_creation::<Signature>(iid, out) } {
        return hr;
    }
    let Some(device) = (unsafe { Ref::<Device>::borrow_raw(this) }) else {
        return com::INVALID_ARGUMENT;
    };
    if nodes > 1 || blob.is_null() || size == 0 || size > isize::MAX as usize {
        return com::INVALID_ARGUMENT;
    }
    let bytes = unsafe { std::slice::from_raw_parts(blob, size) };
    match decode(bytes) {
        Ok(layout) => unsafe {
            output(
                Signature {
                    header: Header::new(&METHODS),
                    device,
                    layout,
                },
                out,
            )
        },
        Err(error) => {
            eprintln!("oldwolf root signature rejected | {error:#}");
            com::INVALID_ARGUMENT
        }
    }
}

#[derive(Default, Clone)]
pub(super) struct Bound {
    signature: Option<Ref<Signature>>,
    bindings: Vec<Value>,
    spare_constants: Vec<u32>,
    epoch: u32,
}

#[derive(Clone, Copy)]
pub(in crate::direct) enum SnapBinding {
    Empty,
    Address(u64),
    Table(u64),
    Constant { start: u32, len: u8, written: u64 },
}

pub(in crate::direct) struct SnapRoot<'a> {
    pub(in crate::direct) signature: Option<&'a Signature>,
    pub(in crate::direct) bindings: &'a [SnapBinding],
    pub(in crate::direct) words: &'a [u32],
}

pub(in crate::direct) trait RootView {
    fn word_at(&self, slot: usize, word: usize) -> Option<u32>;
    fn address_at(&self, slot: usize) -> Option<u64>;
    fn table_at(&self, slot: usize) -> Option<u64>;
    fn address_class(&self, slot: usize) -> Option<Class>;
    fn table_entry_class(&self, slot: usize, k: u32) -> Option<Class>;
    fn indexed_table(&self, slot: usize, cap: u32, written: impl FnMut(u32, u32)) -> u32;
}

impl Signature {
    /// The same for signatures of the same content, also as two objects.
    pub(in crate::direct) fn identity(&self) -> usize {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut hash = DefaultHasher::new();
        self.layout.serialized.hash(&mut hash);
        hash.finish() as usize
    }

    #[cfg(test)]
    pub(in crate::direct) fn test_bench_signature(device: &Ref<Device>) -> Ref<Self> {
        let vs_table = TableRanges::new(
            vec![
                Range { class: Class::Cbv, register: 0, space: 0, count: 4, offset: 0, descriptors_volatile: false },
                Range { class: Class::Srv, register: 0, space: 0, count: 4, offset: 4, descriptors_volatile: false },
            ],
            true,
        );
        let ps_table = TableRanges::new(
            vec![
                Range { class: Class::Srv, register: 0, space: 0, count: 8, offset: 0, descriptors_volatile: false },
                Range { class: Class::Cbv, register: 0, space: 0, count: 4, offset: 8, descriptors_volatile: false },
                Range { class: Class::Uav, register: 0, space: 0, count: 2, offset: 12, descriptors_volatile: false },
            ],
            true,
        );
        let layout = Layout {
            params: vec![
                (0, Param::Constants { register: 0, space: 0, count: 8 }),
                (0, Param::Address { class: Class::Cbv, register: 1, space: 0 }),
                (0, Param::Address { class: Class::Srv, register: 2, space: 0 }),
                (0, Param::Table(vs_table)),
                (0, Param::Table(ps_table)),
            ],
            serialized: Box::new([0x42, 0x45, 0x4e, 0x43]),
        };
        let mut ptr: This = ptr::null_mut();
        let hr = unsafe {
            output(
                Signature {
                    header: Header::new(&METHODS),
                    device: device.clone(),
                    layout,
                },
                &mut ptr,
            )
        };
        assert_eq!(hr, com::OK);
        let sig = unsafe { Ref::<Signature>::borrow_raw(ptr) }.expect("bench signature");
        unsafe { com::release::<Signature>(ptr) };
        sig
    }
    /// What a draw of the city has: constants, two root buffers, a table for
    /// each stage and one large table all draws share.
    #[cfg(test)]
    pub(in crate::direct) fn test_drive_signature(device: &Ref<Device>) -> Ref<Self> {
        let range = |class, count, offset| Range { class, register: 0, space: 0, count, offset, descriptors_volatile: false };
        let vs_table = TableRanges::new(vec![range(Class::Cbv, 2, 0), range(Class::Srv, 6, 2)], true);
        let ps_table = TableRanges::new(vec![range(Class::Srv, 8, 0), range(Class::Cbv, 2, 8)], true);
        let all_table = TableRanges::new(vec![range(Class::Srv, 232, 0)], true);
        let layout = Layout {
            params: vec![
                (0, Param::Constants { register: 0, space: 0, count: 8 }),
                (0, Param::Address { class: Class::Cbv, register: 1, space: 0 }),
                (0, Param::Address { class: Class::Srv, register: 2, space: 0 }),
                (0, Param::Table(vs_table)),
                (0, Param::Table(ps_table)),
                (0, Param::Table(all_table)),
            ],
            serialized: Box::new([0x44, 0x52, 0x49, 0x56]),
        };
        let mut ptr: This = ptr::null_mut();
        let signature = Signature { header: Header::new(&METHODS), device: device.clone(), layout };
        // SAFETY: a place for one object, as from the title.
        let hr = unsafe { output(signature, &mut ptr) };
        assert_eq!(hr, com::OK);
        let sig = unsafe { Ref::<Signature>::borrow_raw(ptr) }.expect("drive signature");
        unsafe { com::release::<Signature>(ptr) };
        sig
    }

    fn param(&self, slot: usize) -> Option<&Param> {
        self.layout.params.get(slot).map(|(_, param)| param)
    }

    fn address_class(&self, slot: usize) -> Option<Class> {
        match self.param(slot)? {
            Param::Address { class, .. } => Some(*class),
            _ => None,
        }
    }

    fn table_entry_class(&self, slot: usize, k: u32) -> Option<Class> {
        let Param::Table(table) = self.param(slot)? else {
            return None;
        };
        match table.known.as_ref().and_then(|known| known.classes.get(k as usize)) {
            Some(class) => *class,
            None => entry_class(table, k),
        }
    }

    fn indexed_table(&self, slot: usize, cap: u32, mut written: impl FnMut(u32, u32)) -> u32 {
        let Some(Param::Table(table)) = self.param(slot) else { return 0 };
        match &table.known {
            Some(known) if cap == INDEXED => {
                known.written.iter().for_each(|&(first, count)| written(first, count));
                known.span
            }
            _ => written_entries(table, cap, written),
        }
    }
}

impl RootView for SnapRoot<'_> {
    #[inline]
    fn word_at(&self, slot: usize, word: usize) -> Option<u32> {
        match *self.bindings.get(slot)? {
            SnapBinding::Constant { start, len, written }
                if word < usize::from(len) && written.checked_shr(u32::try_from(word).ok()?)? & 1 != 0 =>
            {
                self.words.get(start as usize + word).copied()
            }
            _ => None,
        }
    }

    #[inline]
    fn address_at(&self, slot: usize) -> Option<u64> {
        match *self.bindings.get(slot)? {
            SnapBinding::Address(address) => Some(address),
            _ => None,
        }
    }

    #[inline]
    fn table_at(&self, slot: usize) -> Option<u64> {
        match *self.bindings.get(slot)? {
            SnapBinding::Table(base) => Some(base),
            _ => None,
        }
    }

    #[inline]
    fn address_class(&self, slot: usize) -> Option<Class> {
        self.signature?.address_class(slot)
    }

    #[inline]
    fn table_entry_class(&self, slot: usize, k: u32) -> Option<Class> {
        self.signature?.table_entry_class(slot, k)
    }

    #[inline]
    fn indexed_table(&self, slot: usize, cap: u32, written: impl FnMut(u32, u32)) -> u32 {
        self.signature.map_or(0, |sig| sig.indexed_table(slot, cap, written))
    }
}

#[derive(Clone)]
enum Value {
    Empty,
    Address(u64),
    Table(u64),
    Constant { data: Vec<u32>, written: u64 },
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Resolved<'a> {
    Table {
        base: u64,
        index: u32,
        volatile: bool,
    },
    Constant(&'a [u32]),
    Address(u64),
}

impl Bound {
    // The same bindings are read by legacy calls, by snapshots and by an
    // eager draw immediately after a native one.
    pub(super) fn engine_bind(
        &mut self,
        signature: Option<&Ref<Signature>>,
        tables: &[crate::title_look::native_draws::inputs::Table; 4],
        addresses: [u64; 4],
        roots: Option<&crate::title_look::native_draws::RootValues>,
    ) -> bool {
        let Some(sig) = signature.or(self.signature.as_ref()) else {
            return false;
        };
        let param = |slot: usize| sig.layout.params.get(slot).map(|p| &p.1);
        for (table, address) in tables.iter().zip(addresses) {
            if table.layout == 0 {
                continue;
            }
            if !matches!(param(table.slot), Some(Param::Table(_)))
                || (table.dirty && address == 0)
                || (!table.dirty && self.table_at(table.slot).is_none())
            {
                return false;
            }
        }
        if let Some(values) = roots {
            if let Some((slot, words)) = &values.constants
                && !matches!(param(*slot),Some(Param::Constants{count,..}) if *count>0 && *count<=64 && !words.is_empty())
            {
                return false;
            }
            if values
                .addresses
                .iter()
                .any(|&(slot, _)| !matches!(param(slot), Some(Param::Address { .. })))
            {
                return false;
            }
        }
        if let Some(sig) = signature {
            self.set_signature(Some(sig.clone()));
        }
        let mut changed = false;
        for (table, address) in tables.iter().zip(addresses) {
            if table.dirty && self.table_at(table.slot) != Some(address) {
                self.bindings[table.slot] = Value::Table(address);
                changed = true;
            }
        }
        if let Some(values) = roots {
            for &(slot, address) in &values.addresses {
                if self.address_at(slot) != Some(address) {
                    self.bindings[slot] = Value::Address(address);
                    changed = true;
                }
            }
            if let Some((slot, words)) = &values.constants {
                let Some(Param::Constants { count, .. }) = self.kind(*slot) else {
                    return false;
                };
                let n = *count as usize;
                let entry = &mut self.bindings[*slot];
                if matches!(entry, Value::Empty) {
                    let mut data = std::mem::take(&mut self.spare_constants);
                    data.clear();
                    data.resize(n, 0);
                    *entry = Value::Constant { data, written: 0 };
                }
                let Value::Constant { data, written } = entry else {
                    return false;
                };
                let len = words.len().min(n);
                data[..len].copy_from_slice(&words[..len]);
                *written |= u64::MAX >> (64 - len);
                changed = true;
            }
        }
        if changed {
            self.epoch = self.epoch.wrapping_add(1);
        }
        true
    }

    fn set_signature(&mut self, signature: Option<Ref<Signature>>) {
        if self
            .signature
            .as_ref()
            .zip(signature.as_ref())
            .is_some_and(|(a, b)| ptr::eq(&**a, &**b) || a.layout.serialized == b.layout.serialized)
        {
            if !self
                .signature
                .as_ref()
                .zip(signature.as_ref())
                .is_some_and(|(a, b)| ptr::eq(&**a, &**b))
            {
                self.epoch = self.epoch.wrapping_add(1);
            }
            self.signature = signature;
            return;
        }
        self.epoch = self.epoch.wrapping_add(1);
        if crate::title_look::native_draws::active() {
            for value in &mut self.bindings {
                if let Value::Constant {data,..}=value && data.capacity()>self.spare_constants.capacity(){
                    self.spare_constants=std::mem::take(data);
                }
            }
        }
        self.bindings.clear();
        if let Some(root) = &signature {
            self.bindings
                .resize_with(root.layout.params.len(), || Value::Empty);
        }
        self.signature = signature;
    }

    pub(in crate::direct) fn epoch(&self) -> u32 {
        self.epoch
    }

    pub(in crate::direct) fn snapshot_into(
        &self,
        holds: &super::held::Holds,
        entries: &mut Vec<SnapBinding>,
        words: &mut Vec<u32>,
        mut on_address: impl FnMut(u64),
    ) -> (Option<super::held::Held<Ref<Signature>>>, u32, u8) {
        let sig = self.signature.as_ref().map(|s| holds.of(s));
        let start = entries.len() as u32;
        let len = self.bindings.len().min(u8::MAX as usize);
        entries.reserve(len);
        for value in self.bindings.iter().take(len) {
            let snap = match value {
                Value::Empty => SnapBinding::Empty,
                Value::Address(addr) => {
                    if *addr != 0 {
                        on_address(*addr);
                    }
                    SnapBinding::Address(*addr)
                }
                Value::Table(base) => SnapBinding::Table(*base),
                Value::Constant { data, written } => {
                    let w_start = words.len() as u32;
                    let w_len = data.len().min(64);
                    words.extend_from_slice(&data[..w_len]);
                    SnapBinding::Constant { start: w_start, len: w_len as u8, written: *written }
                }
            };
            entries.push(snap);
        }
        (sig, start, len as u8)
    }

    fn kind(&self, index: usize) -> Option<&Param> {
        self.signature
            .as_ref()?
            .layout
            .params
            .get(index)
            .map(|(_, param)| param)
    }

    pub(super) fn lut_table(&self) -> Option<(u64, [bool; 4])> {
        let index = 1;
        match (self.bindings.get(index)?, self.kind(index)?) {
            (Value::Table(base), Param::Table(ranges)) => {
                let classes = [Class::Srv, Class::Uav, Class::Cbv, Class::Cbv];
                let mut volatile = [false; 4];
                for (slot, class) in classes.into_iter().enumerate() {
                    let offset = slot as u32;
                    let range = ranges.iter().find(|range| {
                        range.class == class
                            && offset
                                .checked_sub(range.offset)
                                .is_some_and(|i| i < range.count)
                    })?;
                    volatile[slot] = range.descriptors_volatile;
                }
                Some((*base, volatile))
            }
            _ => None,
        }
    }

    pub(super) fn table_descriptor(
        &self,
        slot: usize,
        offset: u32,
        class: Class,
    ) -> Option<(u64, bool)> {
        let Value::Table(base) = self.bindings.get(slot)? else {
            return None;
        };
        let Param::Table(ranges) = self.kind(slot)? else {
            return None;
        };
        let stride = super::descriptors::stride(u32::from(class == Class::Sampler))?;
        let range = ranges.iter().find(|range| {
            range.class == class
                && offset
                    .checked_sub(range.offset)
                    .is_some_and(|index| index < range.count)
        })?;
        Some((
            base.checked_add(u64::from(offset) * stride)?,
            range.descriptors_volatile,
        ))
    }

    /// The table at `slot` for a program that indexes it itself: how many
    /// entries count as used (an unbounded range up to `cap`), and which of them shaders may write.
    pub(super) fn indexed_table(&self, slot: usize, cap: u32, mut written: impl FnMut(u32, u32)) -> u32 {
        let Some(Param::Table(table)) = self.kind(slot) else { return 0 };
        match &table.known {
            Some(known) if cap == INDEXED => {
                known.written.iter().for_each(|&(first, count)| written(first, count));
                known.span
            }
            _ => written_entries(table, cap, written),
        }
    }

    pub(super) fn validation_table_span(&self, slot: usize, dynamic: bool, cap: u32) -> u32 {
        match self.kind(slot) {
            Some(Param::Table(ranges)) => ranges.iter()
                .filter(|range| dynamic || range.class == Class::Sampler)
                .map(|range| range.offset.saturating_add(range.count).min(cap))
                .max().unwrap_or(0),
            _ => 0,
        }
    }

    /// The table base (descriptor handle) bound at root parameter `slot`.
    pub(super) fn table_at(&self, slot: usize) -> Option<u64> {
        match self.bindings.get(slot)? {
            Value::Table(base) => Some(*base),
            _ => None,
        }
    }

    /// The root buffer address bound at root parameter `slot`.
    pub(super) fn address_at(&self, slot: usize) -> Option<u64> {
        match self.bindings.get(slot)? {
            Value::Address(address) => Some(*address),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(super) fn test_set_address(&mut self, slot: usize, address: u64) {
        if self.bindings.len() <= slot {
            self.bindings.resize_with(slot + 1, || Value::Empty);
        }
        self.bindings[slot] = Value::Address(address);
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Expected descriptor class for a root buffer parameter (`Cbv`, `Srv`, `Uav`).
    pub(super) fn address_class(&self, slot: usize) -> Option<Class> {
        match self.kind(slot)? {
            Param::Address { class, .. } => Some(*class),
            _ => None,
        }
    }

    /// Expected descriptor class for entry offset `k` inside descriptor table root parameter `slot`.
    pub(super) fn table_entry_class(&self, slot: usize, k: u32) -> Option<Class> {
        let Param::Table(table) = self.kind(slot)? else {
            return None;
        };
        match table.known.as_ref().and_then(|known| known.classes.get(k as usize)) {
            Some(class) => *class,
            None => entry_class(table, k),
        }
    }

    pub(super) fn word_at(&self, slot: usize, word: usize) -> Option<u32> {
        match self.bindings.get(slot)? {
            Value::Constant { data, written }
                if written.checked_shr(u32::try_from(word).ok()?)? & 1 != 0 =>
            {
                data.get(word).copied()
            }
            _ => None,
        }
    }

    fn invalidate_tables(&mut self) {
        let mut changed = false;
        for value in &mut self.bindings {
            if matches!(value, Value::Table(_)) {
                *value = Value::Empty;
                changed = true;
            }
        }
        if changed {
            self.epoch = self.epoch.wrapping_add(1);
        }
    }

    pub(super) fn resolve(
        &self,
        class: Class,
        register: u32,
        space: u32,
        visibility: u32,
    ) -> Option<Resolved<'_>> {
        let root = self.signature.as_ref()?;
        for ((stage, param), value) in root.layout.params.iter().zip(&self.bindings) {
            if *stage != 0 && *stage != visibility {
                continue;
            }
            match (param, value) {
                (Param::Table(ranges), Value::Table(base)) => {
                    if let Some((index, volatile)) = ranges.iter().find_map(|range| {
                        let relative = register.checked_sub(range.register)?;
                        (range.class == class && range.space == space && relative < range.count)
                            .then(|| {
                                range
                                    .offset
                                    .checked_add(relative)
                                    .map(|index| (index, range.descriptors_volatile))
                            })
                            .flatten()
                    }) {
                        return Some(Resolved::Table {
                            base: *base,
                            index,
                            volatile,
                        });
                    }
                }
                (
                    Param::Constants {
                        register: r,
                        space: s,
                        ..
                    },
                    Value::Constant { data, .. },
                ) if class == Class::Cbv && (register, space) == (*r, *s) => {
                    return Some(Resolved::Constant(data));
                }
                (
                    Param::Address {
                        class: c,
                        register: r,
                        space: s,
                    },
                    Value::Address(address),
                ) if (class, register, space) == (*c, *r, *s) => {
                    return Some(Resolved::Address(*address));
                }
                _ => {}
            }
        }
        None
    }
}

impl RootView for Bound {
    #[inline]
    fn word_at(&self, slot: usize, word: usize) -> Option<u32> {
        Bound::word_at(self, slot, word)
    }

    #[inline]
    fn address_at(&self, slot: usize) -> Option<u64> {
        Bound::address_at(self, slot)
    }

    #[inline]
    fn table_at(&self, slot: usize) -> Option<u64> {
        Bound::table_at(self, slot)
    }

    #[inline]
    fn address_class(&self, slot: usize) -> Option<Class> {
        Bound::address_class(self, slot)
    }

    #[inline]
    fn table_entry_class(&self, slot: usize, k: u32) -> Option<Class> {
        Bound::table_entry_class(self, slot, k)
    }

    #[inline]
    fn indexed_table(&self, slot: usize, cap: u32, written: impl FnMut(u32, u32)) -> u32 {
        Bound::indexed_table(self, slot, cap, written)
    }
}

pub(super) unsafe extern "system" fn set_heaps(this: This, count: u32, heaps: *const This) {
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    let result = (|| -> Option<[Option<Ref<ViewHeap>>; 2]> {
        if state.closed || count > 2 || (count != 0 && heaps.is_null()) {
            return None;
        }
        let mut next = [None, None];
        for index in 0..count as usize {
            let heap = unsafe { Ref::<ViewHeap>::borrow_raw(heaps.add(index).read()) }?;
            let kind = heap.desc.kind as usize;
            if kind >= next.len()
                || heap.desc.flags & 1 == 0
                || next[kind].is_some()
                || !ptr::eq(&*heap.device, &*list.device)
            {
                return None;
            }
            next[kind] = Some(heap);
        }
        Some(next)
    })();
    if let Some(next) = result {
        let raw = |heap: &Option<Ref<ViewHeap>>| heap.as_ref().map_or(0, |heap| heap.start);
        if next
            .iter()
            .zip(&state.bound_heaps)
            .any(|(a, b)| raw(a) != raw(b))
        {
            for bound in &mut state.roots {
                bound.invalidate_tables();
            }
            state.bound_heaps = next;
            state.heaps_epoch = state.heaps_epoch.wrapping_add(1);
        }
    } else {
        state.error = Some(com::INVALID_ARGUMENT);
    }
}

pub(super) unsafe extern "system" fn set_signature<const GRAPHICS: bool>(
    this: This,
    signature: This,
) {
    let list = unsafe { &*this.cast::<List>() };
    let record = unsafe { Ref::<Signature>::borrow_raw(signature) };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed
        || (!signature.is_null()
            && record
                .as_ref()
                .is_none_or(|root| !ptr::eq(&*root.device, &*list.device)))
    {
        state.error = Some(com::INVALID_ARGUMENT);
    } else {
        state.roots[usize::from(GRAPHICS)].set_signature(record);
    }
}

pub(super) unsafe extern "system" fn set_table<const GRAPHICS: bool>(
    this: This,
    index: u32,
    address: u64,
) {
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    let index = index as usize;
    let bound = usize::from(GRAPHICS);
    if !state.closed
        && let Some(Param::Table(ranges)) = state.roots[bound].kind(index)
    {
        let kind = usize::from(
            ranges
                .first()
                .is_some_and(|range| range.class == Class::Sampler),
        );
        if let Some(heap) = &state.bound_heaps[kind]
            && address.checked_sub(heap.start).is_some_and(|offset| {
                let stride = super::descriptors::stride(kind as u32).unwrap();
                offset.is_multiple_of(stride) && offset / stride < u64::from(heap.desc.count)
            })
        {
            state.roots[bound].bindings[index] = Value::Table(address);
            state.roots[bound].epoch = state.roots[bound].epoch.wrapping_add(1);
            return;
        }
    }
    state.error = Some(com::INVALID_ARGUMENT);
}

pub(super) unsafe extern "system" fn set_constants<const GRAPHICS: bool>(
    this: This,
    index: u32,
    count: u32,
    values: *const u32,
    offset: u32,
) {
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    let index = index as usize;
    let closed = state.closed;
    let bound = &mut state.roots[usize::from(GRAPHICS)];
    if !closed
        && let Some(Param::Constants { count: defined, .. }) = bound.kind(index)
        && (count == 0 || !values.is_null())
    {
        let defined = *defined;
        // Console middleware (e.g. XboxBvhBuilder) may pass a padded struct
        // wider than the root parameter's declared dword count; write the
        // defined prefix and ignore trailing dwords without poisoning the list.
        let write_count = defined.saturating_sub(offset).min(count);
        if write_count != 0 {
            let slot = &mut bound.bindings[index];
            if matches!(slot, Value::Empty) {
                *slot = Value::Constant {
                    data: vec![0; defined as usize],
                    written: 0,
                };
            }
            if let Value::Constant { data, written } = slot {
                let source = unsafe { std::slice::from_raw_parts(values, write_count as usize) };
                let start = offset as usize;
                data[start..start + write_count as usize].copy_from_slice(source);
                *written |= (u64::MAX >> (64 - write_count)) << offset;
                bound.epoch = bound.epoch.wrapping_add(1);
            }
        }
    } else {
        state.error = Some(com::INVALID_ARGUMENT);
    }
}

pub(super) unsafe extern "system" fn set_constant<const GRAPHICS: bool>(
    this: This,
    index: u32,
    value: u32,
    offset: u32,
) {
    unsafe { set_constants::<GRAPHICS>(this, index, 1, &value, offset) };
}

pub(super) unsafe extern "system" fn set_address<const GRAPHICS: bool, const KIND: u32>(
    this: This,
    index: u32,
    value: u64,
) {
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    let closed = state.closed;
    let index = index as usize;
    let bound = &mut state.roots[usize::from(GRAPHICS)];
    if !closed
        && let Some(Param::Address { class, .. }) = bound.kind(index)
        && *class == [Class::Cbv, Class::Srv, Class::Uav][KIND as usize]
    {
        bound.bindings[index] = Value::Address(value);
        bound.epoch = bound.epoch.wrapping_add(1);
    } else {
        state.error = Some(com::INVALID_ARGUMENT);
    }
}

pub(super) unsafe fn verify(device: This, list: &List, heap: &ViewHeap) -> Result<()> {
    let bytes = crate::binding::root_fixture()?;
    type Create =
        unsafe extern "system" fn(This, u32, *const u8, usize, *const Iid, *mut This) -> HResult;
    type SetSignature = unsafe extern "system" fn(This, This);
    type SetHeaps = unsafe extern "system" fn(This, u32, *const This);
    type SetTable = unsafe extern "system" fn(This, u32, u64);
    type SetConstants = unsafe extern "system" fn(This, u32, u32, *const u32, u32);
    type SetAddress = unsafe extern "system" fn(This, u32, u64);
    let raw = (list as *const List).cast_mut().cast();
    let heap_raw = (heap as *const ViewHeap).cast_mut().cast();
    unsafe {
        let create: Create = super::abi_method(device, 16);
        let mut signature = ptr::null_mut();
        let hr = create(device, 0, bytes.as_ptr(), bytes.len(), &IID, &mut signature);
        ensure!(
            hr == com::OK && !signature.is_null(),
            "create root signature {hr:#x}"
        );
        let set_root: SetSignature = super::abi_method(raw, 34);
        set_root(raw, signature);
        com::release::<Signature>(signature);
        let heaps: SetHeaps = super::abi_method(raw, 32);
        let table: SetTable = super::abi_method(raw, 36);
        let values: SetConstants = super::abi_method(raw, 40);
        let address: SetAddress = super::abi_method(raw, 44);
        heaps(raw, 1, &heap_raw);
        table(raw, 0, heap.start);
        values(raw, 1, 2, [11u32, 17].as_ptr(), 1);
        address(raw, 2, 0x45_0000_0000);
    }
    let state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    ensure!(state.error.is_none(), "root ABI recorded an error");
    let bindings = &state.roots[1];
    ensure!(
        bindings.resolve(Class::Cbv, 6, 2, 5)
            == Some(Resolved::Table {
                base: heap.start,
                index: 4,
                volatile: false,
            })
            && bindings.resolve(Class::Cbv, 8, 0, 5) == Some(Resolved::Constant(&[0, 11, 17, 0]))
            && bindings.resolve(Class::Srv, 7, 0, 1) == Some(Resolved::Address(0x45_0000_0000))
            && state.roots[0].resolve(Class::Srv, 7, 0, 0).is_none(),
        "root ABI produced incorrect per-stage register bindings"
    );
    println!(
        "oldwolf root bindings verified | descriptor-table offset, inline constants and GPU address"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is worked out once says the same as going through the ranges.
    #[test]
    fn known_tables_say_what_their_ranges_say() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |below: u32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % u64::from(below)) as u32
        };
        for _ in 0..3000 {
            let ranges = (0..next(20))
                .map(|_| Range {
                    class: [Class::Srv, Class::Uav, Class::Uav, Class::Cbv, Class::Sampler][next(5) as usize],
                    register: 0,
                    space: 0,
                    count: if next(9) == 0 { u32::MAX } else { next(40) },
                    offset: if next(9) == 0 { next(2000) } else { next(300) },
                    descriptors_volatile: false,
                })
                .collect::<Vec<_>>();
            let list = |table: &TableRanges| {
                let mut entries = Vec::new();
                let known = table.known.as_ref().unwrap();
                known.written.iter().for_each(|&(first, count)| entries.extend(first..first + count));
                entries.sort_unstable();
                (known.span, entries)
            };
            let table = TableRanges::new(ranges, true);
            let mut entries = Vec::new();
            let span = written_entries(&table, INDEXED, |first, count| entries.extend(first..first + count));
            entries.sort_unstable();
            assert_eq!(list(&table), (span, entries));
            let known = table.known.as_ref().unwrap();
            for k in 0..known.classes.len() as u32 {
                assert_eq!(known.classes[k as usize], entry_class(&table, k));
            }
        }
    }

    #[test]
    fn snapshot_preserves_bindings_after_bound_mutates() {
        let mut bound = Bound::default();
        bound.bindings = vec![
            Value::Table(0x7000_0020),
            Value::Constant { data: vec![0, 11, 17, 99], written: 0b0110 },
            Value::Address(0x45_0000_0000),
            Value::Empty,
        ];
        bound.epoch = 3;

        let holds = super::super::held::Holds::with(true);
        let mut entries = Vec::new();
        let mut words = Vec::new();
        let mut seen_addresses = Vec::new();
        let (_sig, start, len) = bound.snapshot_into(&holds, &mut entries, &mut words, |addr| {
            seen_addresses.push(addr);
        });
        assert_eq!((start, len), (0, 4));
        assert_eq!(seen_addresses, [0x45_0000_0000]);

        // Simulate the title mutating root arguments immediately after recording.
        bound.bindings[0] = Value::Table(0x9999_0000);
        bound.bindings[1] = Value::Constant { data: vec![1, 2, 3, 4], written: 0b1111 };
        bound.test_set_address(2, 0xDEAD_BEEF_0000);
        assert_eq!(bound.epoch(), 4);

        let snap = SnapRoot {
            signature: None,
            bindings: &entries[start as usize..start as usize + usize::from(len)],
            words: &words,
        };
        assert_eq!(RootView::table_at(&snap, 0), Some(0x7000_0020));
        assert_eq!(RootView::word_at(&snap, 1, 0), None);
        assert_eq!(RootView::word_at(&snap, 1, 1), Some(11));
        assert_eq!(RootView::word_at(&snap, 1, 2), Some(17));
        assert_eq!(RootView::word_at(&snap, 1, 3), None);
        assert_eq!(RootView::address_at(&snap, 2), Some(0x45_0000_0000));
        assert_eq!(RootView::address_at(&snap, 3), None);
    }
}
