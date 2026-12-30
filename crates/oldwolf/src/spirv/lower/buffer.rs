//! Buffer instructions (MUBUF): title memory by device address.
//!
//! A descriptor gives base, size in bytes and stride: a table slot's record
//! (dwords 0-1 address, 2 size, 3 stride), or a root buffer the code built a
//! descriptor around (size and stride from the dwords it set). The byte
//! address is base + soffset + offset + voffset (offen) + vindex * stride
//! (idxen). Out of range, loads read 0 and stores and atomics do nothing,
//! as on the console: an access past the end goes to the base instead and
//! its result is dropped, so no lane reads or writes outside the buffer.

use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// GFX10 MTBUF format number -> channel bit widths (from LSB up) and numeric conversion.
fn buffer_format(format: u8) -> Option<(&'static [u32], Numeric)> {
    use Numeric::*;
    const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WIDE: &[Numeric] = &[Uint, Sint, Float];
    const FAMILIES: [(&[u32], &[Numeric]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),
        (&[10, 11, 11], ALL),
        (&[2, 10, 10, 10], NORM),
        (&[10, 10, 10, 2], NORM),
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    let mut n = usize::from(format.checked_sub(1)?);
    for (bits, numerics) in FAMILIES {
        if n < numerics.len() {
            return Some((bits, numerics[n]));
        }
        n -= numerics.len();
    }
    None
}

/// What a buffer access needs of its descriptor.
pub(super) struct Buf {
    pub base: Id,
    pub size: Id,
    pub stride: Id,
}

// owstamp:skip-begin owstamp:skip-v2-begin
/// Zeros at the start of the guard page (`direct::bindless`: a 4 KiB page
/// with addresses in its last bytes).
#[allow(dead_code)]
pub(super) const GUARD_ZEROS: u64 = 4096 - 64;

/// A byte offset in a buffer: `lane + own`.
#[derive(Clone, Copy)]
pub(super) struct At {
    pub lane: Id,
    pub own: u32,
}

/// A buffer as a descriptor of set 1 (`crate::buffer_views`). The driver makes
/// scalar and offset loads of those, and only flat ones of addresses.
#[derive(Clone, Copy)]
pub(super) struct View {
    index: Id,
    /// Of a root buffer: its first byte in the window it is in, a multiple
    /// of 16, or [`NOWHERE`]. A table's buffer has a descriptor of its own.
    start: Option<Id>,
    /// The bytes of a descriptor the program makes of a root buffer; the
    /// others end where their memory does, or have no end.
    size: Option<u32>,
    stride: Option<Id>,
}

/// An offset no window reaches: loads give 0 there and stores do nothing.
pub(super) const NOWHERE: u32 = 0xFFFF_0000;

/// What a view is read and written as.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Element {
    Byte,
    Short,
    Dword,
    /// Four dwords at a multiple of 16.
    Row,
    /// This many dwords (2 to 4) from any dword on: an array whose elements
    /// overlap.
    Run(u8),
}

fn atomic_op(name: &str) -> Option<u16> {
    Some(match name {
        "add" => op::ATOMIC_I_ADD,
        "sub" => op::ATOMIC_I_SUB,
        "and" => op::ATOMIC_AND,
        "or" => op::ATOMIC_OR,
        "xor" => op::ATOMIC_XOR,
        "umin" => op::ATOMIC_U_MIN,
        "umax" => op::ATOMIC_U_MAX,
        "smin" => op::ATOMIC_S_MIN,
        "smax" => op::ATOMIC_S_MAX,
        "swap" => op::ATOMIC_EXCHANGE,
        "cmpswap" => op::ATOMIC_COMPARE_EXCHANGE,
        _ => return None,
    })
}

impl Element {
    fn bytes(self) -> u32 {
        match self {
            Element::Byte => 1,
            Element::Short => 2,
            Element::Dword => 4,
            Element::Row => 16,
            Element::Run(_) => 4,
        }
    }
}

// owstamp:skip-end owstamp:skip-v2-end
impl L<'_> {
    pub(super) fn buf(&mut self, src: &Source) -> Result<Buf, Why> {
        // owstamp:skip-begin owstamp:skip-v2-begin
        if super::super::fast_part("buf") {
            return self.buf_with_stride(src, true);
        }
        // owstamp:skip-end owstamp:skip-v2-end
        match src {
            Source::Built { address, bits, words } => {
                let base = self.root_address(address)?;
                let size = self.m.const_u32(words[0]);
                let stride = self.m.const_u32(bits >> 16 & 0x3FFF);
                Ok(Buf { base, size, stride })
            }
            _ => {
                let mut nu = false;
                let (slot, _, _) = self
                    .resource_slot(src, &mut nu)
                    .map_err(|_| "a buffer descriptor from elsewhere")?;
                let (lo, hi) = (self.record(slot, 0), self.record(slot, 1));
                let base = self.join64(lo, hi);
                let size = self.record(slot, 2);
                let stride = self.record(slot, 3);
                Ok(Buf { base, size, stride })
            }
        }
    }

        // owstamp:skip-begin owstamp:skip-v2-begin
    pub(super) fn buf_with_stride(&mut self, src: &Source, need_stride: bool) -> Result<Buf, Why> {
        match src {
            Source::Built { address, bits, words } => {
                let base = self.root_address(address)?;
                let size = self.m.const_u32(words[0]);
                let stride = self.m.const_u32(bits >> 16 & 0x3FFF);
                Ok(Buf { base, size, stride })
            }
            _ => {
                let mut nu = false;
                let (slot, _, _) = self
                    .resource_slot(src, &mut nu)
                    .map_err(|_| "a buffer descriptor from elsewhere")?;
                let lbl = self.m.cur_label;
                let top = lbl == self.cur_top_label;
                let (base, size) = if let Some(entries) = self.buf_cache.get(&slot)
                    && let Some(&(_, _, _, b, sz, _)) =
                        entries.iter().find(|&&(db, dl, dt, _, _, _)| self.def_dominates(db, dl, dt))
                {
                    (b, sz)
                } else {
                    let (lo, hi) = (self.record(slot, 0), self.record(slot, 1));
                    let b = self.join64(lo, hi);
                    let sz = self.record(slot, 2);
                    let zero64 = self.m.constant(self.t.u64, 0);
                    let nn = self.bin(op::I_NOT_EQUAL, self.t.bool, b, zero64);
                    self.buf_cache.entry(slot).or_default().push((self.cur, lbl, top, b, sz, nn));
                    self.non_null_cache.entry(b).or_default().push((self.cur, lbl, top, nn));
                    (b, sz)
                };
                let stride = if need_stride {
                    if let Some(entries) = self.stride_cache.get(&slot)
                        && let Some(&(_, _, _, s)) =
                            entries.iter().find(|&&(db, dl, dt, _)| self.def_dominates(db, dl, dt))
                    {
                        s
                    } else {
                        let s = self.record(slot, 3);
                        self.stride_cache.entry(slot).or_default().push((self.cur, lbl, top, s));
                        s
                    }
                } else {
                    self.m.const_u32(0)
                };
                Ok(Buf { base, size, stride })
            }
        }
    }

    pub(super) fn non_null_base(&mut self, base: Id) -> Id {
        if let Some(entries) = self.non_null_cache.get(&base)
            && let Some(&(_, _, _, nn)) =
                entries.iter().find(|&&(db, dl, dt, _)| self.def_dominates(db, dl, dt))
        {
            return nn;
        }
        let lbl = self.m.cur_label;
        let top = lbl == self.cur_top_label;
        let zero64 = self.m.constant(self.t.u64, 0);
        let nn = self.bin(op::I_NOT_EQUAL, self.t.bool, base, zero64);
        self.non_null_cache.entry(base).or_default().push((self.cur, lbl, top, nn));
        nn
    }

    /// The buffer `src` in set 1 (`fast_part("v4")`). None where it can differ
    /// by lane or has a form with no descriptor: those go by address.
    pub(super) fn view(&mut self, src: &Source) -> Result<Option<View>, Why> {
        if !super::super::fast_part("v4") {
            return Ok(None);
        }
        if let Source::Built { address, bits, words } = src {
            let Some(view) = self.root_view(address.param)? else { return Ok(None) };
            let start = view.start.unwrap();
            let start = self.offset_of(start, address)?;
            let stride = self.m.const_u32(bits >> 16 & 0x3FFF);
            return Ok(Some(View { start: Some(start), size: Some(words[0]), stride: Some(stride), ..view }));
        }
        let mut non_uniform = false;
        let (index, _, _) = self
            .resource_slot(src, &mut non_uniform)
            .map_err(|_| "a buffer descriptor from elsewhere")?;
        Ok((!non_uniform).then_some(View { index, start: None, size: None, stride: None }))
    }

    /// The buffer of the root descriptor `param` in set 1.
    pub(super) fn root_view(&mut self, param: usize) -> Result<Option<View>, Why> {
        if !super::super::fast_part("v4") || !super::super::root_windows() {
            return Ok(None);
        }
        let Some(&e) = self.native.layout.get(param) else { return Ok(None) };
        if e.root != RootType::Descriptor {
            return Ok(None);
        }
        let index = self.root_window(e, 0)?;
        let start = self.root_window(e, 1)?;
        self.m.set_low_zeros(start, 4);
        Ok(Some(View { index, start: Some(start), size: None, stride: None }))
    }

    /// `base` plus the constant and computed parts of `a`.
    pub(super) fn offset_of(&mut self, base: Id, a: &Address) -> Result<Id, Why> {
        let mut off = base;
        for d in [a.dynamic, a.dynamic2].into_iter().flatten() {
            let d = self.u32_of(d)?;
            off = self.bin(op::I_ADD, self.t.u32, off, d);
        }
        if a.offset != 0 {
            let by = self.m.const_u32(a.offset);
            off = self.bin(op::I_ADD, self.t.u32, off, by);
        }
        Ok(off)
    }

    fn view_offset(&mut self, inst: &Inst, view: View) -> Result<At, Why> {
        let Fields::Buffer { idxen, .. } = &inst.fields else { unreachable!() };
        let stride = match view.stride {
            _ if !*idxen => 0,
            Some(stride) => stride,
            None => {
                if super::super::fast_part("buf")
                    && let Some(entries) = self.stride_cache.get(&view.index)
                    && let Some(&(_, _, _, s)) =
                        entries.iter().find(|&&(db, dl, dt, _)| self.def_dominates(db, dl, dt))
                {
                    s
                } else {
                    let s = self.record(view.index, 3);
                    if super::super::fast_part("buf") {
                        let lbl = self.m.cur_label;
                        let top = lbl == self.cur_top_label;
                        self.stride_cache.entry(view.index).or_default().push((self.cur, lbl, top, s));
                    }
                    s
                }
            }
        };
        self.lane_offset(inst, stride)
    }

    fn view_variable(&mut self, element: Element, shared: bool) -> (Id, Id) {
        if let Some(&v) = self.view_variables.get(&(element, shared)) {
            return v;
        }
        self.m.capability(5302); // RuntimeDescriptorArray
        self.m.capability(30); // StorageBufferArrayDynamicIndexing
        let ty = self.element_type(element);
        let block = match self.view_blocks.get(&element) {
            Some(&block) => block,
            None if element == Element::Dword => self.m.ty_words_struct(),
            None => {
                let array = self.m.declare(op::TYPE_RUNTIME_ARRAY, &[ty]);
                self.m.decorate(array, &[ARRAY_STRIDE, element.bytes()]);
                let block = self.m.declare(op::TYPE_STRUCT, &[array]);
                self.m.decorate(block, &[BLOCK]);
                self.m.member_decorate(block, 0, &[OFFSET, 0]);
                block
            }
        };
        self.view_blocks.insert(element, block);
        let all = self.m.ty(Type::RuntimeArray(block));
        let pointer = self.m.ty(Type::Pointer(STORAGE_BUFFER, all));
        let variable = self.m.variable(pointer, STORAGE_BUFFER);
        self.m.decorate(variable, &[DESCRIPTOR_SET, 1]);
        self.m.decorate(variable, &[BINDING, 0]);
        if shared {
            self.m.decorate(variable, &[20]); // Aliased
        } else {
            self.m.decorate(variable, &[NON_WRITABLE]);
            self.m.decorate(variable, &[19]); // Restrict
        }
        self.interface.push(variable);
        let one = self.m.ty(Type::Pointer(STORAGE_BUFFER, ty));
        self.view_variables.insert((element, shared), (variable, one));
        (variable, one)
    }

    fn element_type(&mut self, element: Element) -> Id {
        match element {
            Element::Byte => self.small(8),
            Element::Short => self.small(16),
            Element::Dword => self.t.u32,
            Element::Row | Element::Run(4) => self.t.uvec4,
            Element::Run(3) => self.t.uvec3,
            Element::Run(_) => self.t.uvec2,
        }
    }

    fn view_index(&mut self, view: View, at: At, bytes: u32, element: Element) -> (Id, u32) {
        let u = self.t.u32;
        let (mut lane, mut own) = (at.lane, at.own);
        if let Some(size) = view.size {
            let start = view.start.unwrap();
            let end = own + bytes;
            let nowhere = self.m.const_u32(NOWHERE);
            if size >= NOWHERE + 0x8000 {
                if let Some(constant) = self.m.constant_value(lane)
                    && constant + u64::from(end) <= 0x8000
                {
                    return self.element_index(start, own + constant as u32, element);
                }
                let most = self.bin(op::I_SUB, u, nowhere, start);
                let lane = self.m.ext(u, glsl::UMIN, &[lane, most]);
                let lane = self.bin(op::I_ADD, u, start, lane);
                return self.element_index(lane, own, element);
            }
            let to = self.bin(op::I_ADD, u, start, lane);
            lane = if size < end {
                nowhere
            } else {
                let count = self.m.const_u32(size - end + 1);
                let inside = self.bin(op::U_LESS_THAN, self.t.bool, lane, count);
                self.m.value(op::SELECT, u, &[inside, to, nowhere])
            };
        } else {
            if let Some(constant) = self.m.constant_value(lane) {
                own = own.wrapping_add(constant as u32);
                lane = self.m.const_u32(0);
            }
            if let Some(start) = view.start {
                lane = if self.m.constant_value(lane).is_some() { start } else { self.bin(op::I_ADD, u, start, lane) };
            }
        }
        self.element_index(lane, own, element)
    }

    fn element_index(&mut self, mut lane: Id, mut own: u32, element: Element) -> (Id, u32) {
        let u = self.t.u32;
        let unit = element.bytes();
        if own % unit != 0 {
            let by = self.m.const_u32(own % unit);
            lane = self.bin(op::I_ADD, u, lane, by);
            own -= own % unit;
        }
        if unit > 1 {
            lane = match self.m.constant_value(lane) {
                Some(lane) => self.m.const_u32(lane as u32 / unit),
                None => {
                    let by = self.m.const_u32(unit.trailing_zeros());
                    self.bin(op::SHIFT_RIGHT_LOGICAL, u, lane, by)
                }
            };
        }
        (lane, own / unit)
    }

    fn view_pointer(&mut self, view: View, element: Element, shared: bool, index: Id, own: u32) -> Id {
        let (variable, one) = self.view_variable(element, shared);
        let index = match self.m.constant_value(index) {
            Some(index) => self.m.const_u32((index as u32).wrapping_add(own)),
            None if own == 0 => index,
            None => {
                let by = self.m.const_u32(own);
                self.bin(op::I_ADD, self.t.u32, index, by)
            }
        };
        let zero = self.m.const_u32(0);
        self.m.value(op::ACCESS_CHAIN, one, &[variable, view.index, zero, index])
    }

    /// Bit k: the program reads what `inst` loads into register `at(k)`.
    pub(super) fn wanted(&self, inst: &Inst, n: u32, at: impl Fn(u8) -> Reg) -> u32 {
        (0..n).filter(|&k| {
            inst.write(at(k as u8)).is_some_and(|v| self.live.vals.contains(&v))
        }).fold(0, |bits, k| bits | 1 << k)
    }

    /// `n` dwords at `at` of `view`, 0 outside.
    pub(super) fn view_words(&mut self, view: View, at: At, n: u32, wave: bool, wanted: u32) -> Vec<Id> {
        let u = self.t.u32;
        let shared = !wave && !self.constant_memory;
        let rows = wave && n % 4 == 0 && at.own % 16 == 0 && self.m.low_zero_bits(at.lane) >= 4
            && view.start.is_none_or(|start| self.m.low_zero_bits(start) >= 4);
        if rows {
            let (index, own) = self.view_index(view, at, 4 * n, Element::Row);
            let mut words = Vec::with_capacity(n as usize);
            for row in 0..n / 4 {
                let p = self.view_pointer(view, Element::Row, shared, index, own + row);
                let loaded = self.m.value(op::LOAD, self.t.uvec4, &[p]);
                words.extend((0..4).map(|i| self.m.value(op::COMPOSITE_EXTRACT, u, &[loaded, i])));
            }
            return words;
        }
        let (index, own) = self.view_index(view, at, 4 * n, Element::Dword);
        let mut words = Vec::with_capacity(n as usize);
        while (words.len() as u32) < n {
            let k = words.len() as u32;
            let mut run = match (wanted >> k) & 0xF & ((1 << (n - k).min(4)) - 1) {
                next if next & 1 != 0 => 32 - next.leading_zeros(),
                _ => 1,
            };
            if wave && run == 3 && n - k >= 4 {
                run = 4;
            }
            let element = if run == 1 { Element::Dword } else { Element::Run(run as u8) };
            let p = self.view_pointer(view, element, shared, index, own + k);
            let ty = self.element_type(element);
            let loaded = self.m.value(op::LOAD, ty, &[p]);
            if run == 1 {
                words.push(loaded);
            } else {
                words.extend((0..run).map(|i| self.m.value(op::COMPOSITE_EXTRACT, u, &[loaded, i])));
            }
        }
        words
    }

    pub(super) fn view_small(&mut self, view: View, at: At, bits: u32, signed: bool) -> Id {
        let element = if bits == 8 { Element::Byte } else { Element::Short };
        let (index, own) = self.view_index(view, at, bits / 8, element);
        let shared = !self.constant_memory;
        let p = self.view_pointer(view, element, shared, index, own);
        let ty = self.element_type(element);
        let loaded = self.m.value(op::LOAD, ty, &[p]);
        self.m.value(if signed { op::S_CONVERT } else { op::U_CONVERT }, self.t.u32, &[loaded])
    }

    fn view_store(&mut self, view: View, at: At, vals: &[Id], bits: u32, guard: Option<Id>) {
        let element = match bits {
            8 => Element::Byte,
            16 => Element::Short,
            _ => Element::Dword,
        };
        let merge = guard.map(|guard| self.begin_if(guard));
        let (index, own) = self.view_index(view, at, bits / 8 * vals.len() as u32, element);
        for (k, &val) in vals.iter().enumerate() {
            let val = match element {
                Element::Dword => val,
                _ => {
                    let ty = self.element_type(element);
                    self.m.value(op::U_CONVERT, ty, &[val])
                }
            };
            let p = self.view_pointer(view, element, true, index, own + k as u32);
            self.m.emit(op::STORE, &[p, val]);
        }
        if let Some(merge) = merge {
            self.end_if(merge);
        }
    }

    fn lane_offset(&mut self, inst: &Inst, stride: Id) -> Result<At, Why> {
        let Fields::Buffer { addr, soffset, offset, offen, idxen, .. } = &inst.fields else { unreachable!() };
        let u = self.t.u32;
        let mut parts = Vec::new();
        let mut regs = 0..0;
        if let Operand::Vector { reg, dwords } = addr {
            regs = *reg..*reg + *dwords as u8;
        }
        if *idxen {
            let v = regs.next().and_then(|r| inst.read(Reg::V(r))).ok_or("a buffer index")?;
            let index = self.u32_of(v)?;
            parts.push(self.bin(op::I_MUL, u, index, stride));
        }
        if *offen {
            let v = regs.next().and_then(|r| inst.read(Reg::V(r))).ok_or("a buffer offset")?;
            parts.push(self.u32_of(v)?);
        }
        if !matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128)) {
            parts.push(self.operand(inst, soffset)?);
        }
        let lane = match parts.into_iter().reduce(|a, b| self.bin(op::I_ADD, u, a, b)) {
            Some(lane) => lane,
            None => self.m.const_u32(0),
        };
        Ok(At { lane, own: u32::from(*offset) })
    }

    fn within(&mut self, buf: &Buf, at: At, bytes: u32) -> Option<Id> {
        self.inside(buf.size, Some(buf.base), at, bytes)
    }

    fn inside(&mut self, size: Id, base: Option<Id>, at: At, bytes: u32) -> Option<Id> {
        let (u, bt) = (self.t.u32, self.t.bool);
        let constant = self.m.constant_value(at.lane);
        let end = u64::from(at.own) + u64::from(bytes) + constant.unwrap_or(0);
        if end > u64::from(u32::MAX) || self.m.constant_value(size).is_some_and(|size| size < end) {
            return None;
        }
        let size = match base {
            Some(base) => {
                let zero = self.m.const_u32(0);
                let some = self.non_null_base(base);
                self.m.value(op::SELECT, u, &[some, size, zero])
            }
            None => size,
        };
        if constant.is_some() {
            let need = self.m.const_u32(end as u32);
            return Some(self.bin(op::U_GREATER_THAN_EQUAL, bt, size, need));
        }
        let before = self.m.const_u32(end as u32 - 1);
        let top = self.m.ext(u, glsl::UMAX, &[size, before]);
        let count = self.bin(op::I_SUB, u, top, before);
        Some(self.bin(op::U_LESS_THAN, bt, at.lane, count))
    }

    fn place(&mut self, base: Id, at: At, unit: u32) -> Id {
        let (u, wide) = (self.t.u32, self.t.u64);
        let bits = unit.trailing_zeros();
        let (mut lane, mut own) = (at.lane, at.own);
        if let Some(constant) = self.m.constant_value(lane) {
            lane = self.m.const_u32((constant as u32).wrapping_add(own));
            own = 0;
        } else if own % unit != 0 {
            let by = self.m.const_u32(own);
            lane = self.bin(op::I_ADD, u, lane, by);
            own = 0;
        }
        if self.m.low_zero_bits(lane) < bits {
            let mask = self.m.const_u32(!(unit - 1));
            lane = self.bin(op::BITWISE_AND, u, lane, mask);
        }
        let mut base = base;
        if own != 0 {
            let by = self.m.constant(wide, u64::from(own));
            base = self.bin(op::I_ADD, wide, base, by);
        }
        let lane = self.m.value(op::U_CONVERT, wide, &[lane]);
        self.bin(op::I_ADD, wide, base, lane)
    }

    fn or_zeros(&mut self, at: Id, inside: Option<Id>) -> Id {
        let guard = *self.read_guard.get_or_insert_with(|| self.m.id());
        match inside {
            Some(inside) => self.m.value(op::SELECT, self.t.u64, &[inside, at, guard]),
            None => guard,
        }
    }

    fn whole_ptr(&mut self, ty: Id, at: Id, writes: bool) -> Id {
        let (block, value) = match self.whole_pointers.get(&(ty, writes)) {
            Some(&t) => t,
            None => {
                let st = self.m.declare(op::TYPE_STRUCT, &[ty]);
                self.m.decorate(st, &[2]); // Block
                self.m.member_decorate(st, 0, &[35, 0]); // Offset
                if !writes && self.constant_memory {
                    self.m.member_decorate(st, 0, &[NON_WRITABLE]);
                }
                let t = (self.m.ty(Type::Pointer(PHYSICAL, st)), self.m.ty(Type::Pointer(PHYSICAL, ty)));
                self.whole_pointers.insert((ty, writes), t);
                t
            }
        };
        let zero = self.m.const_u32(0);
        let p = self.m.value(op::CONVERT_U_TO_PTR, block, &[at]);
        self.m.value(op::ACCESS_CHAIN, value, &[p, zero])
    }

    fn small(&mut self, bits: u32) -> Id {
        self.m.capability(if bits == 8 { 4448 } else { 4433 });
        self.m.extension(if bits == 8 { "SPV_KHR_8bit_storage" } else { "SPV_KHR_16bit_storage" });
        self.m.ty(Type::Int(bits, false))
    }

    fn lean_words(&mut self, buf: &Buf, at: At, n: u32) -> Vec<Id> {
        let inside = self.within(buf, at, 4 * n);
        let at = self.place(buf.base, at, 4);
        let at = self.or_zeros(at, inside);
        self.words_at(at, n)
    }

    pub(super) fn wave_words(&mut self, buf: &Buf, off: Id, n: u32) -> Vec<Id> {
        let guard = *self.read_guard.get_or_insert_with(|| self.m.id());
        let Some(inside) = self.within(buf, At { lane: off, own: 0 }, 4 * n) else { return self.words_at(guard, n) };
        let base = self.m.value(op::SELECT, self.t.u64, &[inside, buf.base, guard]);
        let off = match self.m.constant_value(off) {
            Some(at) if at + u64::from(4 * n) <= GUARD_ZEROS => off,
            _ => {
                let zero = self.m.const_u32(0);
                self.m.value(op::SELECT, self.t.u32, &[inside, off, zero])
            }
        };
        let at = self.place(base, At { lane: off, own: 0 }, 4);
        self.words_at(at, n)
    }

    fn lean_small(&mut self, buf: &Buf, at: At, bits: u32, signed: bool) -> Id {
        let inside = self.within(buf, at, bits / 8);
        let at = self.place(buf.base, at, bits / 8);
        let at = self.or_zeros(at, inside);
        let ty = self.small(bits);
        let p = self.whole_ptr(ty, at, false);
        let loaded = self.m.value(op::LOAD, ty, &[p, ALIGNED, bits / 8]);
        self.m.value(if signed { op::S_CONVERT } else { op::U_CONVERT }, self.t.u32, &[loaded])
    }

    fn lean_store(&mut self, buf: &Buf, at: At, vals: &[Id], bits: u32, guard: Option<Id>) {
        let Some(inside) = self.within(buf, at, bits / 8 * vals.len() as u32) else { return };
        let run = match guard {
            Some(g) => self.bin(op::LOGICAL_AND, self.t.bool, g, inside),
            None => inside,
        };
        let merge = self.begin_if(run);
        let (ty, value) = match *vals {
            [v] if bits < 32 => {
                let ty = self.small(bits);
                (ty, self.m.value(op::U_CONVERT, ty, &[v]))
            }
            [v] => (self.t.u32, v),
            _ => {
                let ty = self.m.vec(self.t.u32, vals.len() as u32);
                (ty, self.m.value(op::COMPOSITE_CONSTRUCT, ty, vals))
            }
        };
        let at = self.place(buf.base, at, bits / 8);
        let p = self.whole_ptr(ty, at, true);
        self.m.emit(op::STORE, &[p, value, ALIGNED, bits / 8]);
        self.end_if(merge);
    }

    fn view_access(&mut self, inst: &Inst, b: usize, i: usize, src: &Source) -> Result<bool, Why> {
        let Fields::Buffer { data, cache, .. } = &inst.fields else { unreachable!() };
        let name = inst.name();
        let rest = name.strip_prefix("buffer_").ok_or(name)?;
        let (loads, rest) = match (rest.strip_prefix("load_"), rest.strip_prefix("store_")) {
            (Some(rest), _) => (true, rest),
            (_, Some(rest)) => (false, rest),
            _ => {
                let Some(o) = rest.strip_prefix("atomic_").and_then(atomic_op) else { return Ok(false) };
                return self.view_atomic(inst, b, i, src, o, cache.glc);
            }
        };
        let (n, bits) = match rest {
            "dword" => (1, 32),
            "dwordx2" => (2, 32),
            "dwordx3" => (3, 32),
            "dwordx4" => (4, 32),
            "ubyte" | "sbyte" | "byte" => (1, 8),
            "ushort" | "sshort" | "short" => (1, 16),
            _ => return Ok(false),
        };
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err("buffer data outside VGPRs");
        };
        let Some(view) = self.view(src)? else { return Ok(false) };
        let at = self.view_offset(inst, view)?;
        let guard = self.guard(b, i)?;
        if loads {
            let words = match bits {
                32 => {
                    let wanted = self.wanted(inst, n, |k| Reg::V(reg + k));
                    self.view_words(view, at, n, false, wanted)
                }
                _ => vec![self.view_small(view, at, bits, rest.starts_with('s'))],
            };
            for (k, w) in words.into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u8), w, guard)?;
            }
        } else {
            let mut vals = Vec::new();
            for k in 0..n {
                let v = inst.read(Reg::V(reg + k as u8)).ok_or("buffer store data")?;
                vals.push(self.u32_of(v)?);
            }
            self.view_store(view, at, &vals, bits, guard);
        }
        Ok(true)
    }

    fn view_atomic(&mut self, inst: &Inst, b: usize, i: usize, src: &Source, o: u16, returns: bool) -> Result<bool, Why> {
        let Fields::Buffer { data, .. } = &inst.fields else { unreachable!() };
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err("buffer data outside VGPRs");
        };
        let Some(view) = self.view(src)? else { return Ok(false) };
        let u = self.t.u32;
        let read = |l: &mut Self, reg: u8| {
            let v = inst.read(Reg::V(reg)).ok_or("atomic data")?;
            l.u32_of(v)
        };
        let x = read(self, reg)?;
        let compare = if o == op::ATOMIC_COMPARE_EXCHANGE { Some(read(self, reg + 1)?) } else { None };
        let at = self.view_offset(inst, view)?;
        let size = match view.size {
            Some(size) => self.m.const_u32(size),
            None => self.record(view.index, 2),
        };
        let inside = self.inside(size, None, at, 4).unwrap_or_else(|| self.m.const_bool(false));
        let run = match self.guard(b, i)? {
            Some(guard) => self.bin(op::LOGICAL_AND, self.t.bool, guard, inside),
            None => inside,
        };
        let header = self.m.cur_label;
        let merge = self.begin_if(run);
        let (index, own) = self.view_index(view, at, 4, Element::Dword);
        let p = self.view_pointer(view, Element::Dword, true, index, own);
        let (scope, sem) = (self.m.const_u32(1), self.m.const_u32(0));
        let old = match compare {
            Some(c) => self.m.value(o, u, &[p, scope, sem, sem, x, c]),
            None => self.m.value(o, u, &[p, scope, sem, x]),
        };
        let then = self.m.cur_label;
        self.end_if(merge);
        if returns {
            let value = self.m.value(op::PHI, u, &[old, then, x, header]);
            self.write(inst, Reg::V(reg), value, None)?;
        }
        Ok(true)
    }

    // owstamp:skip-end owstamp:skip-v2-end
    /// Guarded PhysicalStorageBuffer read from a raw 64-bit GPU address (`MEMORY`).
    /// Addresses below `0x10000` (null/uninitialized or code-relative) are never
    /// dereferenced as PSB pointers (reading `code_word` if `has_getpc`, else 0).
    pub(super) fn load_words_raw_address(&mut self, addr: Id, n: u32) -> Result<Vec<Id>, Why> {
        let u = self.t.u32;
        let bt = self.t.bool;
        let zero = self.m.const_u32(0);
        let min_bda = self.m.constant(self.t.u64, 0x1_0000);
        let valid = self.bin(op::U_GREATER_THAN_EQUAL, bt, addr, min_bda);
        let header = self.m.cur_label;
        let merge = self.begin_if(valid);
        let mut loaded = Vec::with_capacity(n as usize);
        for k in 0..n {
            let off = self.m.const_u32(4 * k);
            loaded.push(self.load_dword(addr, off));
        }
        let then_lbl = self.m.cur_label;
        self.end_if(merge);
        // Emit every OpPhi at the very start of `merge` before any non-OpPhi.
        let mut out: Vec<Id> = (0..n as usize)
            .map(|k| self.m.value(op::PHI, u, &[loaded[k], then_lbl, zero, header]))
            .collect();
        if self.has_getpc {
            let v2 = self.m.value(op::BITCAST, self.t.uvec2, &[addr]);
            let lo = self.m.value(op::COMPOSITE_EXTRACT, u, &[v2, 0]);
            for (k, val) in out.iter_mut().enumerate() {
                let off = if k == 0 {
                    lo
                } else {
                    let kk = self.m.const_u32(4 * k as u32);
                    self.bin(op::I_ADD, u, lo, kk)
                };
                if let Ok(cw) = self.code_word(off) {
                    *val = self.m.value(op::SELECT, u, &[valid, *val, cw]);
                }
            }
        }
        Ok(out)
    }

    /// A pointer to the dword at byte `off` of `base`.
    fn dword_ptr(&mut self, base: Id, off: Id) -> Id {
        let u = self.t.u32;
        let ptr = self.m.value(op::CONVERT_U_TO_PTR, self.t.psb_words, &[base]);
        let k2 = self.m.const_u32(2);
        let index = self.bin(op::SHIFT_RIGHT_LOGICAL, u, off, k2);
        let zero = self.m.const_u32(0);
        self.m.value(op::ACCESS_CHAIN, self.t.psb_u32, &[ptr, zero, index])
    }

    fn load_dword(&mut self, base: Id, off: Id) -> Id {
        let p = self.dword_ptr(base, off);
        let id = self.m.id();
        self.m.emit(op::LOAD, &[self.t.u32, id, p, ALIGNED, 4]);
        id
    }

    fn texel_var(&mut self, storage: bool) -> (Id, Id, Id) {
        let idx = usize::from(storage);
        if let Some(v) = self.texels[idx] {
            return v;
        }
        if storage {
            self.m.capability(47); // ImageBuffer
            self.m.capability(55); // StorageImageReadWithoutFormat
            self.m.capability(56); // StorageImageWriteWithoutFormat
        } else {
            self.m.capability(46); // SampledBuffer
        }
        self.m.capability(5302); // RuntimeDescriptorArray
        let image = self.m.ty(Type::Image(
            self.t.f32,
            5, // Dim::Buffer
            0,
            0,
            0,
            if storage { 2 } else { 1 },
            0, // ImageFormat::Unknown
        ));
        let arr = self.m.ty(Type::RuntimeArray(image));
        let ptr = self.m.ty(Type::Pointer(UNIFORM_CONSTANT, arr));
        let var = self.m.variable(ptr, UNIFORM_CONSTANT);
        self.m.decorate(var, &[DESCRIPTOR_SET, 0]);
        self.m.decorate(var, &[BINDING, if storage { BINDING_TEXEL_STORAGE } else { BINDING_TEXEL_SAMPLED }]);
        self.interface.push(var);
        let elem = self.m.ty(Type::Pointer(UNIFORM_CONSTANT, image));
        self.texels[idx] = Some((var, elem, image));
        (var, elem, image)
    }

    fn texel_slot(&mut self, src: &Source, non_uniform: &mut bool) -> Result<(Id, bool), Why> {
        let (slot, uav, _) = self
            .resource_slot(src, non_uniform)
            .map_err(|_| "a typed buffer descriptor from elsewhere")?;
        Ok((slot, uav))
    }

    /// Descriptor-format typed buffer load/store via Vulkan texel buffers.
    fn typed_buffer(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Buffer { data, addr, soffset, offset, offen, idxen, .. } = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        let d16 = name.contains("_d16_");
        let store = name.starts_with("buffer_store_");
        let load = name.starts_with("buffer_load_");
        if !store && !load {
            return Err(name);
        }
        let count: u32 = match name.rsplit('_').next() {
            Some("x") => 1,
            Some("xy") => 2,
            Some("xyz") => 3,
            Some("xyzw") => 4,
            _ => return Err(name),
        };
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err("buffer data outside VGPRs");
        };
        let site = (b, i);
        let src = self.descriptor(site, Role::Resource).cloned().ok_or("an untracked buffer")?;
        let mut non_uniform = false;
        let (slot, used_uav) = self.texel_slot(&src, &mut non_uniform)?;
        let storage = store || used_uav;

        let u = self.t.u32;
        let mut regs = Vec::new();
        if let Operand::Vector { reg: areg, dwords } = addr {
            regs.extend((0..*dwords).map(|k| areg + k));
        }
        let mut next = 0;
        let mut idx = if *idxen {
            let r = *regs.get(next).ok_or("a buffer index")?;
            next += 1;
            let v = inst.read(Reg::V(r)).ok_or("a buffer index")?;
            self.u32_of(v)?
        } else {
            self.m.const_u32(0)
        };
        let has_soff = !matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128));
        if *offset != 0 || *offen || has_soff {
            let mut byte_off = self.m.const_u32(u32::from(*offset));
            if has_soff {
                let s = self.operand(inst, soffset)?;
                byte_off = self.bin(op::I_ADD, u, byte_off, s);
            }
            if *offen {
                let r = *regs.get(next).ok_or("a buffer offset")?;
                let v = inst.read(Reg::V(r)).ok_or("a buffer offset")?;
                let o = self.u32_of(v)?;
                byte_off = self.bin(op::I_ADD, u, byte_off, o);
            }
            let stride = self.record(slot, 3);
            let zero = self.m.const_u32(0);
            let one = self.m.const_u32(1);
            let nz = self.bin(op::I_NOT_EQUAL, self.t.bool, stride, zero);
            let safe_stride = self.m.value(op::SELECT, u, &[nz, stride, one]);
            let extra = self.bin(op::U_DIV, u, byte_off, safe_stride);
            idx = self.bin(op::I_ADD, u, idx, extra);
        }

        let (var, elem, ity) = self.texel_var(storage);
        let ptr = self.m.value(op::ACCESS_CHAIN, elem, &[var, slot]);
        let img = self.m.value(op::LOAD, ity, &[ptr]);
        if non_uniform {
            self.decorate_non_uniform(slot, ptr, if storage { 5308 } else { 5307 });
            self.m.decorate_non_uniform_id(img);
        }
        let guard = self.guard(b, i)?;

        if store {
            let mut ch = Vec::with_capacity(4);
            if d16 {
                let d16_kind = super::d16_int_fix().then(|| self.record(slot, 5));
                let zf = self.m.const_f32(0.0);
                let pairs = count.div_ceil(2);
                for p in 0..2u32 {
                    if p < pairs {
                        let v = inst.read(Reg::V(reg + p as u8)).ok_or("buffer store data")?;
                        let raw = self.u32_of(v)?;
                        let (c0, c1) = self.unpack_d16_pair(raw, d16_kind);
                        ch.push(c0);
                        ch.push(if 2 * p + 1 < count { c1 } else { zf });
                    } else {
                        ch.push(zf);
                        ch.push(zf);
                    }
                }
            } else {
                for k in 0..4u32 {
                    if k < count {
                        let v = inst.read(Reg::V(reg + k as u8)).ok_or("buffer store data")?;
                        ch.push(self.f32_of(v)?);
                    } else {
                        ch.push(self.m.const_f32(0.0));
                    }
                }
            }
            let texel = self.m.value(op::COMPOSITE_CONSTRUCT, self.t.fvec4, &ch);
            let merge = guard.map(|g| self.begin_if(g));
            self.m.emit(op::IMAGE_WRITE, &[img, idx, texel]);
            if let Some(mg) = merge {
                self.end_if(mg);
            }
            return Ok(());
        }

        let texel = if storage {
            self.m.value(op::IMAGE_READ, self.t.fvec4, &[img, idx])
        } else {
            self.m.value(op::IMAGE_FETCH, self.t.fvec4, &[img, idx])
        };
        if d16 {
            let d16_kind = super::d16_int_fix().then(|| self.record(slot, 5));
            let zf = self.m.const_f32(0.0);
            let pairs = count.div_ceil(2);
            for p in 0..pairs {
                let c0 = self.m.value(op::COMPOSITE_EXTRACT, self.t.f32, &[texel, 2 * p]);
                let c1 = if 2 * p + 1 < count {
                    self.m.value(op::COMPOSITE_EXTRACT, self.t.f32, &[texel, 2 * p + 1])
                } else {
                    zf
                };
                let packed = self.pack_d16_pair(c0, c1, d16_kind);
                self.write(inst, Reg::V(reg + p as u8), packed, guard)?;
            }
        } else {
            for k in 0..count {
                let c = self.m.value(op::COMPOSITE_EXTRACT, self.t.f32, &[texel, k]);
                let x = self.as_u32(c);
                self.write(inst, Reg::V(reg + k as u8), x, guard)?;
            }
        }
        Ok(())
    }

    /// Unpack a 32-bit VGPR containing two 16-bit `d16` channels into two `f32`
    /// lane values suitable for `OpImageWrite`. When `kind` is `Some`, selects
    /// branchlessly between FP16 (`0`), zero-extended U16 (`1`), and sign-extended
    /// S16 (`2`) according to record word 5.
    pub(super) fn unpack_d16_pair(&mut self, raw: Id, kind: Option<Id>) -> (Id, Id) {
        let f = self.t.f32;
        let fvec2 = self.m.vec(f, 2);
        let pair = self.m.ext(fvec2, glsl::UNPACK_HALF_2X16, &[raw]);
        let f0 = self.m.value(op::COMPOSITE_EXTRACT, f, &[pair, 0]);
        let f1 = self.m.value(op::COMPOSITE_EXTRACT, f, &[pair, 1]);
        let Some(kind) = kind else {
            return (f0, f1);
        };
        let u = self.t.u32;
        let b = self.t.bool;
        let mask = self.m.const_u32(0xFFFF);
        let k0 = self.m.const_u32(0);
        let k1 = self.m.const_u32(1);
        let k2 = self.m.const_u32(2);
        let k16 = self.m.const_u32(16);
        let u0 = self.bin(op::BITWISE_AND, u, raw, mask);
        let u1 = self.bin(op::SHIFT_RIGHT_LOGICAL, u, raw, k16);
        let s0 = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[raw, k0, k16]);
        let s1 = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[raw, k16, k16]);
        let is_uint = self.bin(op::I_EQUAL, b, kind, k1);
        let is_sint = self.bin(op::I_EQUAL, b, kind, k2);
        let int0 = self.m.value(op::SELECT, u, &[is_sint, s0, u0]);
        let int1 = self.m.value(op::SELECT, u, &[is_sint, s1, u1]);
        let is_int = self.bin(op::LOGICAL_OR, b, is_uint, is_sint);
        let int0_f = self.m.value(op::BITCAST, f, &[int0]);
        let int1_f = self.m.value(op::BITCAST, f, &[int1]);
        let c0 = self.m.value(op::SELECT, f, &[is_int, int0_f, f0]);
        let c1 = self.m.value(op::SELECT, f, &[is_int, int1_f, f1]);
        (c0, c1)
    }

    /// Pack two `f32` channels extracted from `OpImageRead`/`Fetch`/`Gather`/`Sample`
    /// into one 32-bit `d16` VGPR. When `kind` is `Some`, selects branchlessly
    /// between FP16 (`0`), saturated U16 (`1`), and saturated S16 (`2`).
    pub(super) fn pack_d16_pair(&mut self, c0: Id, c1: Id, kind: Option<Id>) -> Id {
        let u = self.t.u32;
        let fvec2 = self.m.vec(self.t.f32, 2);
        let v2 = self.m.value(op::COMPOSITE_CONSTRUCT, fvec2, &[c0, c1]);
        let fp = self.m.ext(u, glsl::PACK_HALF_2X16, &[v2]);
        let Some(kind) = kind else {
            return fp;
        };
        let b = self.t.bool;
        let u0 = self.as_u32(c0);
        let u1 = self.as_u32(c1);
        let mask = self.m.const_u32(0xFFFF);
        let k1 = self.m.const_u32(1);
        let k2 = self.m.const_u32(2);
        let k16 = self.m.const_u32(16);
        let cu0 = self.m.ext(u, glsl::UMIN, &[u0, mask]);
        let cu1 = self.m.ext(u, glsl::UMIN, &[u1, mask]);
        let hi_u = self.bin(op::SHIFT_LEFT_LOGICAL, u, cu1, k16);
        let up = self.bin(op::BITWISE_OR, u, cu0, hi_u);

        let smin = self.m.const_u32((-32768i32) as u32);
        let smax = self.m.const_u32(32767);
        let cs0 = self.m.ext(u, glsl::SMAX, &[u0, smin]);
        let cs0 = self.m.ext(u, glsl::SMIN, &[cs0, smax]);
        let cs1 = self.m.ext(u, glsl::SMAX, &[u1, smin]);
        let cs1 = self.m.ext(u, glsl::SMIN, &[cs1, smax]);
        let lo_s = self.bin(op::BITWISE_AND, u, cs0, mask);
        let hi_s = self.bin(op::SHIFT_LEFT_LOGICAL, u, cs1, k16);
        let sp = self.bin(op::BITWISE_OR, u, lo_s, hi_s);

        let is_uint = self.bin(op::I_EQUAL, b, kind, k1);
        let is_sint = self.bin(op::I_EQUAL, b, kind, k2);
        let int_p = self.m.value(op::SELECT, u, &[is_sint, sp, up]);
        let is_int = self.bin(op::LOGICAL_OR, b, is_uint, is_sint);
        self.m.value(op::SELECT, u, &[is_int, int_p, fp])
    }

    /// Compile-time format `tbuffer_load_format_*` via raw device-address loads
    /// and direct unpacking (zero runtime format switch).
    fn tbuffer_load(&mut self, inst: &Inst, b: usize, i: usize, fmt: u8) -> Result<(), Why> {
        let Fields::Buffer { data, addr, soffset, offset, offen, idxen, .. } = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        if !name.starts_with("tbuffer_load_format_") {
            return Err(name);
        }
        let d16 = name.contains("_d16_");
        let channels: u32 = match name.rsplit('_').next() {
            Some("x") => 1,
            Some("xy") => 2,
            Some("xyz") => 3,
            Some("xyzw") => 4,
            _ => return Err(name),
        };
        let (bits, numeric) = buffer_format(fmt).ok_or("a buffer format")?;
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err("buffer data outside VGPRs");
        };
        let site = (b, i);
        let src = self.descriptor(site, Role::Resource).cloned().ok_or("an untracked buffer")?;
        // owstamp:skip-begin owstamp:skip-v2-begin
        let buf = if super::super::fast_part("buf") {
            self.buf_with_stride(&src, *idxen)?
        } else {
        // owstamp:skip-end owstamp:skip-v2-end
        let buf = self.buf(&src)?;
        // owstamp:skip-begin owstamp:skip-v2-begin
            buf
        };
        // owstamp:skip-end owstamp:skip-v2-end
        let (u, f32t, bt) = (self.t.u32, self.t.f32, self.t.bool);
        let mut off = self.m.const_u32(u32::from(*offset));
        if !matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128)) {
            let s = self.operand(inst, soffset)?;
            off = self.bin(op::I_ADD, u, off, s);
        }
        let mut regs = Vec::new();
        if let Operand::Vector { reg: areg, dwords } = addr {
            regs.extend((0..*dwords).map(|k| areg + k));
        }
        let mut next = 0;
        if *idxen {
            let r = *regs.get(next).ok_or("a buffer index")?;
            next += 1;
            let v = inst.read(Reg::V(r)).ok_or("a buffer index")?;
            let idx = self.u32_of(v)?;
            let x = self.bin(op::I_MUL, u, idx, buf.stride);
            off = self.bin(op::I_ADD, u, off, x);
        }
        if *offen {
            let r = *regs.get(next).ok_or("a buffer offset")?;
            let v = inst.read(Reg::V(r)).ok_or("a buffer offset")?;
            let o = self.u32_of(v)?;
            off = self.bin(op::I_ADD, u, off, o);
        }

        let total_bits: u32 = bits.iter().sum();
        let total_bytes = total_bits.div_ceil(8);
        let kb = self.m.const_u32(total_bytes);
        let end = self.bin(op::I_ADD, u, off, kb);
        let fits = self.bin(op::U_LESS_THAN_EQUAL, bt, end, buf.size);
        let no_wrap = self.bin(op::U_LESS_THAN_EQUAL, bt, off, end);
        let zero = self.m.const_u32(0);
        // owstamp:skip-begin owstamp:skip-v2-begin
        let non_null = if super::super::fast_part("buf") {
            self.non_null_base(buf.base)
        } else {
        // owstamp:skip-end owstamp:skip-v2-end
        let zero64 = self.m.constant(self.t.u64, 0);
        let non_null = self.bin(op::I_NOT_EQUAL, bt, buf.base, zero64);
        // owstamp:skip-begin owstamp:skip-v2-begin
            non_null
        };
        // owstamp:skip-end owstamp:skip-v2-end
        let inside = self.bin(op::LOGICAL_AND, bt, fits, no_wrap);
        let inside = self.bin(op::LOGICAL_AND, bt, inside, non_null);

        // owstamp:skip-begin owstamp:skip-v2-begin
        let v4_on = super::super::fast_part("v4");
        let v4_at = if v4_on { self.lane_offset(inst, buf.stride)? } else { At { lane: off, own: 0 } };
        let inside = if v4_on {
            self.within(&buf, v4_at, total_bytes).unwrap_or_else(|| self.m.const_bool(false))
        } else {
            inside
        };
        let v4_view = if v4_on { self.view(&src)? } else { None };
        let raw_words: Vec<Id> = if let Some(view) = v4_view {
            match total_bits {
                8 | 16 => vec![self.view_small(view, v4_at, total_bits, false)],
                _ => self.view_words(view, v4_at, total_bits / 32, false, u32::MAX),
            }
        } else if v4_on && total_bits < 32 {
            vec![self.lean_small(&buf, v4_at, total_bits, false)]
        } else if v4_on {
            self.lean_words(&buf, v4_at, total_bits / 32)
        } else {
        // owstamp:skip-end owstamp:skip-v2-end
        let raw_words: Vec<Id> = if total_bits < 32 {
            let header = self.m.cur_label;
            let merge = self.begin_if(inside);
            let (k3, kn3) = (self.m.const_u32(3), self.m.const_u32(!3));
            let aligned = self.bin(op::BITWISE_AND, u, off, kn3);
            let w = self.load_dword(buf.base, aligned);
            let byte = self.bin(op::BITWISE_AND, u, off, k3);
            let sh = self.bin(op::SHIFT_LEFT_LOGICAL, u, byte, k3);
            let shifted = self.bin(op::SHIFT_RIGHT_LOGICAL, u, w, sh);
            let then_lbl = self.m.cur_label;
            self.end_if(merge);
            vec![self.m.value(op::PHI, u, &[shifted, then_lbl, zero, header])]
        } else {
            let nwords = total_bits / 32;
            let header = self.m.cur_label;
            let merge = self.begin_if(inside);
            let loaded = self.load_words(buf.base, off, nwords);
            let then_lbl = self.m.cur_label;
            self.end_if(merge);
            loaded
                .into_iter()
                .map(|w| self.m.value(op::PHI, u, &[w, then_lbl, zero, header]))
                .collect()
        };
        // owstamp:skip-begin owstamp:skip-v2-begin
            raw_words
        };
        // owstamp:skip-end owstamp:skip-v2-end

        let mut unpacked = Vec::with_capacity(4);
        let mut bit_at = 0u32;
        for &w in bits {
            if unpacked.len() >= channels as usize {
                break;
            }
            let word = raw_words[(bit_at / 32) as usize];
            let sub_at = bit_at % 32;
            bit_at += w;
            let ufield = if w == 32 {
                word
            } else {
                let (ka, kw) = (self.m.const_u32(sub_at), self.m.const_u32(w));
                self.m.value(op::BIT_FIELD_U_EXTRACT, u, &[word, ka, kw])
            };
            let sfield = |l: &mut Self| -> Id {
                if w == 32 {
                    word
                } else {
                    let (ka, kw) = (l.m.const_u32(sub_at), l.m.const_u32(w));
                    l.m.value(op::BIT_FIELD_S_EXTRACT, u, &[word, ka, kw])
                }
            };
            let val = match numeric {
                Numeric::Uint => ufield,
                Numeric::Sint => sfield(self),
                Numeric::Uscaled => {
                    let f = self.m.value(op::CONVERT_U_TO_F, f32t, &[ufield]);
                    self.as_u32(f)
                }
                Numeric::Sscaled => {
                    let s = sfield(self);
                    let f = self.m.value(op::CONVERT_S_TO_F, f32t, &[s]);
                    self.as_u32(f)
                }
                Numeric::Unorm => {
                    let top = (1u64 << w) - 1;
                    let f = self.m.value(op::CONVERT_U_TO_F, f32t, &[ufield]);
                    let denom = self.m.const_f32(top as f32);
                    let q = self.bin(op::F_DIV, f32t, f, denom);
                    let top_u = self.m.const_u32(top as u32);
                    let is_max = self.bin(op::I_EQUAL, bt, ufield, top_u);
                    let one = self.m.const_f32(1.0);
                    let q = self.m.value(op::SELECT, f32t, &[is_max, one, q]);
                    self.as_u32(q)
                }
                Numeric::Snorm => {
                    let s = sfield(self);
                    let top = ((1u32 << (w - 1)) - 1) as f32;
                    let f = self.m.value(op::CONVERT_S_TO_F, f32t, &[s]);
                    let denom = self.m.const_f32(top);
                    let q = self.bin(op::F_DIV, f32t, f, denom);
                    let (lo, hi) = (self.m.const_f32(-1.0), self.m.const_f32(1.0));
                    let q = self.m.ext(f32t, glsl::FCLAMP, &[q, lo, hi]);
                    self.as_u32(q)
                }
                Numeric::Float if w == 32 => ufield,
                Numeric::Float => {
                    let h = if w == 16 {
                        ufield
                    } else {
                        let sh = self.m.const_u32(15 - w);
                        self.bin(op::SHIFT_LEFT_LOGICAL, u, ufield, sh)
                    };
                    let fvec2 = self.m.vec(f32t, 2);
                    let pair = self.m.ext(fvec2, glsl::UNPACK_HALF_2X16, &[h]);
                    let f = self.m.value(op::COMPOSITE_EXTRACT, f32t, &[pair, 0]);
                    self.as_u32(f)
                }
            };
            unpacked.push(val);
        }
        let one_bits = match numeric {
            Numeric::Uint | Numeric::Sint => 1u32,
            _ => 1.0f32.to_bits(),
        };
        // owstamp:skip-begin owstamp:skip-v2-begin
        let mut read = Vec::new();
        if crate::programs::v4() {
            // Zeros unpack to zeros.
            read = std::mem::take(&mut unpacked);
            unpacked.extend(read.iter().map(|_| zero));
        }
        // owstamp:skip-end owstamp:skip-v2-end
        while unpacked.len() < channels as usize {
            let k = unpacked.len();
            unpacked.push(self.m.const_u32(if k == 3 { one_bits } else { 0 }));
        }
        // Out of bounds returns 0 in all channels.
        for x in &mut unpacked {
            *x = self.m.value(op::SELECT, u, &[inside, *x, zero]);
        }
        // owstamp:skip-begin owstamp:skip-v2-begin
        if !read.is_empty() {
            unpacked.splice(..read.len(), read);
        }
        // owstamp:skip-end owstamp:skip-v2-end

        let out_words: Vec<Id> = if !d16 {
            unpacked
        } else {
            let is_int = matches!(numeric, Numeric::Uint | Numeric::Sint);
            let fvec2 = self.m.vec(f32t, 2);
            unpacked
                .chunks(2)
                .map(|pair| {
                    let lo = pair[0];
                    let hi = pair.get(1).copied().unwrap_or(zero);
                    if is_int {
                        let k16 = self.m.const_u32(16);
                        let mask = self.m.const_u32(0xFFFF);
                        let a = self.bin(op::BITWISE_AND, u, lo, mask);
                        let b = self.bin(op::SHIFT_LEFT_LOGICAL, u, hi, k16);
                        self.bin(op::BITWISE_OR, u, a, b)
                    } else {
                        let fa = self.as_float(lo);
                        let fb = self.as_float(hi);
                        let v2 = self.m.value(op::COMPOSITE_CONSTRUCT, fvec2, &[fa, fb]);
                        self.m.ext(u, glsl::PACK_HALF_2X16, &[v2])
                    }
                })
                .collect()
        };

        let guard = self.guard(b, i)?;
        for (k, w) in out_words.into_iter().enumerate() {
            self.write(inst, Reg::V(reg + k as u8), w, guard)?;
        }
        Ok(())
    }

    pub(super) fn buffer(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Buffer { data, addr, rsrc: _, soffset, offset, offen, idxen, format, lds, tfe, .. } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        if name.ends_with("_inv") || name.starts_with("buffer_gl") || name.starts_with("buffer_wbinv") {
            return Ok(());
        }
        if *lds || *tfe {
            return Err("a buffer access to LDS or with tfe");
        }
        if let Some(fmt) = *format {
            return self.tbuffer_load(inst, b, i, fmt);
        }
        if name.contains("_format_") {
            return self.typed_buffer(inst, b, i);
        }
        let site = (b, i);
        let src = self.descriptor(site, Role::Resource).cloned().ok_or("an untracked buffer")?;
        // owstamp:skip-begin owstamp:skip-v2-begin
        if self.view_access(inst, b, i, &src)? {
            return Ok(());
        }
        let buf = if super::super::fast_part("buf") {
            self.buf_with_stride(&src, *idxen)?
        } else {
        // owstamp:skip-end owstamp:skip-v2-end
        let buf = self.buf(&src)?;
        // owstamp:skip-begin owstamp:skip-v2-begin
            buf
        };
        // owstamp:skip-end owstamp:skip-v2-end
        let (u, bt) = (self.t.u32, self.t.bool);
        // Byte address within the buffer.
        let mut off = self.m.const_u32(u32::from(*offset));
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let s = self.operand(inst, soffset)?;
            off = self.bin(op::I_ADD, u, off, s);
        }
        let mut regs = Vec::new();
        if let Operand::Vector { reg, dwords } = addr {
            regs.extend((0..*dwords).map(|k| reg + k));
        }
        let mut next = 0;
        if *idxen {
            let r = *regs.get(next).ok_or("a buffer index")?;
            next += 1;
            let v = inst.read(Reg::V(r)).ok_or("a buffer index")?;
            let idx = self.u32_of(v)?;
            let x = self.bin(op::I_MUL, u, idx, buf.stride);
            off = self.bin(op::I_ADD, u, off, x);
        }
        if *offen {
            let r = *regs.get(next).ok_or("a buffer offset")?;
            let v = inst.read(Reg::V(r)).ok_or("a buffer offset")?;
            let o = self.u32_of(v)?;
            off = self.bin(op::I_ADD, u, off, o);
        }
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err("buffer data outside VGPRs");
        };
        let width = |n: &str| -> Option<u32> {
            Some(match n.rsplit('_').next()? {
                "dword" | "ubyte" | "sbyte" | "ushort" | "sshort" | "byte" | "short" => 1,
                "dwordx2" => 2,
                "dwordx3" => 3,
                "dwordx4" => 4,
                _ => return None,
            })
        };
        // Bytes the access covers, for the range check.
        let bytes = |n: &str| -> u32 {
            if n.ends_with("byte") {
                1
            } else if n.ends_with("short") {
                2
            } else {
                4 * width(n).unwrap_or(1)
            }
        };
        // owstamp:skip-begin owstamp:skip-v2-begin
        if crate::programs::v4()
            && let Some((load, rest)) = name
                .strip_prefix("buffer_load_")
                .map(|rest| (true, rest))
                .or_else(|| name.strip_prefix("buffer_store_").map(|rest| (false, rest)))
        {
            let n = width(name).ok_or(name)?;
            let bits = 8 * bytes(name).min(4);
            let at = self.lane_offset(inst, buf.stride)?;
            let guard = self.guard(b, i)?;
            if load {
                let words = match bits {
                    32 => self.lean_words(&buf, at, n),
                    _ => vec![self.lean_small(&buf, at, bits, rest.starts_with('s'))],
                };
                for (k, w) in words.into_iter().enumerate() {
                    self.write(inst, Reg::V(reg + k as u8), w, guard)?;
                }
            } else {
                let mut vals = Vec::new();
                for k in 0..n {
                    let v = inst.read(Reg::V(reg + k as u8)).ok_or("buffer store data")?;
                    vals.push(self.u32_of(v)?);
                }
                self.lean_store(&buf, at, &vals, bits, guard);
            }
            return Ok(());
        }
        // owstamp:skip-end owstamp:skip-v2-end
        let k = self.m.const_u32(bytes(name));
        let end = self.bin(op::I_ADD, u, off, k);
        let fits = self.bin(op::U_LESS_THAN_EQUAL, bt, end, buf.size);
        let no_wrap = self.bin(op::U_LESS_THAN_EQUAL, bt, off, end);
        let zero = self.m.const_u32(0);
        // owstamp:skip-begin owstamp:skip-v2-begin
        let non_null = if super::super::fast_part("buf") {
            self.non_null_base(buf.base)
        } else {
        // owstamp:skip-end owstamp:skip-v2-end
        let zero64 = self.m.constant(self.t.u64, 0);
        let non_null = self.bin(op::I_NOT_EQUAL, bt, buf.base, zero64);
        // owstamp:skip-begin owstamp:skip-v2-begin
            non_null
        };
        // owstamp:skip-end owstamp:skip-v2-end
        let inside = self.bin(op::LOGICAL_AND, bt, fits, no_wrap);
        let inside = self.bin(op::LOGICAL_AND, bt, inside, non_null);
        let guard = self.guard(b, i)?;
        if let Some(rest) = name.strip_prefix("buffer_load_") {
            let n = width(name).ok_or(name)?;
            let words: Vec<Id> = match rest {
                "ubyte" | "sbyte" | "ushort" | "sshort" => {
                    let header = self.m.cur_label;
                    let merge = self.begin_if(inside);
                    let k3 = self.m.const_u32(3);
                    let k2 = self.m.const_u32(!3);
                    let aligned = self.bin(op::BITWISE_AND, u, off, k2);
                    let w = self.load_dword(buf.base, aligned);
                    let byte = self.bin(op::BITWISE_AND, u, off, k3);
                    let at = self.bin(op::SHIFT_LEFT_LOGICAL, u, byte, k3);
                    let bits = self.m.const_u32(if rest.ends_with("byte") { 8 } else { 16 });
                    let o = if rest.starts_with('s') { op::BIT_FIELD_S_EXTRACT } else { op::BIT_FIELD_U_EXTRACT };
                    let val = self.m.value(o, u, &[w, at, bits]);
                    let then_lbl = self.m.cur_label;
                    self.end_if(merge);
                    vec![self.m.value(op::PHI, u, &[val, then_lbl, zero, header])]
                }
                _ => self.load_words_guarded(buf.base, off, n, inside),
            };
            for (k, w) in words.into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u8), w, guard)?;
            }
            return Ok(());
        }
        let run = match guard {
            Some(g) => self.bin(op::LOGICAL_AND, bt, g, inside),
            None => inside,
        };
        if let Some(rest) = name.strip_prefix("buffer_store_") {
            let n = width(name).ok_or(name)?;
            let mut vals = Vec::new();
            for k in 0..n {
                let v = inst.read(Reg::V(reg + k as u8)).ok_or("buffer store data")?;
                vals.push(self.u32_of(v)?);
            }
            let merge = self.begin_if(run);
            match rest {
                "byte" | "short" => {
                    // Read-modify-write of the dword as two atomics.
                    let (k3, kn3) = (self.m.const_u32(3), self.m.const_u32(!3));
                    let aligned = self.bin(op::BITWISE_AND, u, off, kn3);
                    let byte = self.bin(op::BITWISE_AND, u, off, k3);
                    let at = self.bin(op::SHIFT_LEFT_LOGICAL, u, byte, k3);
                    let field = self.m.const_u32(if rest == "byte" { 0xFF } else { 0xFFFF });
                    let mask = self.bin(op::SHIFT_LEFT_LOGICAL, u, field, at);
                    let keep = self.m.value(op::NOT, u, &[mask]);
                    let v = self.bin(op::BITWISE_AND, u, vals[0], field);
                    let v = self.bin(op::SHIFT_LEFT_LOGICAL, u, v, at);
                    let p = self.dword_ptr(buf.base, aligned);
                    let (scope, sem) = (self.m.const_u32(1), self.m.const_u32(0));
                    self.m.value(op::ATOMIC_AND, u, &[p, scope, sem, keep]);
                    self.m.value(op::ATOMIC_OR, u, &[p, scope, sem, v]);
                }
                _ => {
                    for (k, x) in vals.into_iter().enumerate() {
                        let kk = self.m.const_u32(4 * k as u32);
                        let o = self.bin(op::I_ADD, u, off, kk);
                        let p = self.dword_ptr(buf.base, o);
                        self.m.emit(op::STORE, &[p, x, ALIGNED, 4]);
                    }
                }
            }
            self.end_if(merge);
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("buffer_atomic_") {
            let o = match rest {
                "add" => op::ATOMIC_I_ADD,
                "sub" => op::ATOMIC_I_SUB,
                "and" => op::ATOMIC_AND,
                "or" => op::ATOMIC_OR,
                "xor" => op::ATOMIC_XOR,
                "umin" => op::ATOMIC_U_MIN,
                "umax" => op::ATOMIC_U_MAX,
                "smin" => op::ATOMIC_S_MIN,
                "smax" => op::ATOMIC_S_MAX,
                "swap" => op::ATOMIC_EXCHANGE,
                "cmpswap" => op::ATOMIC_COMPARE_EXCHANGE,
                _ => return Err(name),
            };
            let Fields::Buffer { cache, .. } = &inst.fields else { unreachable!() };
            let v0 = inst.read(Reg::V(reg)).ok_or("atomic data")?;
            let x = self.u32_of(v0)?;
            let cmp = if o == op::ATOMIC_COMPARE_EXCHANGE {
                let v1 = inst.read(Reg::V(reg + 1)).ok_or("atomic compare data")?;
                Some(self.u32_of(v1)?)
            } else {
                None
            };
            let old_reg = inst.read(Reg::V(reg)).map(|v| self.u32_of(v)).transpose()?;
            let header = self.m.cur_label;
            let merge = self.begin_if(run);
            let p = self.dword_ptr(buf.base, off);
            let (scope, sem) = (self.m.const_u32(1), self.m.const_u32(0));
            let r = match cmp {
                Some(c) => self.m.value(o, u, &[p, scope, sem, sem, x, c]),
                None => self.m.value(o, u, &[p, scope, sem, x]),
            };
            let then = self.m.cur_label;
            self.end_if(merge);
            if cache.glc {
                // The old value where the atomic ran; the register as it was elsewhere.
                let old = old_reg.unwrap_or_else(|| self.m.const_u32(0));
                let phi = self.m.value(op::PHI, u, &[r, then, old, header]);
                self.write(inst, Reg::V(reg), phi, None)?;
            }
            return Ok(());
        }
        Err(name)
    }

    fn flat_raw_address(&mut self, inst: &Inst, addr: &Option<Operand>, saddr: &Option<Operand>, offset: i16) -> Result<Id, Why> {
        let u = self.t.u32;
        let mut base = match saddr {
            Some(Operand::Scalar { code, .. }) if *code != NULL => {
                let lo = self.u32_of(inst.read(Reg::S(*code)).ok_or("a global address")?)?;
                let hi_raw = self.u32_of(inst.read(Reg::S(*code + 1)).ok_or("a global address")?)?;
                let mask16 = self.m.const_u32(0xFFFF);
                let hi = self.bin(op::BITWISE_AND, u, hi_raw, mask16);
                let b = self.join64(lo, hi);
                if let Some(Operand::Vector { reg, .. }) = *addr {
                    let vo = self.u32_of(inst.read(Reg::V(reg)).ok_or("a global address")?)?;
                    let vo64 = self.m.value(op::U_CONVERT, self.t.u64, &[vo]);
                    self.bin(op::I_ADD, self.t.u64, b, vo64)
                } else {
                    b
                }
            }
            _ => {
                let Some(Operand::Vector { reg, .. }) = *addr else {
                    return Err("a global access");
                };
                let lo = self.u32_of(inst.read(Reg::V(reg)).ok_or("a global address")?)?;
                let hi_raw = self.u32_of(inst.read(Reg::V(reg + 1)).ok_or("a global address")?)?;
                let mask16 = self.m.const_u32(0xFFFF);
                let hi = self.bin(op::BITWISE_AND, u, hi_raw, mask16);
                self.join64(lo, hi)
            }
        };
        if offset != 0 {
            let off64 = self.m.constant(self.t.u64, i64::from(offset) as u64);
            base = self.bin(op::I_ADD, self.t.u64, base, off64);
        }
        // owstamp:skip-begin
        // Only a title address: one built from a table's buffer descriptor
        // or a root buffer is a device address already.
        let lo_reg = match saddr {
            Some(Operand::Scalar { code, .. }) if *code != NULL => Some(Reg::S(*code)),
            _ => match *addr {
                Some(Operand::Vector { reg, .. }) => Some(Reg::V(reg)),
                _ => None,
            },
        };
        if super::super::title_memory() {
            let host = lo_reg.and_then(|r| inst.read(r)).is_some_and(|v| self.host_address_value(v));
            if super::bvh::tmem_trace() {
                eprintln!("tmem site {:06x} {} base={}", inst.machine.offset, inst.name(), if host { "host" } else { "title" });
            }
            if !host {
                base = self.title_address(base, None);
            }
        }
        // owstamp:skip-end
        Ok(base)
    }

    // owstamp:skip-begin
    /// Title memory by address (`spirv::title_memory`): the device address
    /// that holds the title address `addr` (u64), from the page directory,
    /// or 0 where its 64 KiB page has no copy yet (or the address is past
    /// the directory, or the host published none). A page without a copy is
    /// noted in the fault buffer, by lanes where `lanes` holds, for the host
    /// to fill before a later submission. One directory entry per access.
    pub(super) fn title_address(&mut self, addr: Id, lanes: Option<Id>) -> Id {
        use super::super::title_memory_layout::{FAULTS, PAGES};
        let (u, u64t, bt) = (self.t.u32, self.t.u64, self.t.bool);
        let (directory, faults) = match self.title_map {
            Some(ids) => ids,
            None => {
                let ids = (self.m.id(), self.m.id());
                self.title_map = Some(ids);
                ids
            }
        };
        let k16 = self.m.constant(u64t, 16);
        let page64 = self.bin(op::SHIFT_RIGHT_LOGICAL, u64t, addr, k16);
        let limit = self.m.constant(u64t, u64::from(PAGES - 1));
        let inside = self.bin(op::U_LESS_THAN, bt, page64, limit);
        let page = self.m.value(op::U_CONVERT, u, &[page64]);
        let last = self.m.const_u32(PAGES - 1);
        let page = self.m.value(op::SELECT, u, &[inside, page, last]);
        let zero64 = self.m.constant(u64t, 0);
        let published = self.bin(op::I_NOT_EQUAL, bt, directory, zero64);
        let run = self.bin(op::LOGICAL_AND, bt, inside, published);
        let k3 = self.m.const_u32(3);
        let at = self.bin(op::SHIFT_LEFT_LOGICAL, u, page, k3);
        let header = self.m.cur_label;
        let merge = self.begin_if(run);
        let lo = self.load_dword(directory, at);
        let k4 = self.m.const_u32(4);
        let at_hi = self.bin(op::I_ADD, u, at, k4);
        let hi = self.load_dword(directory, at_hi);
        let then = self.m.cur_label;
        self.end_if(merge);
        let zero = self.m.const_u32(0);
        let lo = self.m.value(op::PHI, u, &[lo, then, zero, header]);
        let hi = self.m.value(op::PHI, u, &[hi, then, zero, header]);
        let entry = self.join64(lo, hi);
        let there = self.bin(op::I_NOT_EQUAL, bt, entry, zero64);
        let absent = self.m.value(op::LOGICAL_NOT, bt, &[there]);
        let mut note = self.bin(op::LOGICAL_AND, bt, run, absent);
        if let Some(g) = lanes {
            note = self.bin(op::LOGICAL_AND, bt, note, g);
        }
        let noted = self.bin(op::I_NOT_EQUAL, bt, faults, zero64);
        let note = self.bin(op::LOGICAL_AND, bt, note, noted);
        let merge = self.begin_if(note);
        let places = self.m.const_u32(FAULTS - 1);
        let place = self.bin(op::U_MOD, u, page, places);
        let k1 = self.m.const_u32(1);
        let place = self.bin(op::I_ADD, u, place, k1);
        let k2 = self.m.const_u32(2);
        let byte = self.bin(op::SHIFT_LEFT_LOGICAL, u, place, k2);
        let p = self.dword_ptr(faults, byte);
        self.m.emit(op::STORE, &[p, page, ALIGNED, 4]);
        // Dword 0 flags "some fault", so the host reads one word, not 16 KiB.
        let flag = self.dword_ptr(faults, zero);
        self.m.emit(op::STORE, &[flag, k1, ALIGNED, 4]);
        self.end_if(merge);
        // OW-RTMEMORY: an address past the directory is counted (Classic
        // notes it too), so a wrong base can never look like a clean run.
        let outside = self.m.value(op::LOGICAL_NOT, bt, &[inside]);
        let mut outside = self.bin(op::LOGICAL_AND, bt, outside, published);
        if let Some(g) = lanes {
            outside = self.bin(op::LOGICAL_AND, bt, outside, g);
        }
        self.title_count(super::super::title_memory_layout::OUTSIDE_DWORD, outside);
        let mask = self.m.constant(u64t, 0xFFFF);
        let within = self.bin(op::BITWISE_AND, u64t, addr, mask);
        let mapped = self.bin(op::I_ADD, u64t, entry, within);
        self.m.value(op::SELECT, u64t, &[there, mapped, zero64])
    }

    /// OW-RTMEMORY: add 1 to counter dword `dword` of the fault buffer (past
    /// its `FAULTS` notes) where `cond` holds and a fault buffer exists.
    pub(super) fn title_count(&mut self, dword: u32, cond: Id) {
        let (u, u64t, bt) = (self.t.u32, self.t.u64, self.t.bool);
        let Some((_, faults)) = self.title_map else { return };
        let zero64 = self.m.constant(u64t, 0);
        let noted = self.bin(op::I_NOT_EQUAL, bt, faults, zero64);
        let run = self.bin(op::LOGICAL_AND, bt, cond, noted);
        let merge = self.begin_if(run);
        let byte = self.m.const_u32(dword * 4);
        let p = self.dword_ptr(faults, byte);
        let (scope, sem) = (self.m.const_u32(1), self.m.const_u32(0));
        let one = self.m.const_u32(1);
        self.m.value(op::ATOMIC_I_ADD, u, &[p, scope, sem, one]);
        self.end_if(merge);
    }

    /// Prelude loads of the directory's and the fault buffer's device
    /// addresses from the records buffer's read-guard page
    /// (`direct::bindless::initialize_read_guard`): 0 where there is none.
    pub(super) fn declare_title_map(&mut self, directory: Id, faults: Id) {
        use super::super::title_memory_layout::{DIRECTORY_FROM_END, FAULTS_FROM_END};
        let (records, elem) = self.records();
        let u = self.t.u32;
        let len = self.m.value(op::ARRAY_LENGTH, u, &[records, 0]);
        let zero = self.m.const_u32(0);
        for (id, from_end) in [(directory, DIRECTORY_FROM_END), (faults, FAULTS_FROM_END)] {
            let first = (from_end / 4) as u32;
            let mut words = [0; 2];
            for (k, word) in words.iter_mut().enumerate() {
                let back = self.m.const_u32(first - k as u32);
                let index = self.bin(op::I_SUB, u, len, back);
                let ptr = self.m.value(op::ACCESS_CHAIN, elem, &[records, zero, index]);
                *word = self.m.value(op::LOAD, u, &[ptr]);
            }
            let pair = self.m.value(op::COMPOSITE_CONSTRUCT, self.t.uvec2, &words);
            self.m.emit(op::BITCAST, &[self.t.u64, id, pair]);
        }
    }

    // owstamp:skip-end
    pub(super) fn flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Flat { dst, addr, data, saddr, offset, lds, cache } = &inst.fields else { unreachable!() };
        if *lds {
            return Err("a global access");
        }
        let name = inst.name();
        let u = self.t.u32;
        let bt = self.t.bool;
        let guard = self.guard(b, i)?;

        // Resolve `(base_addr, byte_off, is_code, const_off)` for global ops.
        let scalar_addr = self.res.scalar.iter().find(|s| s.0 == (b, i)).map(|s| s.1);

        if let Some(rest) = name.strip_prefix("global_load_") {
            let (n, sub): (u32, Option<(u32, bool)>) = match rest {
                "dword" => (1, None),
                "dwordx2" => (2, None),
                "dwordx3" => (3, None),
                "dwordx4" => (4, None),
                "ubyte" => (1, Some((8, false))),
                "sbyte" => (1, Some((8, true))),
                "ushort" => (1, Some((16, false))),
                "sshort" => (1, Some((16, true))),
                _ => return Err(name),
            };
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err("global load result outside VGPRs");
            };
            let a = scalar_addr;
            if let Some(a) = a
                && a.param == victory_shader::resource::CODE
            {
                let mut off = self.m.const_u32(a.offset);
                let const_base = if !a.has_dynamic() { Some(a.offset) } else { None };
                for d in [a.dynamic, a.dynamic2].into_iter().flatten() {
                    let d = self.u32_of(d)?;
                    off = self.bin(op::I_ADD, u, off, d);
                }
                let read_code = |l: &mut Self, byte_off: Id, const_off: Option<u32>| -> Result<Id, Why> {
                    if let Some(at) = const_off {
                        let at = at as usize;
                        let w = l.native.code.get(at..at + 4)
                            .map_or(0, |bs| u32::from_le_bytes([bs[0], bs[1], bs[2], bs[3]]));
                        Ok(l.m.const_u32(w))
                    } else {
                        l.code_word(byte_off)
                    }
                };
                for k in 0..n {
                    let x = match sub {
                        None => {
                            let at = if k == 0 { off } else {
                                let kk = self.m.const_u32(4 * k);
                                self.bin(op::I_ADD, u, off, kk)
                            };
                            read_code(self, at, const_base.map(|c| c + 4 * k))?
                        }
                        Some((bits, signed)) => {
                            let (k3, kn3) = (self.m.const_u32(3), self.m.const_u32(!3));
                            let aligned = self.bin(op::BITWISE_AND, u, off, kn3);
                            let w = read_code(self, aligned, const_base.map(|c| c & !3))?;
                            let byte = self.bin(op::BITWISE_AND, u, off, k3);
                            let sh = self.bin(op::SHIFT_LEFT_LOGICAL, u, byte, k3);
                            let kb = self.m.const_u32(bits);
                            let o = if signed { op::BIT_FIELD_S_EXTRACT } else { op::BIT_FIELD_U_EXTRACT };
                            self.m.value(o, u, &[w, sh, kb])
                        }
                    };
                    self.write(inst, Reg::V(reg + k as u8), x, guard)?;
                }
                return Ok(());
            }
            if let Some(a) = a
                && let Some(e) = self.native.layout.get(a.param).copied()
                && e.root == RootType::Descriptor
            {
                // owstamp:skip-begin owstamp:skip-v2-begin
                if let Some(view) = self.root_view(a.param)? {
                    let zero = self.m.const_u32(0);
                    let lane = self.offset_of(zero, &Address { offset: 0, ..a })?;
                    let at = At { lane, own: a.offset };
                    let words = match sub {
                        None => {
                            let wanted = self.wanted(inst, n, |k| Reg::V(reg + k));
                            self.view_words(view, at, n, false, wanted)
                        }
                        Some((bits, signed)) => vec![self.view_small(view, at, bits, signed)],
                    };
                    for (k, w) in words.into_iter().enumerate() {
                        self.write(inst, Reg::V(reg + k as u8), w, guard)?;
                    }
                    return Ok(());
                }
                // owstamp:skip-end owstamp:skip-v2-end
                let base = self.root_address(&Address { dynamic: None, dynamic2: None, offset: 0, ..a })?;
                let mut off = self.m.const_u32(a.offset);
                for d in [a.dynamic, a.dynamic2].into_iter().flatten() {
                    let d = self.u32_of(d)?;
                    off = self.bin(op::I_ADD, u, off, d);
                }
                for k in 0..n {
                    let x = match sub {
                        None => {
                            let at = if k == 0 { off } else {
                                let kk = self.m.const_u32(4 * k);
                                self.bin(op::I_ADD, u, off, kk)
                            };
                            self.load_words_checked(base, None, at, 1)[0]
                        }
                        Some((bits, signed)) => {
                            let (k3, kn3) = (self.m.const_u32(3), self.m.const_u32(!3));
                            let aligned = self.bin(op::BITWISE_AND, u, off, kn3);
                            let w = self.load_words_checked(base, None, aligned, 1)[0];
                            let byte = self.bin(op::BITWISE_AND, u, off, k3);
                            let sh = self.bin(op::SHIFT_LEFT_LOGICAL, u, byte, k3);
                            let kb = self.m.const_u32(bits);
                            let o = if signed { op::BIT_FIELD_S_EXTRACT } else { op::BIT_FIELD_U_EXTRACT };
                            self.m.value(o, u, &[w, sh, kb])
                        }
                    };
                    self.write(inst, Reg::V(reg + k as u8), x, guard)?;
                }
                return Ok(());
            }
            // Raw 64-bit GPU address (`MEMORY` or untracked global load).
            let raw_addr = self.flat_raw_address(inst, addr, saddr, *offset)?;
            match sub {
                None => {
                    let words = self.load_words_raw_address(raw_addr, n)?;
                    for (k, w) in words.into_iter().enumerate() {
                        self.write(inst, Reg::V(reg + k as u8), w, guard)?;
                    }
                }
                Some((bits, signed)) => {
                    let kn3_64 = self.m.constant(self.t.u64, !3u64);
                    let aligned = self.bin(op::BITWISE_AND, self.t.u64, raw_addr, kn3_64);
                    let w = self.load_words_raw_address(aligned, 1)?[0];
                    let v2 = self.m.value(op::BITCAST, self.t.uvec2, &[raw_addr]);
                    let lo = self.m.value(op::COMPOSITE_EXTRACT, u, &[v2, 0]);
                    let k3 = self.m.const_u32(3);
                    let byte = self.bin(op::BITWISE_AND, u, lo, k3);
                    let sh = self.bin(op::SHIFT_LEFT_LOGICAL, u, byte, k3);
                    let kb = self.m.const_u32(bits);
                    let o = if signed { op::BIT_FIELD_S_EXTRACT } else { op::BIT_FIELD_U_EXTRACT };
                    let x = self.m.value(o, u, &[w, sh, kb]);
                    self.write(inst, Reg::V(reg), x, guard)?;
                }
            }
            return Ok(());
        }

        if let Some(rest) = name.strip_prefix("global_store_") {
            let (n, sub_bits): (u32, Option<u32>) = match rest {
                "dword" => (1, None),
                "dwordx2" => (2, None),
                "dwordx3" => (3, None),
                "dwordx4" => (4, None),
                "byte" => (1, Some(8)),
                "short" => (1, Some(16)),
                _ => return Err(name),
            };
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err("global store data outside VGPRs");
            };
            let vals: Vec<Id> = (0..n as u8)
                .map(|k| self.u32_of(inst.read(Reg::V(reg + k)).ok_or("global store data")?))
                .collect::<Result<_, _>>()?;
            // owstamp:skip-begin owstamp:skip-v2-begin
            if let Some(a) = scalar_addr
                && let Some(view) = self.root_view(a.param)?
            {
                let zero = self.m.const_u32(0);
                let lane = self.offset_of(zero, &Address { offset: 0, ..a })?;
                self.view_store(view, At { lane, own: a.offset }, &vals, sub_bits.unwrap_or(32), guard);
                return Ok(());
            }
            // owstamp:skip-end owstamp:skip-v2-end
            let full_addr = if let Some(a) = scalar_addr
                && let Some(e) = self.native.layout.get(a.param).copied()
                && e.root == RootType::Descriptor
            {
                let base = self.root_address(&Address { dynamic: None, dynamic2: None, offset: 0, ..a })?;
                let mut off = self.m.const_u32(a.offset);
                for d in [a.dynamic, a.dynamic2].into_iter().flatten() {
                    let d = self.u32_of(d)?;
                    off = self.bin(op::I_ADD, u, off, d);
                }
                let off64 = self.m.value(op::U_CONVERT, self.t.u64, &[off]);
                self.bin(op::I_ADD, self.t.u64, base, off64)
            } else {
                self.flat_raw_address(inst, addr, saddr, *offset)?
            };
            let min_bda = self.m.constant(self.t.u64, 0x1_0000);
            let valid = self.bin(op::U_GREATER_THAN_EQUAL, bt, full_addr, min_bda);
            let run = match guard {
                Some(g) => self.bin(op::LOGICAL_AND, bt, g, valid),
                None => valid,
            };
            let merge = self.begin_if(run);
            match sub_bits {
                None => {
                    for (k, &x) in vals.iter().enumerate() {
                        let off = self.m.const_u32(4 * k as u32);
                        let p = self.dword_ptr(full_addr, off);
                        self.m.emit(op::STORE, &[p, x, ALIGNED, 4]);
                    }
                }
                Some(bits) => {
                    let kn3_64 = self.m.constant(self.t.u64, !3u64);
                    let aligned = self.bin(op::BITWISE_AND, self.t.u64, full_addr, kn3_64);
                    let v2 = self.m.value(op::BITCAST, self.t.uvec2, &[full_addr]);
                    let lo = self.m.value(op::COMPOSITE_EXTRACT, u, &[v2, 0]);
                    let k3 = self.m.const_u32(3);
                    let byte = self.bin(op::BITWISE_AND, u, lo, k3);
                    let sh = self.bin(op::SHIFT_LEFT_LOGICAL, u, byte, k3);
                    let raw_mask = self.m.const_u32((1u32 << bits) - 1);
                    let shifted_mask = self.bin(op::SHIFT_LEFT_LOGICAL, u, raw_mask, sh);
                    let clear_mask = self.m.value(op::NOT, u, &[shifted_mask]);
                    let masked_val = self.bin(op::BITWISE_AND, u, vals[0], raw_mask);
                    let shifted_val = self.bin(op::SHIFT_LEFT_LOGICAL, u, masked_val, sh);
                    let zero = self.m.const_u32(0);
                    let p = self.dword_ptr(aligned, zero);
                    let (scope, sem) = (self.m.const_u32(1), self.m.const_u32(0));
                    let _ = self.m.value(op::ATOMIC_AND, u, &[p, scope, sem, clear_mask]);
                    let _ = self.m.value(op::ATOMIC_OR, u, &[p, scope, sem, shifted_val]);
                }
            }
            self.end_if(merge);
            return Ok(());
        }

        if let Some(rest) = name.strip_prefix("global_atomic_") {
            let float_mm = match rest {
                "fmin" => Some(glsl::FMIN),
                "fmax" => Some(glsl::FMAX),
                _ => None,
            };
            let o = if float_mm.is_some() {
                op::ATOMIC_COMPARE_EXCHANGE
            } else {
                match rest {
                    "add" => op::ATOMIC_I_ADD,
                    "sub" => op::ATOMIC_I_SUB,
                    "and" => op::ATOMIC_AND,
                    "or" => op::ATOMIC_OR,
                    "xor" => op::ATOMIC_XOR,
                    "smin" => op::ATOMIC_S_MIN,
                    "smax" => op::ATOMIC_S_MAX,
                    "umin" => op::ATOMIC_U_MIN,
                    "umax" => op::ATOMIC_U_MAX,
                    "swap" => op::ATOMIC_EXCHANGE,
                    "cmpswap" => op::ATOMIC_COMPARE_EXCHANGE,
                    _ => return Err(name),
                }
            };
            let Some(Operand::Vector { reg: dreg, .. }) = *data else {
                return Err("global atomic data outside VGPRs");
            };
            let x = self.u32_of(inst.read(Reg::V(dreg)).ok_or("global atomic data")?)?;
            let cmp = if float_mm.is_none() && o == op::ATOMIC_COMPARE_EXCHANGE {
                Some(self.u32_of(inst.read(Reg::V(dreg + 1)).ok_or("global atomic compare")?)?)
            } else {
                None
            };
            // owstamp:skip-begin owstamp:skip-v2-begin
            let (full_addr, view) = if let Some(a) = scalar_addr
                && let Some(view) = self.root_view(a.param)?
            {
                let zero = self.m.const_u32(0);
                let lane = self.offset_of(zero, &Address { offset: 0, ..a })?;
                (self.m.constant(self.t.u64, 0), Some((view, At { lane, own: a.offset })))
            } else {
            // owstamp:skip-end owstamp:skip-v2-end
            let full_addr = if let Some(a) = scalar_addr
                && let Some(e) = self.native.layout.get(a.param).copied()
                && e.root == RootType::Descriptor
            {
                let base = self.root_address(&Address { dynamic: None, dynamic2: None, offset: 0, ..a })?;
                let mut off = self.m.const_u32(a.offset);
                for d in [a.dynamic, a.dynamic2].into_iter().flatten() {
                    let d = self.u32_of(d)?;
                    off = self.bin(op::I_ADD, u, off, d);
                }
                let off64 = self.m.value(op::U_CONVERT, self.t.u64, &[off]);
                self.bin(op::I_ADD, self.t.u64, base, off64)
            } else {
                self.flat_raw_address(inst, addr, saddr, *offset)?
            };
            // owstamp:skip-begin owstamp:skip-v2-begin
                (full_addr, None)
            };
            // owstamp:skip-end owstamp:skip-v2-end
            let min_bda = self.m.constant(self.t.u64, 0x1_0000);
            let valid = self.bin(op::U_GREATER_THAN_EQUAL, bt, full_addr, min_bda);
            // owstamp:skip-begin owstamp:skip-v2-begin
            let valid = match view {
                Some((view, _)) => {
                    let nowhere = self.m.const_u32(NOWHERE);
                    self.bin(op::U_LESS_THAN, bt, view.start.unwrap(), nowhere)
                }
                None => valid,
            };
            // owstamp:skip-end owstamp:skip-v2-end
            let run = match guard {
                Some(g) => self.bin(op::LOGICAL_AND, bt, g, valid),
                None => valid,
            };
            let dst_reg = match *dst {
                Some(Operand::Vector { reg, .. }) if cache.glc => Some(reg),
                _ => None,
            };
            let zero = self.m.const_u32(0);
            let old_val = dst_reg.map(|r| {
                inst.read(Reg::V(r))
                    .map(|v| self.old_u32_or_zero(v))
                    .unwrap_or(zero)
            });
            let header = self.m.cur_label;
            let merge = self.begin_if(run);
            let p = self.dword_ptr(full_addr, zero);
            // owstamp:skip-begin owstamp:skip-v2-begin
            let p = match view {
                Some((view, at)) => {
                    let (index, own) = self.view_index(view, at, 4, Element::Dword);
                    self.view_pointer(view, Element::Dword, true, index, own)
                }
                None => p,
            };
            // owstamp:skip-end owstamp:skip-v2-end
            let (scope, sem) = (self.m.const_u32(1), self.m.const_u32(0));
            let r = if let Some(mm_op) = float_mm {
                // Float min/max CAS loop on u32 PhysicalStorageBuffer.
                let old_var = self.fvar(u);
                let init = self.m.id();
                self.m.emit(op::LOAD, &[u, init, p, ALIGNED, 4]);
                self.m.emit(op::STORE, &[old_var, init]);
                let loop_hdr = self.m.id();
                let loop_body = self.m.id();
                let loop_cont = self.m.id();
                let loop_merge = self.m.id();
                self.m.emit(op::BRANCH, &[loop_hdr]);
                self.m.label(loop_hdr);
                self.m.emit(op::LOOP_MERGE, &[loop_merge, loop_cont, 0]);
                self.m.emit(op::BRANCH, &[loop_body]);
                self.m.label(loop_body);
                let cur = self.m.value(op::LOAD, u, &[old_var]);
                let cur_f = self.as_float(cur);
                let val_f = self.as_float(x);
                let want_f = self.m.ext(self.t.f32, mm_op, &[cur_f, val_f]);
                let want = self.as_u32(want_f);
                let prev = self.m.value(op::ATOMIC_COMPARE_EXCHANGE, u, &[p, scope, sem, sem, want, cur]);
                let done = self.bin(op::I_EQUAL, bt, prev, cur);
                self.m.emit(op::STORE, &[old_var, prev]);
                self.m.emit(op::BRANCH_CONDITIONAL, &[done, loop_merge, loop_cont]);
                self.m.label(loop_cont);
                self.m.emit(op::BRANCH, &[loop_hdr]);
                self.m.label(loop_merge);
                self.m.value(op::LOAD, u, &[old_var])
            } else {
                match cmp {
                    Some(c) => self.m.value(o, u, &[p, scope, sem, sem, x, c]),
                    None => self.m.value(o, u, &[p, scope, sem, x]),
                }
            };
            let then_lbl = self.m.cur_label;
            self.end_if(merge);
            if let (Some(reg), Some(old)) = (dst_reg, old_val) {
                let res = self.m.value(op::PHI, u, &[r, then_lbl, old, header]);
                self.write(inst, Reg::V(reg), res, None)?;
            }
            return Ok(());
        }

        Err("a global access")
    }
}
