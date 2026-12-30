//! Inflates zlib streams, a whole one at a time.
//!
//! libdeflate's way (Eric Biggers, MIT, version 1.26: `deflate_decompress.c`
//! and `decompress_template.h`), written again in Rust. Its C has a version for
//! processors with BMI2, but Microsoft's compiler leaves it out before Visual
//! Studio 2022. Here `rustc` builds it wherever the host builds.
//!
//! Copyright 2016 Eric Biggers. Permission is hereby granted, free of charge, to
//! any person obtaining a copy of this software and associated documentation files
//! (the "Software"), to deal in the Software without restriction, including without
//! limitation the rights to use, copy, modify, merge, publish, distribute,
//! sublicense, and/or sell copies of the Software, and to permit persons to whom
//! the Software is furnished to do so, subject to the following conditions: The
//! above copyright notice and this permission notice shall be included in all
//! copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS
//! IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
//! TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
//! NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR
//! ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
//! OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
//! OTHER DEALINGS IN THE SOFTWARE.

use std::arch::x86_64::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// Not a whole zlib stream, or its sum is another.
    Data,
    /// It has more than `out` takes.
    Room,
}

const PRECODE_BITS: u32 = 7;
const LITLEN_BITS: u32 = 11;
const OFFSET_BITS: u32 = 8;
const LONGEST_CODE: usize = 15;
const LITLEN_SYMBOLS: usize = 288;
const OFFSET_SYMBOLS: usize = 32;

const LITERAL: u32 = 0x8000_0000;
const EXCEPTIONAL: u32 = 0x8000;
const SUBTABLE: u32 = 0x4000;
const END_OF_BLOCK: u32 = 0x2000;

/// What one round of the fast loop writes and reads at most: two literals and the
/// longest match, five words of it at a time; and the words it looks ahead.
const ROUND_WRITES: usize = 2 + 258 + 5 * 8 - 1;
const ROUND_READS: usize = (63 + 2 * 11 + 20 + 28_usize).div_ceil(8) + 8;

const PRECODE: [u32; 19] = {
    let mut to = [0; 19];
    let mut i = 0;
    while i < 19 {
        to[i] = (i as u32) << 16;
        i += 1;
    }
    to
};

const LITLEN: [u32; LITLEN_SYMBOLS] = {
    let mut to = [0; LITLEN_SYMBOLS];
    let mut i = 0;
    while i < 256 {
        to[i] = LITERAL | (i as u32) << 16;
        i += 1;
    }
    to[256] = EXCEPTIONAL | END_OF_BLOCK;
    let (mut base, mut symbol) = (3, 257);
    while symbol < 285 {
        let extra = if symbol < 265 { 0 } else { (symbol as u32 - 261) / 4 };
        to[symbol] = base << 16 | extra;
        base += 1 << extra;
        symbol += 1;
    }
    while symbol < LITLEN_SYMBOLS {
        to[symbol] = 258 << 16;
        symbol += 1;
    }
    to
};

const OFFSET: [u32; OFFSET_SYMBOLS] = {
    let mut to = [0; OFFSET_SYMBOLS];
    let (mut base, mut symbol) = (1, 0);
    while symbol < 30 {
        let extra = if symbol < 4 { 0 } else { (symbol as u32 - 2) / 2 };
        to[symbol] = base << 16 | extra;
        base += 1 << extra;
        symbol += 1;
    }
    to[30] = to[29];
    to[31] = to[29];
    to
};

pub struct Inflater {
    precode: [u32; 128],
    /// "enough 288 11 15"
    litlen: [u32; 2342],
    /// "enough 32 8 15"
    offset: [u32; 402],
    /// One code length may be repeated over the end of all of them.
    lens: [u8; LITLEN_SYMBOLS + OFFSET_SYMBOLS + 137],
    sorted: [u16; LITLEN_SYMBOLS],
    litlen_bits: u32,
    /// The tables are those of blocks with the fixed codes.
    fixed: bool,
}

/// Fills `table` for the code with these lengths; the bits its main part takes, or
/// `None` if they make no code.
fn table(table: &mut [u32], lens: &[u8], results: &[u32], mut bits: u32, sorted: &mut [u16], fewer: bool) -> Option<u32> {
    let mut counts = [0_u32; LONGEST_CODE + 2];
    for &len in lens {
        counts[usize::from(len)] += 1;
    }
    let mut longest = LONGEST_CODE;
    while longest > 1 && counts[longest] == 0 {
        longest -= 1;
    }
    if fewer {
        bits = bits.min(longest as u32);
    }
    let mut places = [0_u32; LONGEST_CODE + 2];
    places[1] = counts[0];
    let mut used = 0_u32;
    for len in 1..=longest {
        places[len + 1] = places[len] + counts[len];
        used = (used << 1) + counts[len];
    }
    for (symbol, &len) in lens.iter().enumerate() {
        let place = &mut places[usize::from(len)];
        sorted[*place as usize] = symbol as u16;
        *place += 1;
    }
    let mut symbols = sorted[counts[0] as usize..].iter().map(|&s| results[usize::from(s)]);
    let entry = |result: u32, len: u32| result + (len << 8) + len;
    if used > 1 << longest {
        return None;
    }
    if used < 1 << longest {
        // No codeword at all, or one of a single bit: it gets both.
        let result = if used == 0 {
            results[0]
        } else if used == 1 << (longest - 1) && counts[1] == 1 {
            symbols.next()?
        } else {
            return None;
        };
        table[..1 << bits].fill(entry(result, 1));
        return Some(bits);
    }
    // The next codeword in order, their bits reversed.
    let next = |word: u32, len: u32| {
        let bit = 1 << (31 - (word ^ ((1 << len) - 1)).leading_zeros());
        word & (bit - 1) | bit
    };
    let (mut word, mut len) = (0_u32, 1_u32);
    while counts[len as usize] == 0 {
        len += 1;
    }
    let mut count = counts[len as usize];
    let mut end = 1_usize << len;
    while len <= bits {
        loop {
            table[word as usize] = entry(symbols.next()?, len);
            if word as usize == end - 1 {
                while len < bits {
                    table.copy_within(..end, end);
                    end <<= 1;
                    len += 1;
                }
                return Some(bits);
            }
            word = next(word, len);
            count -= 1;
            if count == 0 {
                break;
            }
        }
        while count == 0 {
            len += 1;
            if len <= bits {
                table.copy_within(..end, end);
                end <<= 1;
            }
            count = counts[len as usize];
        }
    }
    // Longer ones go to tables behind the main one.
    end = 1 << bits;
    let (mut prefix, mut start) = (u32::MAX, 0);
    loop {
        let low = word & ((1 << bits) - 1);
        if low != prefix {
            prefix = low;
            start = end;
            let mut sub = len - bits;
            let mut used = count;
            while used < 1 << sub {
                sub += 1;
                used = (used << 1) + counts[(bits + sub) as usize];
            }
            end = start + (1 << sub);
            table[prefix as usize] = (start as u32) << 16 | EXCEPTIONAL | SUBTABLE | sub << 8 | bits;
        }
        let entry = entry(symbols.next()?, len - bits);
        let mut at = start + (word >> bits) as usize;
        while at < end {
            table[at] = entry;
            at += 1 << (len - bits);
        }
        if word == (1 << len) - 1 {
            return Some(bits);
        }
        word = next(word, len);
        count -= 1;
        while count == 0 {
            len += 1;
            count = counts[len as usize];
        }
    }
}

/// The bits of the stream. `left`: only its low byte counts, what is above is what
/// subtracting whole table entries leaves there.
struct Bits {
    held: u64,
    left: u32,
    /// Zero bytes taken for want of others.
    over: usize,
    next: *const u8,
    end: *const u8,
}

impl Bits {
    #[inline(always)]
    fn has(&self) -> u32 {
        self.left & 0xff
    }

    #[inline(always)]
    fn take(&mut self, n: u32) {
        self.held = self.held.wrapping_shr(n);
        self.left = self.left.wrapping_sub(n);
    }

    /// To at least 56 bits.
    ///
    /// # Safety
    /// Eight bytes at `next` are there to read.
    #[inline(always)]
    unsafe fn refill_fast(&mut self) {
        // SAFETY: as the caller says.
        let word = unsafe { self.next.cast::<u64>().read_unaligned() };
        self.held |= word.to_le().wrapping_shl(self.left);
        self.next = self.next.wrapping_add(7 - (self.left >> 3 & 7) as usize);
        self.left |= 56;
    }

    #[inline(always)]
    fn refill(&mut self) -> Result<(), Error> {
        if self.end as usize - self.next as usize >= 8 {
            // SAFETY: just looked at.
            unsafe { self.refill_fast() };
            return Ok(());
        }
        while self.has() < 56 {
            if self.next != self.end {
                // SAFETY: before the end of the input.
                self.held |= u64::from(unsafe { self.next.read() }) << self.has();
                self.next = self.next.wrapping_add(1);
            } else {
                self.over += 1;
                if self.over > 8 {
                    return Err(Error::Data);
                }
            }
            self.left += 8;
        }
        Ok(())
    }
}

impl Default for Inflater {
    fn default() -> Inflater {
        Inflater {
            precode: [0; 128],
            litlen: [0; 2342],
            offset: [0; 402],
            lens: [0; _],
            sorted: [0; LITLEN_SYMBOLS],
            litlen_bits: 0,
            fixed: false,
        }
    }
}

/// Whether this processor can run it.
pub fn can() -> bool {
    is_x86_feature_detected!("bmi2") && is_x86_feature_detected!("avx2")
}

impl Inflater {
    /// Inflates a zlib stream; the bytes written, all of `out` or fewer.
    pub fn zlib(&mut self, source: &[u8], out: &mut [u8]) -> Result<usize, Error> {
        assert!(can());
        let [head, flags, body @ .., a, b, c, d] = source else { return Err(Error::Data) };
        let head_word = u16::from_be_bytes([*head, *flags]);
        if head_word % 31 != 0 || head & 0xf != 8 || head >> 4 > 7 || flags >> 5 & 1 != 0 {
            return Err(Error::Data);
        }
        // SAFETY: the processor has what they need.
        let (read, written) = unsafe { self.deflate(body, out) }?;
        // Where the stream ends, which may be before the end of `source`.
        let sum = match source.get(2 + read..2 + read + 4) {
            Some(sum) => u32::from_be_bytes([sum[0], sum[1], sum[2], sum[3]]),
            None => u32::from_be_bytes([*a, *b, *c, *d]),
        };
        // SAFETY: as above.
        if unsafe { adler(&out[..written]) } != sum { Err(Error::Data) } else { Ok(written) }
    }

    /// The code lengths of a block with codes of its own; how many are for lengths
    /// and literals, and how many for offsets.
    fn codes(&mut self, bits: &mut Bits) -> Result<(usize, usize), Error> {
        const ORDER: [u8; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
        let litlens = 257 + (bits.held >> 3 & 31) as usize;
        let offsets = 1 + (bits.held >> 8 & 31) as usize;
        let given = 4 + (bits.held >> 13 & 15) as usize;
        let mut lens = [0_u8; 19];
        lens[16] = (bits.held >> 17 & 7) as u8;
        bits.take(20);
        bits.refill()?;
        for &at in &ORDER[1..given] {
            lens[usize::from(at)] = (bits.held & 7) as u8;
            bits.take(3);
        }
        table(&mut self.precode, &lens, &PRECODE, PRECODE_BITS, &mut self.sorted, false).ok_or(Error::Data)?;
        let (all, mut at) = (litlens + offsets, 0);
        while at < all {
            if bits.has() < 14 {
                bits.refill()?;
            }
            let entry = self.precode[(bits.held & 127) as usize];
            bits.take(entry & 0xff);
            let mut again = |least: usize, n: u32| {
                let count = least + (bits.held & ((1 << n) - 1)) as usize;
                bits.take(n);
                count
            };
            let (len, count) = match entry >> 16 {
                16 if at == 0 => return Err(Error::Data),
                16 => (self.lens[at - 1], again(3, 2)),
                17 => (0, again(3, 3)),
                18 => (0, again(11, 7)),
                len => (len as u8, 1),
            };
            self.lens[at..at + count].fill(len);
            at += count;
        }
        if at == all { Ok((litlens, offsets)) } else { Err(Error::Data) }
    }

    /// Inflates a raw stream: the bytes read and written.
    #[target_feature(enable = "bmi2,avx2")]
    fn deflate(&mut self, source: &[u8], out: &mut [u8]) -> Result<(usize, usize), Error> {
        let source_ends = source.as_ptr_range();
        let mut bits = Bits { held: 0, left: 0, over: 0, next: source_ends.start, end: source_ends.end };
        let ends = out.as_mut_ptr_range();
        let (first, end) = (ends.start, ends.end);
        let mut to = first;
        let fast_out = end.wrapping_sub(out.len().min(ROUND_WRITES));
        let fast_in = source_ends.end.wrapping_sub(source.len().min(ROUND_READS));
        loop {
            bits.refill()?;
            let last = bits.held & 1 != 0;
            match bits.held >> 1 & 3 {
                0 => {
                    // As it is, from the next whole byte: back over what was only looked at.
                    let ahead = (bits.has() - 3 >> 3) as usize;
                    if bits.over > ahead {
                        return Err(Error::Data);
                    }
                    let at = bits.next as usize - source_ends.start as usize - (ahead - bits.over);
                    let [a, b, c, d, rest @ ..] = &source[at..] else { return Err(Error::Data) };
                    let len = u16::from_le_bytes([*a, *b]);
                    if len != !u16::from_le_bytes([*c, *d]) {
                        return Err(Error::Data);
                    }
                    let len = usize::from(len);
                    if len > end as usize - to as usize {
                        return Err(Error::Room);
                    }
                    let from = rest.get(..len).ok_or(Error::Data)?;
                    // SAFETY: `len` bytes are left in `out`, which is not the source.
                    unsafe { to.copy_from_nonoverlapping(from.as_ptr(), len) };
                    to = to.wrapping_add(len);
                    bits = Bits { held: 0, left: 0, over: 0, next: source[at + 4 + len..].as_ptr(), end: bits.end };
                }
                3 => return Err(Error::Data),
                kind => {
                    if kind == 2 {
                        self.fixed = false;
                        let (litlens, offsets) = self.codes(&mut bits)?;
                        self.tables(litlens, offsets)?;
                    } else {
                        bits.take(3);
                        if !self.fixed {
                            self.lens[..144].fill(8);
                            self.lens[144..256].fill(9);
                            self.lens[256..280].fill(7);
                            self.lens[280..288].fill(8);
                            self.lens[288..320].fill(5);
                            self.tables(LITLEN_SYMBOLS, OFFSET_SYMBOLS)?;
                            self.fixed = true;
                        }
                    }
                    let ended = if bits.next < fast_in && to.cast_const() < fast_out {
                        // SAFETY: a round's bytes are there on both sides, and it looks again before the next.
                        unsafe { self.fast(&mut bits, &mut to, first, fast_in, fast_out) }?
                    } else {
                        false
                    };
                    if !ended {
                        // SAFETY: `to` is in `out`.
                        unsafe { self.careful(&mut bits, &mut to, first, end) }?;
                    }
                }
            }
            if last {
                break;
            }
        }
        // Were any of the zero bytes used that are not there?
        let ahead = (bits.has() >> 3) as usize;
        if bits.over > ahead {
            return Err(Error::Data);
        }
        let read = bits.next as usize - source_ends.start as usize - (ahead - bits.over);
        Ok((read, to as usize - first as usize))
    }

    fn tables(&mut self, litlens: usize, offsets: usize) -> Result<(), Error> {
        let (litlen, rest) = self.lens.split_at(litlens);
        table(&mut self.offset, &rest[..offsets], &OFFSET, OFFSET_BITS, &mut self.sorted, false).ok_or(Error::Data)?;
        self.litlen_bits = table(&mut self.litlen, litlen, &LITLEN, LITLEN_BITS, &mut self.sorted, true).ok_or(Error::Data)?;
        Ok(())
    }

    /// Rounds of up to three literals or two and a match, while a whole round has
    /// room. `true`: the block ended.
    ///
    /// # Safety
    /// [`ROUND_READS`] bytes are left behind `fast_in`, [`ROUND_WRITES`] behind
    /// `fast_out`; `bits.next` and `to` are before those; `first..to` was written.
    #[target_feature(enable = "bmi2,avx2")]
    #[inline]
    unsafe fn fast(&self, held: &mut Bits, at: &mut *mut u8, first: *mut u8, fast_in: *const u8, fast_out: *mut u8) -> Result<bool, Error> {
        // Of our own for the time: the compiler keeps them in registers.
        let mut bits = Bits { ..*held };
        let mut to = *at;
        let (litlen, offsets) = (self.litlen.as_ptr(), self.offset.as_ptr());
        let mask = (1_u64 << self.litlen_bits) - 1;
        // SAFETY (all below): a table's entries lead only into the table, whose main part
        // has `mask` + 1 of them; the bounds of input and output are as the caller says,
        // a round takes at most `ROUND_READS` and gives at most `ROUND_WRITES`.
        unsafe {
            let load = |table: *const u32, at: u64| *table.add(at as usize);
            macro_rules! literal {
                ($entry:expr) => {
                    to.write(($entry >> 16) as u8);
                    to = to.add(1);
                };
            }
            bits.refill_fast();
            let mut entry = load(litlen, bits.held & mask);
            let ended = 'rounds: loop {
                'round: {
                    let mut saved = bits.held;
                    bits.held = bits.held.wrapping_shr(entry);
                    bits.left = bits.left.wrapping_sub(entry);
                    if entry & LITERAL != 0 {
                        let next = load(litlen, bits.held & mask);
                        saved = bits.held;
                        bits.held = bits.held.wrapping_shr(next);
                        bits.left = bits.left.wrapping_sub(next);
                        literal!(entry);
                        entry = next;
                        if entry & LITERAL != 0 {
                            let next = load(litlen, bits.held & mask);
                            saved = bits.held;
                            bits.held = bits.held.wrapping_shr(next);
                            bits.left = bits.left.wrapping_sub(next);
                            literal!(entry);
                            entry = next;
                            if entry & LITERAL != 0 {
                                let next = load(litlen, bits.held & mask);
                                bits.refill_fast();
                                literal!(entry);
                                entry = next;
                                break 'round;
                            }
                        }
                    }
                    if entry & EXCEPTIONAL != 0 {
                        std::hint::cold_path();
                        if entry & END_OF_BLOCK != 0 {
                            break 'rounds true;
                        }
                        entry = load(litlen, u64::from(entry >> 16) + _bzhi_u64(bits.held, entry >> 8 & 0x3f));
                        saved = bits.held;
                        bits.held = bits.held.wrapping_shr(entry);
                        bits.left = bits.left.wrapping_sub(entry);
                        if entry & LITERAL != 0 {
                            let next = load(litlen, bits.held & mask);
                            bits.refill_fast();
                            literal!(entry);
                            entry = next;
                            break 'round;
                        }
                        if entry & END_OF_BLOCK != 0 {
                            break 'rounds true;
                        }
                    }
                    let len = (entry >> 16) as usize + _bzhi_u64(saved, entry).wrapping_shr(entry >> 8) as usize;
                    entry = load(offsets, bits.held & 0xff);
                    if entry & EXCEPTIONAL != 0 {
                        std::hint::cold_path();
                        if bits.has() < 28 + LITLEN_BITS - 1 {
                            bits.refill_fast();
                        }
                        bits.held >>= OFFSET_BITS;
                        bits.left = bits.left.wrapping_sub(OFFSET_BITS);
                        entry = load(offsets, u64::from(entry >> 16) + _bzhi_u64(bits.held, entry >> 8 & 0x3f));
                    } else if bits.has() < 21 + LITLEN_BITS - 1 {
                        bits.refill_fast();
                    }
                    let saved = bits.held;
                    bits.held = bits.held.wrapping_shr(entry);
                    bits.left = bits.left.wrapping_sub(entry);
                    let offset = (entry >> 16) as usize + _bzhi_u64(saved, entry).wrapping_shr(entry >> 8) as usize;
                    if offset > to as usize - first as usize {
                        std::hint::cold_path();
                        return Err(Error::Data);
                    }
                    let mut from = to.sub(offset).cast_const();
                    let mut dst = to;
                    to = to.add(len);
                    entry = load(litlen, bits.held & mask);
                    bits.refill_fast();
                    macro_rules! word {
                        ($step:expr) => {
                            dst.cast::<u64>().write_unaligned(from.cast::<u64>().read_unaligned());
                            from = from.add($step);
                            dst = dst.add($step);
                        };
                    }
                    if offset >= 8 {
                        loop {
                            word!(8);
                            word!(8);
                            word!(8);
                            word!(8);
                            word!(8);
                            if dst >= to {
                                break;
                            }
                        }
                    } else if offset == 1 {
                        let byte = _mm256_set1_epi8(from.read() as i8);
                        loop {
                            dst.cast::<__m256i>().write_unaligned(byte);
                            dst = dst.add(32);
                            if dst >= to {
                                break;
                            }
                        }
                    } else {
                        word!(offset);
                        word!(offset);
                        loop {
                            word!(offset);
                            word!(offset);
                            if dst >= to {
                                break;
                            }
                        }
                    }
                }
                if bits.next >= fast_in || to >= fast_out {
                    // The entry looked ahead takes no bits yet.
                    break false;
                }
            };
            *held = bits;
            *at = to;
            Ok(ended)
        }
    }

    /// One by one to the block's end, near the end of either side.
    ///
    /// # Safety
    /// `first..end` is one piece to write, `at` in it, and all before it was written.
    #[target_feature(enable = "bmi2,avx2")]
    unsafe fn careful(&self, bits: &mut Bits, at: &mut *mut u8, first: *mut u8, end: *mut u8) -> Result<(), Error> {
        let mask = (1_u64 << self.litlen_bits) - 1;
        let part = |bits: &Bits, entry: u32| ((entry >> 16) + _bzhi_u64(bits.held, entry >> 8 & 0x3f) as u32) as usize;
        let value = |held: u64, entry: u32| (entry >> 16) as usize + _bzhi_u64(held, entry).wrapping_shr(entry >> 8) as usize;
        loop {
            bits.refill()?;
            let mut entry = self.litlen[(bits.held & mask) as usize];
            let mut saved = bits.held;
            bits.take_entry(entry);
            if entry & SUBTABLE != 0 {
                entry = self.litlen[part(bits, entry)];
                saved = bits.held;
                bits.take_entry(entry);
            }
            let left = end as usize - *at as usize;
            if entry & LITERAL != 0 {
                if left == 0 {
                    return Err(Error::Room);
                }
                // SAFETY: a byte is left.
                unsafe { at.write((entry >> 16) as u8) };
                *at = at.wrapping_add(1);
                continue;
            }
            if entry & END_OF_BLOCK != 0 {
                return Ok(());
            }
            let len = value(saved, entry);
            if len > left {
                return Err(Error::Room);
            }
            entry = self.offset[(bits.held & 0xff) as usize];
            if entry & EXCEPTIONAL != 0 {
                bits.take(OFFSET_BITS);
                entry = self.offset[part(bits, entry)];
            }
            let offset = value(bits.held, entry);
            bits.take_entry(entry);
            if offset > *at as usize - first as usize {
                return Err(Error::Data);
            }
            for _ in 0..len {
                // SAFETY: `len` bytes are left, and `offset` before them are written.
                unsafe { at.write(at.sub(offset).read()) };
                *at = at.wrapping_add(1);
            }
        }
    }
}

impl Bits {
    /// What an entry of a table takes: its low byte.
    #[inline(always)]
    fn take_entry(&mut self, entry: u32) {
        self.held = self.held.wrapping_shr(entry);
        self.left = self.left.wrapping_sub(entry);
    }
}

/// The Adler-32 of `bytes`.
#[target_feature(enable = "avx2")]
fn adler(bytes: &[u8]) -> u32 {
    const PRIME: u32 = 65521;
    /// So many 32s of bytes before the sums could run over.
    const MOST: usize = 5552 / 32;
    let (mut a, mut b) = (1_u32, 0_u32);
    let (blocks, rest) = bytes.as_chunks::<32>();
    let weights = _mm256_setr_epi8(
        32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
    );
    let (ones, zero) = (_mm256_set1_epi16(1), _mm256_setzero_si256());
    let add = |x: __m256i| {
        // SAFETY: as many bytes.
        let lanes: [u32; 8] = unsafe { std::mem::transmute(x) };
        lanes.iter().fold(0_u32, |all, lane| all.wrapping_add(*lane))
    };
    for some in blocks.chunks(MOST) {
        let (mut sum, mut before, mut weighted) = (zero, zero, zero);
        for block in some {
            // SAFETY: 32 bytes.
            let x = unsafe { _mm256_loadu_si256(block.as_ptr().cast()) };
            before = _mm256_add_epi32(before, sum);
            sum = _mm256_add_epi32(sum, _mm256_sad_epu8(x, zero));
            weighted = _mm256_add_epi32(weighted, _mm256_madd_epi16(_mm256_maddubs_epi16(x, weights), ones));
        }
        b = (b + a * (some.len() as u32 * 32) + 32 * add(before) + add(weighted)) % PRIME;
        a = (a + add(sum)) % PRIME;
    }
    for &byte in rest {
        a += u32::from(byte);
        b += a;
    }
    (b % PRIME) << 16 | a % PRIME
}

#[cfg(test)]
mod tests {
    use super::*;
    use libdeflater::{CompressionLvl, Compressor, DecompressionError as D, Decompressor};
    use std::time::{Duration, Instant};

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() >> 20) as usize % n.max(1)
        }
    }

    /// Bytes of one of seven kinds: noise, one byte, a period, few symbols, matches
    /// from everywhere, a wave, uneven symbols.
    fn plain(r: &mut Rng) -> Vec<u8> {
        let most = [40, 2000, 70_000, 300_000][r.below(4)];
        let (n, kind, period) = (r.below(most), r.below(7), 1 + r.below(300));
        let mut v = Vec::with_capacity(n + 400);
        while v.len() < n {
            let i = v.len();
            let byte = match kind {
                0 => r.next() as u8,
                1 => 7,
                2 if i < period => r.next() as u8,
                2 => v[i - period],
                3 => r.next() as u8 & 15,
                4 => {
                    if i > 0 && r.below(3) != 0 {
                        let back = 1 + r.below(i.min(40_000));
                        for _ in 0..3 + r.below(300) {
                            v.push(v[v.len() - back]);
                        }
                    }
                    r.next() as u8 & 63
                }
                5 => ((i as f32 * 0.01).sin() * 100.0) as i8 as u8 ^ (r.next() as u8 & 1),
                _ => (r.next() as u8).leading_zeros() as u8 * 17,
            };
            v.push(byte);
        }
        v.truncate(n);
        v
    }

    fn spoil(r: &mut Rng, s: &mut Vec<u8>) {
        match r.below(5) {
            0 => s.truncate(r.below(s.len())),
            1 => {
                let at = r.below(s.len());
                s[at] ^= 1 << r.below(8);
            }
            2 => {
                let at = r.below(s.len().min(200));
                s[at] = r.next() as u8;
            }
            3 => (0..r.below(20)).for_each(|_| s.push(r.next() as u8)),
            _ => {
                let at = 2 + r.below(s.len() - 2);
                s.iter_mut().skip(at).take(30).for_each(|b| *b = r.next() as u8);
            }
        }
    }

    /// The same bytes and the same refusals as libdeflate, for good streams, spoiled
    /// ones and too little room, and nothing written outside.
    #[test]
    fn it_does_what_libdeflate_does() {
        if !can() {
            return;
        }
        let run = |seed: u64| {
            let mut r = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
            let (mut ours, mut theirs) = (Inflater::default(), Decompressor::new());
            let (start, mut good, mut bad) = (Instant::now(), 0, 0);
            while start.elapsed() < Duration::from_secs(4) {
                let p = plain(&mut r);
                let mut c = Compressor::new(CompressionLvl::new(r.below(13) as i32).unwrap());
                let mut z = vec![0; c.zlib_compress_bound(p.len())];
                let n = c.zlib_compress(&p, &mut z).unwrap();
                z.truncate(n);
                for round in 0..12 {
                    let mut s = z.clone();
                    if round > 1 {
                        spoil(&mut r, &mut s);
                    }
                    let room = match r.below(4) {
                        0 if round > 0 => r.below(p.len() + 1),
                        1 if round > 0 => p.len() + r.below(600),
                        _ => p.len(),
                    };
                    // A border on both sides shows a write outside.
                    let (mut a, mut b) = (vec![0xa5_u8; room + 128], vec![0_u8; room]);
                    let one = ours.zlib(&s, &mut a[64..64 + room]);
                    let other = theirs.zlib_decompress(&s, &mut b);
                    assert!(a[..64].iter().chain(&a[64 + room..]).all(|&x| x == 0xa5), "outside");
                    match (one, other) {
                        (Ok(m), Ok(n)) => {
                            assert!(m == n && a[64..64 + n] == b[..n]);
                            good += 1;
                        }
                        (Err(Error::Data), Err(D::BadData)) | (Err(Error::Room), Err(D::InsufficientSpace)) => bad += 1,
                        (one, other) => panic!("seed {seed} round {round}: {one:?} {other:?} of {} into {room}", s.len()),
                    }
                    assert!(round != 0 || one == Ok(p.len()) && a[64..64 + room] == p[..]);
                }
            }
            assert!(good > 100 && bad > 100, "{good} {bad}");
        };
        std::thread::scope(|s| (1..4).for_each(|seed| drop(s.spawn(move || run(seed)))));
    }

    /// `VICTORY_INFLATE_LIST`: a file with lines of offset, packed and unpacked length
    /// and path, tabs between. One thread, by turns; run it with nothing else running.
    #[test]
    #[ignore = "offline measure of the title's own loads"]
    fn speed_of_real_loads() {
        use std::{collections::HashMap, fs::File, io::{Read, Seek, SeekFrom}};
        let list = std::fs::read_to_string(std::env::var("VICTORY_INFLATE_LIST").unwrap()).unwrap();
        let mut files = HashMap::new();
        let mut loads = Vec::new();
        for line in list.lines() {
            let mut parts = line.split('\t');
            let mut number = || parts.next().unwrap().parse::<u64>().unwrap();
            let (offset, packed, size) = (number(), number(), number());
            let path = parts.next().unwrap();
            let file = files.entry(path.to_owned()).or_insert_with(|| File::open(path).unwrap());
            let mut bytes = vec![0; packed as usize];
            file.seek(SeekFrom::Start(offset)).unwrap();
            file.read_exact(&mut bytes).unwrap();
            loads.push((bytes, size as usize));
        }
        let most = loads.iter().map(|l| l.1).max().unwrap();
        let (mut a, mut b) = (vec![0_u8; most], vec![0_u8; most]);
        let (mut ours, mut theirs) = (Inflater::default(), Decompressor::new());
        let (mut all, mut same) = (0, 0);
        for (bytes, size) in &loads {
            let (one, other) = (ours.zlib(bytes, &mut a[..*size]).ok(), theirs.zlib_decompress(bytes, &mut b[..*size]).ok());
            assert_eq!(one, other);
            assert!(a[..*size] == b[..*size]);
            same += usize::from(one.is_some());
            all += one.unwrap_or(0);
        }
        let mut took = [[0.0_f64; 7]; 2];
        for turn in 0..7 {
            let start = Instant::now();
            loads.iter().for_each(|(bytes, size)| _ = std::hint::black_box(theirs.zlib_decompress(bytes, &mut b[..*size])));
            took[0][turn] = start.elapsed().as_secs_f64();
            let start = Instant::now();
            loads.iter().for_each(|(bytes, size)| _ = std::hint::black_box(ours.zlib(bytes, &mut a[..*size])));
            took[1][turn] = start.elapsed().as_secs_f64();
        }
        let mib = all as f64 / f64::from(1 << 20);
        for (name, mut took) in ["libdeflate", "ours"].into_iter().zip(took) {
            took.sort_by(f64::total_cmp);
            println!("{name}: best {:.0} middle {:.0} MiB/s, {:.3} ms/MiB", mib / took[0], mib / took[3], took[3] * 1e3 / mib);
        }
        println!("{same} of {} streams, {mib:.1} MiB, all the same bytes", loads.len());
    }
}
