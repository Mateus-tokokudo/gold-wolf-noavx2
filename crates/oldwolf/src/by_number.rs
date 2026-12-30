//! A hash for keys that are numbers nobody chooses: handles, addresses, blocks.
//! Where a map is asked for each access of each draw, the standard one costs more
//! than the search.

use std::hash::{BuildHasher, Hasher};

#[derive(Clone, Copy, Default)]
pub(crate) struct ByNumber;

pub(crate) struct Product(u64);

impl BuildHasher for ByNumber {
    type Hasher = Product;

    #[inline]
    fn build_hasher(&self) -> Product {
        Product(0)
    }
}

impl Hasher for Product {
    #[inline]
    fn finish(&self) -> u64 {
        // The low bits pick the bucket and the top ones tell its entries apart; a
        // product has the most of its key in the middle and above.
        self.0 ^ self.0 >> 32
    }

    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&byte| self.write_u64(byte.into()));
    }

    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(26) ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.write_u64(n.into());
    }

    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

pub(crate) type Map<K, V> = std::collections::HashMap<K, V, ByNumber>;
pub(crate) type Set<K> = std::collections::HashSet<K, ByNumber>;