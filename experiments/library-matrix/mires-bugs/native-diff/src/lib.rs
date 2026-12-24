//! Deterministic random numbers and hashing shared by the tests.

/// Fifty distinct keys with a different lexicographic and numeric order.
pub fn byte_key(i: u32) -> [u8; 4] {
    (i % 50).wrapping_mul(77).to_le_bytes()
}

/// Mulberry32.
pub struct Rng(pub u32);

impl Rng {
    pub fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x6d2b79f5);
        let mut t = (self.0 ^ (self.0 >> 15)).wrapping_mul(1 | self.0);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        t ^ (t >> 14)
    }
    pub fn below(&mut self, n: u32) -> u32 {
        self.next_u32() % n
    }
    pub fn f(&mut self) -> f64 {
        self.next_u32() as f64 / 4294967296.0
    }
}

/// Xorshift64.
pub struct Rng64(pub u64);

impl Rng64 {
    pub fn n(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn below(&mut self, k: u64) -> u64 {
        self.n() % k
    }
}

pub fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x100000001b3).rotate_left(17)
}
