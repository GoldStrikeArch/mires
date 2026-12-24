//! The random sources: lcg.js and jiggle.js of d3-force, and the driver's mulberry32.

/// lcg.js; every force of a simulation draws from the same one.
pub struct Lcg(f64);

impl Lcg {
    pub fn new() -> Self {
        Self(1.0)
    }

    fn next(&mut self) -> f64 {
        self.0 = (1_664_525.0 * self.0 + 1_013_904_223.0) % 4_294_967_296.0;
        self.0 / 4_294_967_296.0
    }

    /// jiggle.js
    pub fn jiggle(&mut self) -> f64 {
        (self.next() - 0.5) * 1e-6
    }
}

pub struct Mulberry32(u32);

impl Mulberry32 {
    pub fn new(seed: u32) -> Self {
        Self(seed)
    }

    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let s = self.0;
        let mut t = (s ^ (s >> 15)).wrapping_mul(1 | s);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }

    /// `Math.floor(next() * n)`
    pub fn int(&mut self, n: usize) -> usize {
        (self.next() * n as f64).floor() as usize
    }
}
