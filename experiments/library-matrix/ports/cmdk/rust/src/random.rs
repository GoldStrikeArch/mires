//! The generator and the hash of program.mjs.

use std::cell::Cell;

pub struct Mulberry32(u32);

impl Mulberry32 {
    pub fn new(seed: i32) -> Self {
        Self(seed as u32)
    }

    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(1 | t);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }

    /// A whole number below `n`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() * n as f64) as usize
    }

    pub fn pick<'a, T>(&mut self, values: &'a [T]) -> &'a T {
        &values[self.below(values.len())]
    }
}

/// A running hash of numbers and UTF-16 units.
#[derive(Default)]
pub struct Hash(Cell<i32>);

impl Hash {
    pub fn value(&self) -> i32 {
        self.0.get()
    }

    pub fn add(&self, next: i32) {
        self.0.set(self.0.get().wrapping_mul(31).wrapping_add(next));
    }

    pub fn add_text(&self, text: &str) {
        text.encode_utf16().for_each(|unit| self.add(unit.into()));
    }
}
