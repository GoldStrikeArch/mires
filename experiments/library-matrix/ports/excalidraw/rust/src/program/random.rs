use std::cell::Cell;

/// mulberry32: a seeded generator of [0, 1). The editor and the generator share one.
pub struct Mulberry32(Cell<u32>);

impl Mulberry32 {
    pub fn new(seed: i32) -> Mulberry32 {
        Mulberry32(Cell::new(seed as u32))
    }

    pub fn next(&self) -> f64 {
        let s = self.0.get().wrapping_add(0x6d2b_79f5);
        self.0.set(s);
        let mut t = (s ^ (s >> 15)).wrapping_mul(1 | s);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }

    pub fn below(&self, count: u32) -> u32 {
        (self.next() * f64::from(count)) as u32
    }

    pub fn is_one_in(&self, count: u32) -> bool {
        self.below(count) == 0
    }

    pub fn pick<'a, T>(&self, choices: &'a [T]) -> &'a T {
        &choices[self.below(choices.len() as u32) as usize]
    }
}
