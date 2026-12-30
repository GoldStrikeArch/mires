/// mulberry32: a seeded generator of [0, 1).
pub struct Mulberry32(pub u32);

impl Mulberry32 {
    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let s = self.0;
        let mut t = (s ^ (s >> 15)).wrapping_mul(1 | s);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }

    pub fn below(&mut self, n: u32) -> u32 {
        (self.next() * f64::from(n)) as u32
    }
}
