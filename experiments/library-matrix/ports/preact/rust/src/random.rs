use mires::JsString;

#[derive(Clone, Copy)]
pub struct Mulberry32(u32);

impl Mulberry32 {
    pub const fn new(seed: i32) -> Self {
        Self(seed.cast_unsigned())
    }

    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let mut t = (self.0 ^ (self.0 >> 15)).wrapping_mul(1 | self.0);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }

    pub fn below(&mut self, max: usize) -> usize {
        (self.next() * max as f64) as usize
    }
}

/// Hashes the UTF-16 code units, as the reference does.
pub fn hash_string(hash: i32, text: JsString) -> i32 {
    (0..text.len())
        .filter_map(|index| text.code_unit_at(index))
        .fold(hash, |hash, unit| {
            hash.wrapping_mul(31).wrapping_add(i32::from(unit))
        })
}
