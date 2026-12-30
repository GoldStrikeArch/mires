//! The random generator of roughjs, which the package also takes its nonces from.

use std::cell::Cell;

/// A seed is never 0, where roughjs would fall back to `Math.random`.
#[derive(Clone)]
pub struct Random(Cell<i32>);

const RANGE: f64 = 2_147_483_648.0;

impl Random {
    pub const fn new(seed: i32) -> Random {
        Random(Cell::new(seed))
    }

    pub fn next(&self) -> f64 {
        let seed = self.0.get().wrapping_mul(48271);
        self.0.set(seed);
        f64::from(seed & i32::MAX) / RANGE
    }
}

thread_local! {
    static SHARED: Random = const { Random::new(1) };
}

pub fn reseed(seed: i32) {
    SHARED.with(|random| random.0.set(seed));
}

/// A new seed or version nonce.
pub fn integer() -> i32 {
    SHARED.with(|random| (random.next() * RANGE) as i32)
}
