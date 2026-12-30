//! The generator and the hash of program.mjs.

use std::cell::Cell;

use mires::JsString;

use crate::model::Item;

pub struct Mulberry32(u32);

impl Mulberry32 {
    pub fn new(seed: i32) -> Self {
        Self(seed as u32)
    }

    pub fn next(&mut self) -> f64 {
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
}

/// A running hash of numbers, strings and layouts.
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

    pub fn add_js_text(&self, text: JsString) {
        (0..text.len())
            .filter_map(|index| text.code_unit_at(index))
            .for_each(|unit| self.add(unit.into()));
    }

    /// Grid units are whole numbers or quarters.
    pub fn add_units(&self, units: [f64; 4]) {
        for value in units {
            self.add(if value.is_finite() {
                (value * 4.0) as i32
            } else {
                0
            });
        }
    }

    pub fn add_nothing(&self) {
        self.add(-1);
    }

    pub fn add_layout(&self, layout: &[Item]) {
        for item in layout {
            self.add_text(&item.i);
            self.add_units([item.x.get(), item.y.get(), item.w.get(), item.h.get()]);
            self.add(2 * i32::from(item.is_static) + i32::from(item.moved.get()));
        }
    }
}
