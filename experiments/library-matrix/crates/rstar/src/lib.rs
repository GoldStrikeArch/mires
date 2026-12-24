struct Rng(u32);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6D2B_79F5);
        let s = self.0;
        let mut t = (s ^ (s >> 15)).wrapping_mul(1 | s);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }
}

fn mix(hash: u32, value: u32) -> u32 {
    hash.wrapping_mul(31).wrapping_add(value)
}

#[cfg(mires)]
#[mires::js_export(raw)]
pub fn bench(size: u32) -> u32 {
    run(size)
}

use rstar::{primitives::Rectangle, RTree, AABB};

pub fn run(size: u32) -> u32 {
    let size = size as usize;
    let mut random = Rng(2);
    let mut corners = |extra: f64| {
        let (x, y) = (random.next() * 1e4, random.next() * 1e4);
        (
            [x, y],
            [
                x + random.next() * 20.0 + extra,
                y + random.next() * 20.0 + extra,
            ],
        )
    };
    let mut rect = |_| {
        let (low, high) = corners(0.0);
        Rectangle::from_corners(low, high)
    };
    let mut tree = RTree::bulk_load((0..size).map(&mut rect).collect::<Vec<_>>());
    for i in 0..size / 5 {
        tree.insert(rect(i));
    }
    let mut hits = 0;
    for _ in 0..size / 10 {
        let (low, high) = corners(200.0);
        hits = mix(
            hits,
            tree.locate_in_envelope_intersecting(AABB::from_corners(low, high))
                .count() as u32,
        );
    }
    hits
}
