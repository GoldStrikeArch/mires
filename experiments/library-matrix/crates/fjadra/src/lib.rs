struct Rng(u32);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6D2B_79F5);
        let s = self.0;
        let mut t = (s ^ (s >> 15)).wrapping_mul(1 | s);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }
    fn int(&mut self, n: usize) -> usize {
        (self.next() * n as f64) as usize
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

use fjadra::{Collide, Link, ManyBody, Node, SimulationBuilder};

pub fn run(size: u32) -> u32 {
    let size = size as usize;
    let mut random = Rng(6);
    let links: Vec<(usize, usize)> = (0..size * 3 / 2)
        .map(|_| {
            let source = random.int(size);
            (source, random.int(size))
        })
        .collect();
    let mut simulation = SimulationBuilder::new()
        .build((0..size).map(|_| Node::default()))
        .add_force("charge", ManyBody::new())
        .add_force("link", Link::new(links))
        .add_force("collide", Collide::new().radius(|_| 4.0));
    simulation.tick(30);
    simulation.positions().flatten().fold(0, |hash, value| {
        mix(hash, (value * 8.0).round() as i32 as u32)
    })
}
