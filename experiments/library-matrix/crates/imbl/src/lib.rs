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

use imbl::{HashMap, Vector};

pub fn run(size: u32) -> u32 {
    let keys = size as usize * 3 / 5;
    let mut random = Rng(9);
    let mut map: HashMap<String, u32> = HashMap::new();
    let mut list: Vector<u32> = Vector::new();
    for i in 0..size {
        map = map.update(format!("k{}", random.int(keys)), i);
        let mut next = list.clone();
        next.push_back(i);
        list = next;
        if i % 3 == 0 {
            map = map.without(&format!("k{}", random.int(keys)));
        }
        let at = random.int(list.len());
        list = list.update(at, i);
    }
    list.iter()
        .fold(map.len() as u32, |hash, &value| mix(hash, value))
}
