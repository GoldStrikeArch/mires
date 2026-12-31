// repr(release-speed): !chosen=native-map-tier1

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::hint::black_box;
use std::mem;

#[derive(Clone, Debug, PartialOrd, Ord)]
struct ModKey(u32);

impl PartialEq for ModKey {
    fn eq(&self, other: &Self) -> bool {
        self.0 % 5 == other.0 % 5
    }
}

impl Eq for ModKey {}

impl Hash for ModKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.0 % 5).hash(state);
    }
}

#[inline(never)]
fn update_custom(m: &mut HashMap<ModKey, i32>, key: u32, delta: i32) -> i32 {
    let k = ModKey(key);
    let before = m.get(&k).copied().unwrap_or(-1);
    *m.entry(k.clone()).or_insert(0) += delta;
    let after = m.get(&k).copied().unwrap_or(-1);
    before * 100 + after
}

pub fn show() {
    let mut m: HashMap<ModKey, i32> = HashMap::new();
    for i in 0..black_box(12u32) {
        *m.entry(ModKey(i)).or_insert(0) += i as i32;
    }
    let snap = m.clone();
    let r1 = update_custom(&mut m, black_box(7), black_box(10));
    let r2 = update_custom(&mut m, black_box(2), black_box(5));
    let taken = mem::take(&mut m);
    let mut pairs: Vec<(u32, i32)> = taken.into_iter().map(|(k, v)| (k.0 % 5, v)).collect();
    pairs.sort();
    println!(
        "{r1} {r2} {} {} {pairs:?}",
        snap.get(&ModKey(2)).copied().unwrap_or(-1),
        m.len()
    );
}
