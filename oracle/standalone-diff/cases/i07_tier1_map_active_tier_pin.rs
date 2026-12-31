// repr(release-speed): chosen=native-map-tier1

use std::collections::HashMap;
use std::hint::black_box;
use std::mem;

#[inline(never)]
fn update_map(m: &mut HashMap<u32, i32>, key: u32, delta: i32) -> i32 {
    let before = m.get(&key).copied().unwrap_or(-1);
    *m.entry(key).or_insert(0) += delta;
    let after = m.get(&key).copied().unwrap_or(-1);
    before * 100 + after
}

pub fn show() {
    let mut m: HashMap<u32, i32> = HashMap::new();
    for i in 0..black_box(6u32) {
        m.insert(i, (i as i32) * 3);
    }
    let snap = m.clone();
    let r1 = update_map(&mut m, black_box(2), black_box(10));
    let r2 = update_map(&mut m, black_box(9), black_box(5));
    m.retain(|k, v| (*k & 1) == 0 || *v > 10);
    let len_before_take = m.len();
    let taken = mem::take(&mut m);
    let len_after_take = m.len();
    let mut keys: Vec<(u32, i32)> = taken.into_iter().collect();
    keys.sort();
    println!(
        "{r1} {r2} {} {len_before_take} {len_after_take} {keys:?}",
        snap.get(&2).copied().unwrap_or(-1)
    );
}
