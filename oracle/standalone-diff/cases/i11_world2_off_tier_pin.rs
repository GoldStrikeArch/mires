// repr(release-speed): w2=Off

use std::hint::black_box;

struct Record {
    key: u32,
    data: Vec<u32>,
}

#[inline(never)]
fn mutate_world1(rec: &mut Record, add: u32) -> u32 {
    let before = rec.data.iter().copied().sum::<u32>();
    rec.data.push(add);
    rec.data[0] = rec.data[0].wrapping_add(rec.key);
    let after = rec.data.iter().copied().sum::<u32>();
    before * 100 + after
}

pub fn show() {
    let mut r = Record {
        key: black_box(7),
        data: vec![black_box(1), 2, 3],
    };
    let s1 = mutate_world1(&mut r, black_box(10));
    let s2 = mutate_world1(&mut r, black_box(20));
    println!("{s1} {s2} {:?}", r.data);
}
