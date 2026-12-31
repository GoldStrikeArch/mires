// repr(release-speed): /null_niche=[1-9]\d*/
use std::hint::black_box;

struct Payload {
    id: u32,
    score: i32,
}

enum MaybePayload {
    Empty,
    Full(Box<Payload>),
}

#[inline(never)]
fn touch_opt(slot: &mut Option<u32>, next: Option<u32>) -> (usize, i32, i32) {
    let before_len = slot.as_slice().len();
    let before_val = slot.map_or(-1, |v| v as i32);
    if let Some(s) = slot.as_mut_slice().first_mut() {
        *s += 5;
    }
    let mid_val = slot.map_or(-1, |v| v as i32);
    let _old = std::mem::replace(slot, next);
    (before_len, before_val, mid_val)
}

#[inline(never)]
fn inspect_maybe(m: &mut MaybePayload, add: i32) -> i32 {
    match m {
        MaybePayload::Empty => -1,
        MaybePayload::Full(p) => {
            let old = p.score;
            p.score += add;
            old * 10 + p.score + p.id as i32
        }
    }
}

pub fn show() {
    let mut a = black_box(Some(10u32));
    let mut b = black_box(None::<u32>);
    let r1 = touch_opt(&mut a, Some(42));
    let r2 = touch_opt(&mut b, Some(9));
    let mut mp = black_box(MaybePayload::Full(Box::new(Payload { id: 3, score: 7 })));
    let m1 = inspect_maybe(&mut mp, 4);
    let m2 = inspect_maybe(&mut mp, 2);
    mp = black_box(MaybePayload::Empty);
    let m3 = inspect_maybe(&mut mp, 1);
    println!("{r1:?} {a:?} {r2:?} {b:?} {m1} {m2} {m3}");
}
