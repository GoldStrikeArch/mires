// repr(release-speed): /sentinel_niche=[1-9]\d*/
use std::hint::black_box;

#[inline(never)]
fn step_nested(slot: &mut Option<Option<u32>>, next: Option<Option<u32>>) -> (i32, i32) {
    let before = match slot {
        None => -2,
        Some(None) => -1,
        Some(Some(v)) => {
            let old = *v as i32;
            *v += 3;
            old
        }
    };
    let mid = match *slot {
        None => -2,
        Some(None) => -1,
        Some(Some(v)) => v as i32,
    };
    *slot = next;
    (before, mid)
}

pub fn show() {
    let mut x: Option<Option<u32>> = black_box(None);
    let mut y: Option<Option<u32>> = black_box(Some(None));
    let mut z: Option<Option<u32>> = black_box(Some(Some(10)));
    let r1 = step_nested(&mut x, Some(None));
    let r2 = step_nested(&mut y, Some(Some(5)));
    let r3 = step_nested(&mut z, None);
    let r4 = step_nested(&mut x, Some(Some(7)));
    let r5 = step_nested(&mut y, None);
    let r6 = step_nested(&mut z, Some(None));
    println!("{r1:?} {r2:?} {r3:?} {r4:?} {r5:?} {r6:?} {x:?} {y:?} {z:?}");
}
