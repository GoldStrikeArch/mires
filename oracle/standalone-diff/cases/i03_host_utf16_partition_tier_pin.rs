// repr(release-speed): nstr=true
// repr(release-speed): /host_str="part\([1-9]\d*\)"/

use std::hint::black_box;

#[inline(never)]
fn transform_host_str(a: &str, b: &str) -> String {
    let mut out = String::from(a);
    out.push_str("::");
    out.push_str(b);
    if out.contains("ö") {
        out.push_str("!");
    }
    out
}

#[inline(never)]
fn count_host_str(s: &str) -> (usize, usize, bool) {
    (s.len(), s.chars().count(), s.starts_with("🪐"))
}

pub fn show() {
    let left = black_box(String::from("🪐ö"));
    let right = black_box(String::from("п"));
    let snap = left.clone();
    let combined = transform_host_str(&left, &right);
    let (l1, c1, sw1) = count_host_str(&snap);
    let (l2, c2, sw2) = count_host_str(&combined);
    let ord = snap.cmp(&combined) as i32;
    println!("{snap} {l1} {c1} {sw1} {combined} {l2} {c2} {sw2} {ord}");
}
