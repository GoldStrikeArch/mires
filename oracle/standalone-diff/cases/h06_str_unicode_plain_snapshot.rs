// repr(release-speed): nstr=true

use std::hint::black_box;

#[inline(never)]
fn inspect(s: &str) -> (usize, usize, bool) {
    (s.len(), s.chars().count(), s.contains("ö"))
}

pub fn show() {
    let base = black_box(String::from("🪐ö"));
    let snap = base.clone();
    let mut next = base;
    next.push_str(":п");
    let (l1, c1, h1) = inspect(&snap);
    let (l2, c2, h2) = inspect(&next);
    let parts: Vec<&str> = next.split(':').collect();
    println!(
        "{snap} {l1} {c1} {h1} {next} {l2} {c2} {h2} {} {}",
        parts.len(),
        parts[1]
    );
}
