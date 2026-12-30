#[inline(never)]
pub fn prefix_ok(s: &str, n: usize) -> bool {
    s.as_bytes()[..n].is_ascii()
}

pub fn show() {
    println!(
        "{} {}",
        prefix_ok("Content-Type", 7),
        prefix_ok("caf\u{e9}-x", 5)
    );
}
