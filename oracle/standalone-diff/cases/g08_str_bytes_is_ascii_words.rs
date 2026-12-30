#[inline(never)]
pub fn words(s: &str) -> Vec<&str> {
    s.split(' ').filter(|w| w.as_bytes().is_ascii()).collect()
}

pub fn show() {
    println!("{:?}", words("one caf\u{e9} two na\u{ef}ve three"));
}
