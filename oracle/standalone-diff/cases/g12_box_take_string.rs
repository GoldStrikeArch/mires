#[inline(never)]
pub fn take_text(mut b: Box<String>) -> (String, Box<String>) {
    let old = *b;
    *b = String::new();
    (old, b)
}

pub fn show() {
    let (a, b) = take_text(Box::new("hello".to_string()));
    println!("{a:?} {b:?}");
}
