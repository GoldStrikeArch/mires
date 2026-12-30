fn is_upper(u: &u16) -> bool {
    (65..=90).contains(u)
}
pub fn show() {
    let u: Vec<u16> = "Hello World".encode_utf16().collect();
    let mut n = 0;
    for i in 0..u.len() {
        let c = &u[i];
        if is_upper(c) {
            n += *c as u32;
        }
    }
    println!("{n}");
}
