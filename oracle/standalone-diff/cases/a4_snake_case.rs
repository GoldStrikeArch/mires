fn snake(s: &str) -> String {
    let mut out = String::new();
    let mut prev = None;
    for c in s.chars() {
        if c.is_uppercase() && prev.is_some() {
            out.push('_');
        }
        out.extend(c.to_lowercase());
        prev = Some(c);
    }
    out
}
pub fn show() {
    println!("{:?} {:?}", snake("HttpServerName"), snake("Id"));
}
