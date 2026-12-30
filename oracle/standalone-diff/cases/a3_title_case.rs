fn title(s: &str) -> String {
    let mut out = String::new();
    let mut prev: Option<char> = None;
    for c in s.chars() {
        match prev {
            None | Some(' ') => out.extend(c.to_uppercase()),
            Some(_) => out.push(c),
        }
        prev = Some(c);
    }
    out
}
pub fn show() {
    println!("{:?} {:?}", title("hello big world"), title("a"));
}
