use std::rc::Rc;
fn initials(names: &str) -> String {
    let parts: Vec<Rc<str>> = names.split(' ').map(Rc::from).collect();
    let mut out = String::new();
    for p in &parts {
        out.push_str(&p[..1]);
    }
    out
}
pub fn show() {
    for s in ["ann bob", "cy"] {
        println!("{}", initials(s));
    }
}
