use std::cell::Cell;
pub fn show() {
    let title = Cell::new(String::from("old"));
    let before = title.replace(String::from("new"));
    println!("{before} {}", title.into_inner());
}
