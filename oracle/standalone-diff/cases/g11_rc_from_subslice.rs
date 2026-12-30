use std::rc::Rc;

pub fn show() {
    let v = vec![1u8, 2, 3];
    let tail: Rc<[u8]> = Rc::from(&v[1..]);
    println!("{tail:?}");
}
