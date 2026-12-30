use std::rc::Rc;
pub fn show() {
    let a = [(1u32, 2u32), (3, 4)];
    let h: Rc<[(u32, u32)]> = Rc::from(&a[..]);
    println!("{}", h[1].1);
}
