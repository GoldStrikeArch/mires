use std::{fmt::Debug, rc::Rc};
pub fn show() {
    let arr = [1, 2, 3];
    let r: Rc<dyn Debug + '_> = Rc::new(&arr);
    let w = Rc::downgrade(&r);
    drop(r);
    println!("{:?} {}", arr, w.upgrade().is_none());
}
