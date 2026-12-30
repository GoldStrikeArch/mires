use std::{cell::Cell, rc::Rc};
struct Button {
    on_click: Box<dyn Fn()>,
}
pub fn show() {
    let clicks = Rc::new(Cell::new(0u32));
    let c = clicks.clone();
    let b = Button {
        on_click: Box::new(move || c.set(c.get() + 1)),
    };
    for _ in 0..3 {
        (b.on_click)();
    }
    println!("clicks {}", clicks.get());
}
