use std::ptr;
use std::rc::Rc;
use std::sync::Arc;

pub fn show() {
    let a: Arc<[u32; 0]> = Arc::new([]);
    let pa = Arc::as_ptr(&a);
    let sa: Arc<[u32]> = a;
    let arc_empty = ptr::addr_eq(pa, Arc::as_ptr(&sa));

    let rb: Rc<[u8; 0]> = Rc::new([]);
    let prb = Rc::as_ptr(&rb);
    let srb: Rc<[u8]> = rb;
    let rc_byte = ptr::addr_eq(prb, Rc::as_ptr(&srb));

    let re: Rc<[u32; 0]> = Rc::new([]);
    let pre = Rc::as_ptr(&re);
    let sre: Rc<[u32]> = re;
    let rc_empty = ptr::addr_eq(pre, Rc::as_ptr(&sre));

    let cyc: Rc<[u32; 0]> = Rc::new_cyclic(|_| []);
    let pc = Rc::as_ptr(&cyc);
    let sc: Rc<[u32]> = cyc;
    let cyclic = ptr::addr_eq(pc, Rc::as_ptr(&sc));

    println!("{arc_empty} {rc_byte} {rc_empty} {cyclic}");
}
