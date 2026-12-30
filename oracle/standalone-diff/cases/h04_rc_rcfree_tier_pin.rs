// repr(release-speed): /rcfree=[1-9]\d*/
// repr(release-speed): rc_declined=0

use std::hint::black_box;
use std::rc::Rc;

struct Node {
    id: u32,
    weight: u32,
}

#[inline(never)]
fn sum_pair(a: Rc<Node>, b: Rc<Node>) -> u32 {
    a.id * 10 + a.weight + b.id * 100 + b.weight
}

pub fn show() {
    let n1 = Rc::new(Node {
        id: black_box(3),
        weight: black_box(7),
    });
    let n2 = Rc::clone(&n1);
    let n3 = Rc::new(Node {
        id: black_box(5),
        weight: black_box(2),
    });
    let total = sum_pair(Rc::clone(&n1), n2) + sum_pair(n1, n3);
    println!("{total}");
}
