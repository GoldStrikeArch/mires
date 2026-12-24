use std::cell::Cell;
use std::rc::Rc;
struct Size {
    w: Cell<f64>,
    h: Cell<f64>,
}
#[test]
fn two_f64() {
    let n = Size {
        w: Cell::new(1.0),
        h: Cell::new(2.0),
    };
    n.w.swap(&n.h);
    println!("{} {}", n.w.get(), n.h.get());
}

struct N {
    i: Cell<u32>,
    j: Cell<u32>,
}
#[test]
fn two_u32() {
    let n = N {
        i: Cell::new(1),
        j: Cell::new(2),
    };
    n.i.swap(&n.j);
    println!("{} {}", n.i.get(), n.j.get());
}

struct Node {
    x: Cell<f64>,
    y: Cell<f64>,
    name: String,
}
#[test]
fn rc_nodes() {
    let v: Vec<Rc<Node>> = (0..3)
        .map(|k| {
            Rc::new(Node {
                x: Cell::new(k as f64),
                y: Cell::new(9.0),
                name: format!("n{k}"),
            })
        })
        .collect();
    for n in &v {
        n.x.swap(&n.y);
    }
    for n in &v {
        println!("{} {} {}", n.name, n.x.get(), n.y.get());
    }
}
