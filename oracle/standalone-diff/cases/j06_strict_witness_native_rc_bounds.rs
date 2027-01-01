// Regression N06: `opt::witness::anchored` and `bounds_eval` must verify BCE `BoundsRemoved`
// across `OpKind::NativeRc(Clone)` and element writes under strict witness checking.
// env: MIRES_WITNESS_CHECK=1 MIRES_WITNESS_STRICT=1

use std::hint::black_box;
use std::rc::Rc;

struct Payload {
    a: u32,
}

struct Row {
    id: u32,
    payload: Rc<Payload>,
}

pub fn show() {
    let mut rows: Vec<Row> = Vec::new();
    for i in 0..black_box(5u32) {
        rows.push(Row {
            id: i,
            payload: Rc::new(Payload { a: i }),
        });
    }
    let _c2 = Rc::clone(&rows[2].payload);
    let _c1 = Rc::clone(&rows[1].payload);
    rows[1].payload = Rc::new(Payload { a: 99 });
    println!("{} {}", rows[1].id, rows[1].payload.a);
}
