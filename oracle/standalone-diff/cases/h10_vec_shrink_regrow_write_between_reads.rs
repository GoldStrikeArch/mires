use std::cell::{Cell, RefCell};
use std::hint::black_box;
use std::mem;

thread_local! {
    static DROPS: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

struct Item(u32);

impl Drop for Item {
    fn drop(&mut self) {
        DROPS.with(|d| d.borrow_mut().push(self.0));
    }
}

#[inline(never)]
fn overwrite_via_callee(v: &mut Vec<Item>, idx: usize, val: u32) {
    v[idx] = Item(val);
}

#[inline(never)]
fn write_cell_alias(a: &Cell<u32>, b: &Cell<u32>, x: u32) -> (u32, u32) {
    let first = a.get();
    b.set(x);
    let second = a.get();
    (first, second)
}

pub fn show() {
    DROPS.with(|d| d.borrow_mut().clear());

    let mut v: Vec<Item> = (1u32..=6).map(|i| Item(black_box(i))).collect();
    // Retain evens: drops 1, 3, 5.
    v.retain(|it| it.0 % 2 == 0);
    let after_retain: Vec<u32> = v.iter().map(|it| it.0).collect();

    // Truncate to 1 (drops 4, 6), then regrow at the exact same indices.
    v.truncate(1);
    let len_mid = v.len();
    let none_at_1 = v.get(1).map(|it| it.0);
    v.push(Item(40));
    v.push(Item(80));

    // Write between two reads via callee and mem::replace.
    let before_callee = v[1].0;
    overwrite_via_callee(&mut v, 1, 99);
    let after_callee = v[1].0;

    let replaced = mem::replace(&mut v[2], Item(123));
    let replaced_val = replaced.0;
    drop(replaced);
    let after_replace = v[2].0;

    // Drain prefix [0..1] and observe remaining elements.
    let drained: Vec<u32> = v.drain(0..1).map(|it| it.0).collect();
    let remaining: Vec<u32> = v.iter().map(|it| it.0).collect();
    drop(v);

    // Aliased Cell write-between-two-reads.
    let c = Cell::new(black_box(11));
    let (c1, c2) = write_cell_alias(&c, &c, 77);

    let drops = DROPS.with(|d| d.borrow().clone());
    println!(
        "{after_retain:?} {len_mid} {none_at_1:?} {before_callee} {after_callee} {replaced_val} {after_replace} {drained:?} {remaining:?} {c1} {c2} {drops:?}"
    );
}
