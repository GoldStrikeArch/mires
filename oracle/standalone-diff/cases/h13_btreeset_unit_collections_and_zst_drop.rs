use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, LinkedList};
use std::hint::black_box;

thread_local! {
    static GUARD_DROPS: Cell<u32> = const { Cell::new(0) };
}

struct Guard;
impl Drop for Guard {
    fn drop(&mut self) {
        GUARD_DROPS.with(|c| c.set(c.get() + 1));
    }
}

#[derive(Clone, Copy)]
struct Token;

struct Holder {
    tag: u32,
    tokens: [Token; 3],
}

pub fn show() {
    GUARD_DROPS.with(|c| c.set(0));

    let mut set = BTreeSet::new();
    let ins1 = set.insert(black_box(5));
    let ins2 = set.insert(black_box(5));
    for i in 0..25 {
        set.insert(black_box(i * 2));
    }
    let set_len = set.len();
    let has5 = set.contains(&5);

    let mut unit_map: BTreeMap<i32, ()> = BTreeMap::new();
    for k in 0..20 {
        unit_map.insert(black_box(k), ());
    }
    let map_len = unit_map.len();
    let map_hit = unit_map.get(&13).is_some();

    let ll: LinkedList<()> = black_box([(), (), ()]).into_iter().collect();
    let ll_len = ll.len();

    let h = black_box(Holder {
        tag: 1,
        tokens: [Token; 3],
    });
    let tok_len = (&h.tokens as &[Token]).len();
    let opt_tok = black_box(Some([Token; 3]));
    let opt_len = opt_tok.as_ref().map(|a| a.as_slice().len()).unwrap_or(0);

    let mut seen = 0u32;
    for _g in [Guard, Guard, Guard] {
        seen += 1;
    }
    let drops = GUARD_DROPS.with(Cell::get);

    println!("{ins1} {ins2} {set_len} {has5} {map_len} {map_hit} {ll_len} {} {tok_len} {opt_len} {seen} {drops}", h.tag);
}
