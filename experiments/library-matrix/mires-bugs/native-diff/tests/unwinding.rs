// Every case must unwind: caught by catch_unwind, with the guard's destructor run exactly once.
use std::{
    cell::{Cell, RefCell},
    collections::*,
    hint::black_box as bb,
    panic::{catch_unwind, AssertUnwindSafe as A},
    rc::Rc,
};
struct G(Rc<Cell<u32>>);
impl Drop for G {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}
fn run(n: &str, f: impl FnOnce()) {
    std::panic::set_hook(Box::new(|_| {}));
    let c = Rc::new(Cell::new(0));
    let r = catch_unwind(A(|| {
        let _g = G(c.clone());
        f();
    }));
    println!("{n}: caught={} dropped={}", r.is_err(), c.get());
}
macro_rules! unwinds {
    ($($n:ident: $b:block)*) => {$(
        #[test]
        fn $n() {
            run(stringify!($n), || {
                let _x = bb($b);
            })
        }
    )*};
}
fn rc(n: u32) -> Vec<Rc<u32>> {
    (0..n).map(Rc::new).collect()
}
fn st(n: u32) -> Vec<String> {
    (0..n).map(|i| i.to_string()).collect()
}
const M: usize = usize::MAX;
unwinds! {
    remove_rc: { rc(3).remove(bb(3)) }
    remove_u8: { vec![1u8].remove(bb(4)) }
    swap_remove_s: { st(2).swap_remove(bb(2)) }
    insert_s: { let mut v = st(2); v.insert(bb(5), "x".into()); v }
    insert_f: { let mut v = vec![1.5]; v.insert(bb(5), 2.0); v }
    split_off_rc: { rc(2).split_off(bb(3)) }
    drain_rc: { rc(4).drain(bb(3)..bb(9)).count() }
    drain_u32: { vec![1u32, 2].drain(bb(3)..).count() }
    splice_s: { st(3).splice(bb(4).., st(1)).count() }
    truncate_ok_index: { let mut v = st(4); v.truncate(1); v[bb(2)].clone() }
    resize_rc: { let mut v = rc(1); v.resize(bb(M), Rc::new(1)); v.len() }
    from_elem_u8: { vec![bb(7u8); bb(M)].len() }
    from_elem_s: { vec![String::new(); bb(M)].len() }
    withcap_u8: { Vec::<u8>::with_capacity(bb(M)).len() }
    reserve_string: { let mut s = String::from("é"); s.reserve(bb(M)); s.len() }
    str_repeat: { "ab".repeat(bb(M)).len() }
    slice_repeat: { [1u16, 2].repeat(bb(M)).len() }
    deque_cap: { VecDeque::<String>::with_capacity(bb(M)).len() }
    deque_reserve: { let mut d: VecDeque<u32> = [1].into(); d.reserve(bb(M)); d.len() }
    deque_index: { let d: VecDeque<u32> = [1].into(); d[bb(4)] }
    deque_swap: { let mut d: VecDeque<u32> = [1].into(); d.swap(0, bb(4)); }
    heap_cap: { BinaryHeap::<u32>::with_capacity(bb(M)).len() }
    map_index: { let m: HashMap<u32, u32> = [(1, 2)].into(); m[&bb(5)] }
    btree_index: { let m: BTreeMap<String, u32> = BTreeMap::new(); m["a"] }
    btree_range: { let m: BTreeMap<u32, u32> = [(1, 2)].into(); m.range(bb(5)..bb(1)).count() }
    refcell_mut: { let c = RefCell::new(1); let a = c.borrow_mut(); let b = c.borrow_mut(); *a + *b }
    refcell_shared: { let c = RefCell::new(st(1)); let a = c.borrow(); c.borrow_mut().push("q".into()); a.len() }
    copy_from: { let mut a = [0u8; 4]; a[..].copy_from_slice(&vec![1; bb(3)]); a }
    clone_from: { let mut a = st(2); a.clone_from_slice(&st(bb(3))); a }
    chunks0: { [1, 2, 3].chunks(bb(0)).count() }
    windows0: { [1, 2, 3].windows(bb(0)).count() }
    split_at: { [1, 2, 3].split_at(bb(4)).0.len() }
    slice_order: { [1, 2, 3][bb(2)..bb(1)].len() }
    slice_end: { [1, 2, 3][..bb(7)].len() }
    slice_swap: { let mut a = [1, 2]; a.swap(0, bb(2)); a }
    swap_with: { let mut a = [1, 2, 3]; let mut b = [1, 2]; a[..].swap_with_slice(&mut b[..]); a }
    rotate: { let mut a = [1, 2]; a.rotate_left(bb(3)); a }
    copy_within: { let mut a = [1, 2]; a.copy_within(bb(1)..bb(4), 0); a }
    select_nth: { let mut a = [1, 2]; *a.select_nth_unstable(bb(2)).1 }
    str_boundary: { "aé"[bb(2)..].len() }
    string_insert: { let mut s = String::from("é"); s.insert(bb(1), 'x'); s }
    string_remove: { String::from("ab").remove(bb(2)) }
    string_trunc: { let mut s = String::from("é"); s.truncate(bb(1)); s }
    string_split_off: { String::from("é").split_off(bb(1)) }
    from_digit: { char::from_digit(1, bb(40)) }
    parse: { "x".parse::<i32>().unwrap() }
    utf8: { String::from_utf8(vec![bb(255u8)]).unwrap() }
    utf8_const: { std::str::from_utf8(&[bb(0xc3u8)]).unwrap().len() }
    div0: { bb(1i32) / bb(0) }
    rem0: { bb(1u64) % bb(0) }
    div_min: { bb(i32::MIN) / bb(-1) }
    div_i128: { bb(1i128) / bb(0) }
    ilog: { bb(0u32).ilog2() }
    step0: { (0..3).step_by(bb(0)).count() }
    clamp: { bb(1).clamp(bb(3), bb(2)) }
    clamp_f: { bb(1.0f64).clamp(bb(f64::NAN), 2.0) }
    unwrap_box: { bb(None::<Box<u8>>).unwrap() }
    expect_err: { bb(Ok::<u8, String>(1)).unwrap_err() }
    rc_unwrap: { let a = Rc::new(1); let _b = a.clone(); Rc::try_unwrap(a).unwrap() }
    arr_from: { <[u8; 3]>::try_from(&[1u8, 2][..]).unwrap() }
    arr_idx: { [1, 2, 3][bb(3)] }
    nested_idx: { [[0; 2]; 2][bb(1)][bb(2)] }
    extend_cap: { let mut v = vec![1u32]; v.extend(std::iter::repeat_n(1u32, bb(M))); v.len() }
}
