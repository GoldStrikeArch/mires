use slab::Slab;
#[test]
fn rev() {
    let mut s = Slab::new();
    for i in 0..4 {
        s.insert(i);
    }
    let mut it = s.into_iter();
    println!(
        "{:?} {:?} {:?} {:?} {:?} {:?}",
        it.next_back(),
        it.next_back(),
        it.next(),
        it.next_back(),
        it.next_back(),
        it.next()
    );
}
#[test]
fn rev_eq() {
    let mut s = Slab::new();
    for i in 0..4 {
        s.insert(i);
    }
    let mut it = s.into_iter();
    println!("{}", it.next_back() == Some((3, 3)));
    println!("{}", it.next_back() == Some((2, 2)));
    println!("{}", it.next() == Some((0, 0)));
}
