use std::hint::black_box;
use std::mem::transmute;

struct Store<T> {
    id: u32,
    hook: Option<Box<dyn FnMut(&mut T) -> u32>>,
    data: Box<T>,
}

struct Erased;

#[repr(transparent)]
struct Pruned(Store<Erased>);

#[inline(never)]
fn prune<T>(s: &mut Store<T>) -> &mut Pruned {
    unsafe { transmute::<&mut Store<T>, &mut Pruned>(s) }
}

#[inline(never)]
fn restore<T>(p: &mut Pruned) -> &mut Store<T> {
    unsafe { transmute::<&mut Pruned, &mut Store<T>>(p) }
}

pub fn show() {
    let hook = |v: &mut Vec<u32>| {
        v.push(4);
        v.len() as u32
    };
    let mut s = black_box(Store {
        id: 7,
        hook: Some(Box::new(hook)),
        data: Box::new(vec![1u32, 2]),
    });
    let p = prune(&mut s);
    let id = p.0.id;
    let s = restore::<Vec<u32>>(p);
    let n = s.hook.as_mut().map(|h| h(&mut s.data));
    println!("{id} {n:?} {:?}", s.data);
}
