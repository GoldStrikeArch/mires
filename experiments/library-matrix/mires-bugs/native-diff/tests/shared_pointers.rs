use mires_native_diff::*;
use std::cell::*;
use std::rc::*;
use std::sync::Arc;
#[derive(Clone, Debug, PartialEq)]
struct S {
    a: u32,
    v: Vec<u32>,
    n: Option<Rc<S>>,
}
#[test]
fn make_mut_cow() {
    let mut r = Rng(5);
    let mut vs: Vec<Rc<S>> = (0..10)
        .map(|i| {
            Rc::new(S {
                a: i,
                v: vec![i],
                n: None,
            })
        })
        .collect();
    let mut h = 0u64;
    for i in 0..4000u32 {
        let k = r.below(10) as usize;
        let j = r.below(10) as usize;
        match r.below(7) {
            0 => vs[k] = vs[j].clone(),
            1 => {
                let m = Rc::make_mut(&mut vs[k]);
                m.a += i;
                m.v.push(i);
                if m.v.len() > 9 {
                    m.v.drain(..5);
                }
            }
            2 => {
                let c = vs[j].clone();
                let m = Rc::make_mut(&mut vs[k]);
                m.n = Some(Rc::new(S {
                    a: c.a,
                    v: vec![],
                    n: None,
                }));
            }
            3 => {
                if let Some(m) = Rc::get_mut(&mut vs[k]) {
                    m.a ^= 1;
                    h = mix(h, 1)
                } else {
                    h = mix(h, 2)
                }
            }
            4 => {
                h = mix(h, Rc::ptr_eq(&vs[k], &vs[j]) as u64);
                h = mix(h, Rc::strong_count(&vs[k]) as u64)
            }
            5 => {
                let o = std::mem::replace(
                    &mut vs[k],
                    Rc::new(S {
                        a: 0,
                        v: vec![1],
                        n: None,
                    }),
                );
                match Rc::try_unwrap(o) {
                    Ok(s) => h = mix(h, s.a as u64),
                    Err(e) => h = mix(h, Rc::strong_count(&e) as u64 + 100),
                }
            }
            _ => {
                let w = Rc::downgrade(&vs[k]);
                h = mix(h, Rc::weak_count(&vs[k]) as u64);
                let m = Rc::make_mut(&mut vs[k]);
                m.a += 2;
                h = mix(h, w.upgrade().map_or(9, |x| x.a as u64))
            }
        }
    }
    println!("{h} {:?}", vs);
}
struct T {
    id: u32,
    kids: RefCell<Vec<Rc<T>>>,
    up: RefCell<Weak<T>>,
    log: Rc<RefCell<Vec<u32>>>,
    c: Cell<i32>,
}
impl Drop for T {
    fn drop(&mut self) {
        self.log.borrow_mut().push(self.id)
    }
}
#[test]
fn tree_weak() {
    let log = Rc::new(RefCell::new(vec![]));
    let mk = |i| {
        Rc::new(T {
            id: i,
            kids: Default::default(),
            up: Default::default(),
            log: log.clone(),
            c: Cell::new(i as i32),
        })
    };
    let all: Vec<_> = (0..30).map(mk).collect();
    for i in 1..30usize {
        let p = &all[(i - 1) / 2];
        *all[i].up.borrow_mut() = Rc::downgrade(p);
        p.kids.borrow_mut().push(all[i].clone());
    }
    let mut x = Some(all[29].clone());
    let mut path = vec![];
    while let Some(n) = x {
        path.push(n.id);
        n.c.set(n.c.get() * 2);
        x = n.up.borrow().upgrade();
    }
    println!("{:?} {}", path, all.iter().map(|n| n.c.get()).sum::<i32>());
    Cell::swap(&all[1].c, &all[2].c);
    println!(
        "{} {} {} {}",
        all[1].c.get(),
        all[2].c.get(),
        Rc::strong_count(&all[5]),
        Rc::weak_count(&all[1])
    );
    let root = all[0].clone();
    let w9 = Rc::downgrade(&all[9]);
    drop(all);
    println!("{:?}", log.borrow());
    root.kids.borrow_mut().remove(0);
    println!("{:?} {}", log.borrow(), w9.upgrade().is_none());
    drop(root);
    println!("{:?}", log.borrow());
}
#[test]
fn unsized_and_raw() {
    let s: Rc<str> = "héllo".into();
    let t = s.clone();
    println!(
        "{} {} {}",
        &t[1..3],
        Rc::strong_count(&s),
        Rc::ptr_eq(&s, &t)
    );
    let mut a: Rc<[u32]> = vec![1, 2, 3].into();
    let b = a.clone();
    Rc::make_mut(&mut a)[1] = 9;
    println!("{:?} {:?}", a, b);
    let d: Rc<dyn Fn(u32) -> u32> = {
        let k = Rc::new(Cell::new(1));
        Rc::new(move |x| {
            k.set(k.get() + 1);
            x * k.get()
        })
    };
    let e = d.clone();
    println!("{} {} {}", d(2), e(2), d(2));
    let r = Rc::new(55u64 << 33);
    let p = Rc::into_raw(r.clone());
    #[expect(unsafe_code, reason = "test the Rc raw pointer round trip")]
    // SAFETY: p comes from Rc::into_raw above and is reclaimed exactly once.
    let q = unsafe { Rc::from_raw(p) };
    println!("{} {}", q, Rc::strong_count(&r));
    let ar = Arc::new(std::sync::Mutex::new(vec![1]));
    let a2 = ar.clone();
    a2.lock().unwrap().push(2);
    println!("{:?} {}", ar.lock().unwrap(), Arc::strong_count(&ar));
    let c = Rc::new_cyclic(|w: &Weak<(u32, Weak<()>)>| {
        println!("{}", w.upgrade().is_none());
        (4, Weak::new())
    });
    println!("{}", c.0);
    let any: Rc<dyn std::any::Any> = Rc::new(5i32);
    println!(
        "{:?} {}",
        any.clone().downcast::<i32>(),
        any.downcast::<u32>().is_err()
    );
}
#[cfg(not(debug_assertions))] // Overflows on purpose.
#[test]
fn rc_scalars() {
    let a = Rc::new(1u32);
    let b = Rc::new(1u32);
    println!(
        "{} {} {}",
        a == b,
        Rc::ptr_eq(&a, &b),
        Rc::ptr_eq(&a, &a.clone())
    );
    let c = Rc::new(Cell::new(0i64));
    let cs: Vec<_> = (0..5).map(|_| c.clone()).collect();
    for (i, x) in cs.iter().enumerate() {
        x.set(x.get() * 1_000_003 + i as i64 + (1 << 40));
    }
    println!("{} {}", c.get(), Rc::strong_count(&c));
    let mut o = Some(Rc::new(3));
    let t = o.take();
    println!("{:?} {:?}", o, t.as_deref());
    let n: Rc<Option<Rc<u32>>> = Rc::new(Some(Rc::new(1)));
    println!("{:?}", (*n).clone().map(|x| Rc::strong_count(&x)));
}
#[test]
fn boxes() {
    let mut b = Box::new(Cell::new(1.5f64));
    let c = Box::new(Cell::new(2.5));
    b.swap(&c);
    *b = Cell::new(b.get() + 1.0);
    println!("{} {}", b.get(), c.get());
    let mut x = Box::new([1u32, 2, 3]);
    let y = x.clone();
    x[1] = 7;
    println!("{:?} {:?}", x, y);
    let mut p = Box::new(5i32);
    let q = std::mem::replace(&mut *p, 6);
    let r: &mut i32 = &mut p;
    *r += q;
    println!("{}", p);
    let (mut m, mut n) = (
        Box::new((1, "a".to_string())),
        Box::new((2, "b".to_string())),
    );
    std::mem::swap(&mut m, &mut n);
    std::mem::swap(&mut *m, &mut *n);
    std::mem::swap(&mut m.1, &mut n.1);
    println!("{:?} {:?}", m, n);
    let l: &'static mut u32 = Box::leak(Box::new(4));
    *l += 1;
    println!("{l}");
    let mut list: Option<Box<L>> = None;
    for i in 0..50 {
        list = Some(Box::new(L { v: i, n: list }));
    }
    let mut rev = None;
    while let Some(mut b) = list {
        list = b.n.take();
        b.n = rev;
        rev = Some(b);
    }
    let mut cur = &mut rev;
    while let Some(b) = cur {
        if b.v % 7 == 3 {
            *cur = b.n.take();
        } else {
            cur = &mut cur.as_mut().unwrap().n;
        }
    }
    let mut s = vec![];
    let mut c = &rev;
    while let Some(b) = c {
        s.push(b.v);
        c = &b.n;
    }
    println!("{:?}", s);
}
struct L {
    v: i32,
    n: Option<Box<L>>,
}
trait A {
    fn f(&self) -> u32;
    fn g(&mut self) {}
}
struct X(u32);
struct Y(Rc<Cell<u32>>, u32);
impl A for X {
    fn f(&self) -> u32 {
        self.0
    }
    fn g(&mut self) {
        self.0 *= 2
    }
}
impl A for Y {
    fn f(&self) -> u32 {
        self.1 + self.0.get()
    }
}
impl Drop for Y {
    fn drop(&mut self) {
        self.0.set(self.0.get() * 3 + self.1)
    }
}
#[test]
fn dyn_drop() {
    let k = Rc::new(Cell::new(1));
    {
        let mut v: Vec<Box<dyn A>> = vec![];
        for i in 0..9 {
            if i % 2 == 0 {
                v.push(Box::new(X(i)))
            } else {
                v.push(Box::new(Y(k.clone(), i)))
            }
        }
        for x in &mut v {
            x.g()
        }
        println!("{:?}", v.iter().map(|x| x.f()).collect::<Vec<_>>());
        v.swap(1, 2);
        v.truncate(6);
        println!("{}", k.get());
        let b = v.remove(2);
        println!("{} {}", b.f(), k.get());
    }
    println!("{} {}", k.get(), Rc::strong_count(&k));
}
#[test]
fn refcell_guards() {
    std::panic::set_hook(Box::new(|_| {}));
    let c = RefCell::new(vec![1, 2, 3]);
    {
        let a = c.borrow();
        println!("{} {}", c.try_borrow_mut().is_err(), a.len());
    }
    {
        let mut m = RefMut::map(c.borrow_mut(), |v| &mut v[1]);
        *m = 20;
        println!("{}", c.try_borrow().is_err());
    }
    println!("{:?} {:?}", c.replace(vec![9]), c.take());
    let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _g = c.borrow_mut();
        c.borrow().len()
    }));
    println!("{} {}", e.is_err(), c.try_borrow_mut().is_ok());
}
