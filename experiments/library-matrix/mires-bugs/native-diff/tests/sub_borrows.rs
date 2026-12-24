// Flattened sub-struct borrows that escape while also being read locally.
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, HashMap},
    hint::black_box as bb,
    rc::Rc,
};
#[derive(Debug, Default)]
struct Sub {
    a: Cell<f64>,
    b: Cell<f64>,
}
#[derive(Debug, Default)]
struct Outer {
    sub: Sub,
    id: u32,
}
#[inline(never)]
fn mutate(s: &Sub, k: f64) -> f64 {
    s.a.set(s.a.get() + k);
    s.b.replace(k);
    s.a.get() * 2.0
}
#[inline(never)]
fn read(s: &Sub) -> f64 {
    s.a.get() - s.b.get()
}
#[test]
fn cell_in_sub() {
    let v: Vec<Outer> = (0..8)
        .map(|i| Outer {
            id: i,
            ..Default::default()
        })
        .collect();
    let mut acc = 0.0;
    for i in 0..bb(40usize) {
        let o = &v[i % 8];
        let s = &o.sub;
        let before = s.a.get();
        let m = mutate(s, i as f64);
        let after = s.a.get();
        acc += m - before + after + read(s) + read(&v[(i + 1) % 8].sub) + o.id as f64;
    }
    println!("{acc} {v:?}");
}
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default)]
struct In {
    x: f64,
    y: f64,
}
#[derive(Clone, Debug, Default)]
struct Item {
    bb: In,
    hi: In,
    name: String,
    k: u32,
}
#[inline(never)]
fn same(a: &In, b: &In) -> bool {
    std::ptr::eq(a, b)
}
#[inline(never)]
fn addr(a: &In) -> usize {
    a as *const In as usize
}
#[inline(never)]
fn hit(a: &In, b: &In) -> bool {
    a.x <= b.y && b.x <= a.y
}
#[inline(never)]
fn pick<'a>(a: &'a In, b: &'a In) -> &'a In {
    if a.x < b.x {
        a
    } else {
        b
    }
}
#[test]
fn identity() {
    let v: Vec<Item> = (0..6)
        .map(|i| Item {
            bb: In {
                x: i as f64,
                y: 2.0,
            },
            k: i,
            ..Default::default()
        })
        .collect();
    for i in 0..bb(6usize) {
        let o = &v[i];
        let s = &o.bb;
        let l = s.x;
        println!(
            "{} {} {} {}",
            same(s, &o.bb),
            same(s, &v[(i + 1) % 6].bb),
            addr(s) == addr(&o.bb),
            l + s.y
        );
        let p = pick(s, &v[0].bb);
        println!("{} {}", std::ptr::eq(p, s), std::ptr::eq(p, &v[0].bb));
    }
    let refs: Vec<&In> = v.iter().map(|o| &o.bb).collect();
    println!(
        "{:?}",
        refs.iter()
            .map(|r| refs.iter().filter(|q| std::ptr::eq(**q, *r)).count())
            .collect::<Vec<_>>()
    );
}
#[test]
fn mixed_mut() {
    let mut v: Vec<Item> = (0..32)
        .map(|i| Item {
            bb: In {
                x: (i * 7 % 13) as f64,
                y: i as f64,
            },
            hi: In { x: 1.0, y: 9.0 },
            name: format!("n{i}"),
            k: i,
        })
        .collect();
    let mut n = 0.0;
    for i in 0..bb(500usize) {
        let j = (i * 5 + 1) % 32;
        let s = &v[i % 32].bb;
        let lx = s.x;
        let h = hit(s, &v[j].hi);
        let q = *pick(s, &v[j].bb);
        let ly = s.y;
        if h {
            v[j].bb.x += lx * 0.5 - ly;
            v[j].hi = q;
        } else {
            let t = &mut v[i % 32].bb;
            t.y = q.x + 1.0;
            bump(t);
            n += t.y;
        }
        n += q.x;
    }
    v.sort_by(|a, b| a.bb.partial_cmp(&b.bb).unwrap().then(a.k.cmp(&b.k)));
    println!(
        "{n} {:?}",
        v.iter().map(|o| (o.k, o.bb, &o.name)).collect::<Vec<_>>()
    );
}
#[inline(never)]
fn bump(t: &mut In) {
    std::mem::swap(&mut t.x, &mut t.y);
    t.x += 0.25;
}
struct Holder<'a> {
    r: &'a In,
    all: Vec<&'a In>,
}
#[test]
fn stored() {
    let v: Vec<Item> = (0..9)
        .map(|i| Item {
            bb: In {
                x: (i * 4 % 9) as f64,
                y: 1.0,
            },
            ..Default::default()
        })
        .collect();
    let mut h = Holder {
        r: &v[0].bb,
        all: vec![],
    };
    for o in &v {
        let s = &o.bb;
        if s.x > h.r.x {
            h.r = s;
        }
        h.all.push(s);
        if let Some(l) = h.all.last() {
            assert_eq!(l.x, s.x);
        }
    }
    h.all.sort_by(|a, b| b.x.total_cmp(&a.x));
    println!("{:?} {:?} {}", h.r, h.all, std::ptr::eq(h.r, h.all[0]));
}
#[derive(Debug)]
struct Pos {
    rec: u64,
    line: u64,
}
#[derive(Debug)]
struct Rd {
    pos: Pos,
    st: RefCell<Vec<u8>>,
    inner: (u32, Rc<Cell<u32>>),
}
#[inline(never)]
fn show(p: &Pos) -> String {
    format!("{}:{}", p.rec, p.line)
}
#[inline(never)]
fn tick(t: &(u32, Rc<Cell<u32>>)) -> u32 {
    t.1.set(t.1.get() + t.0);
    t.1.get()
}
#[test]
fn reader_like() {
    let mut r = Rd {
        pos: Pos {
            rec: 1 << 40,
            line: 0,
        },
        st: RefCell::new(vec![]),
        inner: (3, Rc::new(Cell::new(0))),
    };
    let mut out = vec![];
    for i in 0..bb(20u64) {
        let p = &r.pos;
        let l = p.line;
        out.push(show(p));
        r.st.borrow_mut().push(l as u8);
        let t = &r.inner;
        let a = t.1.get();
        out.push(format!("{a}/{}/{}", tick(t), t.1.get()));
        r.pos.line += i;
        r.pos.rec ^= i << 33;
        if i % 6 == 0 {
            r.pos = Pos {
                rec: i,
                line: l + 1,
            };
        }
    }
    println!("{out:?} {r:?}");
}
#[test]
fn iters_and_maps() {
    let a: Vec<Item> = (0..40)
        .map(|i| Item {
            bb: In {
                x: i as f64,
                y: -(i as f64),
            },
            k: i,
            ..Default::default()
        })
        .collect();
    let z: f64 = a
        .iter()
        .step_by(3)
        .zip(a.iter().rev().step_by(2))
        .map(|(p, q)| p.bb.x * q.bb.y + p.k as f64)
        .sum();
    let mut m: HashMap<u32, Item> = HashMap::new();
    m.extend(a.iter().map(|o| (o.k % 17, o.clone())));
    m.retain(|k, _| k % 2 == 0);
    let c = m.clone();
    m.extend(c.into_iter().map(|(k, v)| (k + 100, v)));
    let b: BTreeMap<_, _> = m.iter().map(|(k, v)| (*k, (v.bb, v.k))).collect();
    println!("{z} {b:?}");
}
struct Key {
    a: u32,
    b: u32,
}
#[test]
fn ret_sub_ref() {
    struct T {
        k: Key,
        v: [u32; 3],
    }
    impl T {
        #[inline(never)]
        fn k(&self) -> &Key {
            &self.k
        }
        #[inline(never)]
        fn v(&self) -> &[u32; 3] {
            &self.v
        }
    }
    let t = bb(T {
        k: Key { a: 5, b: 6 },
        v: [1, 2, 3],
    });
    println!(
        "{} {} {}",
        std::ptr::eq(t.k(), t.k()),
        std::ptr::eq(t.k(), &t.k),
        std::ptr::eq(t.v(), &t.v)
    );
    println!("{} {} {:?}", t.k().a, t.k().b, t.v());
}
