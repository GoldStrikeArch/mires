#![cfg_attr(
    debug_assertions,
    allow(
        dead_code,
        reason = "sub_borrows intentionally overflows and only runs in release profiles"
    )
)]
// Small fixed arrays, nested structs, dynamic indexing, swaps, loops that mutate through &mut.
use mires_native_diff::*;
use std::hint::black_box as bb;
#[derive(Clone, Copy, Debug, PartialEq)]
struct Aabb {
    lo: [f64; 2],
    hi: [f64; 2],
}
impl Aabb {
    fn union(&self, o: &Aabb) -> Aabb {
        Aabb {
            lo: [self.lo[0].min(o.lo[0]), self.lo[1].min(o.lo[1])],
            hi: [self.hi[0].max(o.hi[0]), self.hi[1].max(o.hi[1])],
        }
    }
    fn grow(&mut self, k: usize, v: f64) {
        self.lo[k] -= v;
        self.hi[k] += v;
    }
    fn area(&self) -> f64 {
        (0..2).map(|k| self.hi[k] - self.lo[k]).product()
    }
}
#[derive(Clone, Debug)]
struct Node {
    b: Aabb,
    kids: Vec<Node>,
    tag: [u32; 3],
    flag: [bool; 4],
}
#[test]
fn aabb_tree() {
    let mut r = Rng(7);
    let mut roots: Vec<Node> = vec![];
    for i in 0..400u32 {
        let (x, y) = (r.f() * 100.0, r.f() * 100.0);
        let mut n = Node {
            b: Aabb {
                lo: [x, y],
                hi: [x + r.f(), y + r.f()],
            },
            kids: vec![],
            tag: [i, i ^ 5, i * 3],
            flag: [i % 2 == 0, i % 3 == 0, false, true],
        };
        n.b.grow((i % 2) as usize, 0.25);
        let old = n.b;
        n.b.lo[1] -= 1.0;
        assert!(old.lo[1] != n.b.lo[1]);
        if i % 5 == 0 && !roots.is_empty() {
            let j = r.below(roots.len() as u32) as usize;
            let mut p = roots.swap_remove(j);
            let before = p.b;
            p.b = p.b.union(&n.b);
            p.kids.push(n);
            let mut t2 = p.tag[2];
            std::mem::swap(&mut p.tag[0], &mut t2);
            p.tag.swap(0, 1);
            p.flag.reverse();
            println!("{:?} {:?} {:?}", before.area(), p.b.area(), p.tag);
            roots.push(p);
        } else {
            roots.push(n);
        }
    }
    let mut c = roots.clone();
    for n in c.iter_mut() {
        n.b.lo = n.b.hi;
        n.tag = [0; 3];
        for k in n.kids.iter_mut() {
            k.b.hi[0] = 0.0;
        }
    }
    let s = |v: &Vec<Node>| {
        v.iter()
            .map(|n| {
                n.b.area()
                    + n.kids
                        .iter()
                        .map(|k| k.b.area() + k.tag[1] as f64)
                        .sum::<f64>()
                    + n.flag.iter().filter(|f| **f).count() as f64
            })
            .sum::<f64>()
    };
    println!("{:?} {:?}", s(&roots), s(&c));
}
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct P {
    x: i32,
    y: i32,
}
#[derive(Clone, Copy, Debug, Default)]
struct Pair {
    a: P,
    b: P,
    w: [i32; 4],
}
fn poke(p: &mut P, d: i32) -> i32 {
    p.x += d;
    p.y ^= d;
    p.x
}
fn two(a: &mut P, b: &mut P) {
    std::mem::swap(a, b);
    a.x += 1;
    b.y -= 1;
}
#[cfg(not(debug_assertions))] // Overflows on purpose.
#[test]
fn sub_borrows() {
    let mut r = Rng(3);
    let mut v = vec![Pair::default(); 16];
    let mut acc = 0i64;
    for i in 0..3000 {
        let k = r.below(16) as usize;
        let d = r.below(9) as i32 - 4;
        let snap = v[k];
        acc += poke(&mut v[k].a, d) as i64;
        two_fields(&mut v[k]);
        let q = &mut v[k];
        two(&mut q.a, &mut q.b);
        let idx = (i % 4) as usize;
        q.w[idx] = q.w[(idx + 1) & 3].wrapping_mul(3) + q.a.x;
        let Pair {
            a,
            b,
            w: [w0, .., w3],
        } = *q;
        acc = acc.wrapping_mul(31) + (a.x + b.y + w0 - w3) as i64;
        if d == 0 {
            v[k] = snap;
        }
        let taken = std::mem::take(&mut v[(k + 1) % 16].b);
        v[k].a = taken;
        let r1 = &v[k].a;
        let cp = *r1;
        v[k].a.x = 99;
        assert_eq!(cp, taken);
    }
    println!("{acc} {:?}", v);
}
fn two_fields(p: &mut Pair) {
    let Pair { a, b, .. } = p;
    a.x += b.x;
    b.y += a.y;
}
#[test]
fn small_array_indexing() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut a = [1.5f64, -0.0, f64::NAN, 4.0];
    let mut out = vec![];
    for i in 0..bb(12usize) {
        let j = i % 4;
        let t = a[j];
        a[j] = a[(j * 3 + 1) % 4];
        a[(j + 2) % 4] = t + 1.0;
        out.push(a);
    }
    println!("{:?}", out);
    let mut m = [[0i32; 3]; 3];
    for i in 0..bb(50) {
        m[i % 3][(i / 3) % 3] += i as i32;
        let row = m[(i + 1) % 3];
        m[i % 3] = row;
        m[0][0] -= 1;
    }
    println!("{:?} {:?}", m, m.iter().flatten().max());
    let e = std::panic::catch_unwind(|| {
        let a = [1, 2, 3];
        a[bb(3usize)]
    });
    println!("{}", e.is_err());
    let mut o: [Option<Box<u32>>; 4] = [None, Some(Box::new(2)), None, Some(Box::new(4))];
    for i in 0..bb(9usize) {
        let t = o[i % 4].take();
        let u = std::mem::replace(&mut o[(i * 2 + 1) % 4], t);
        if let Some(b) = u {
            o[(i + 3) % 4] = Some(Box::new(*b + 1));
        }
    }
    println!("{:?}", o);
    for w in [1u32, 2, 3, 4].windows(2) {
        print!("{:?}", w);
    }
    println!();
    let (l, rr) = a.split_at_mut(2);
    std::mem::swap(&mut l[0], &mut rr[1]);
    println!("{:?}", a);
}
fn ret_arr(i: u32) -> [u32; 2] {
    if i % 2 == 0 {
        [i, i + 1]
    } else {
        [i * 2, 0]
    }
}
#[derive(Clone, Debug)]
enum Sh {
    C([f64; 2], f64),
    R(Aabb),
    T([f64; 2], [f64; 2], [f64; 2]),
}
#[test]
fn arrays_in_enums() {
    let mut r = Rng(11);
    let mut s: Vec<Sh> = (0..200)
        .map(|i| match i % 3 {
            0 => Sh::C([r.f(), r.f()], r.f()),
            1 => Sh::R(Aabb {
                lo: [0.0, r.f()],
                hi: [1.0, 2.0],
            }),
            _ => Sh::T([r.f(), 0.0], [1.0, r.f()], [r.f(), 1.0]),
        })
        .collect();
    for i in 0..600usize {
        let k = i % 200;
        let c = s[(k * 7) % 200].clone();
        match &mut s[k] {
            Sh::C(c, r) => {
                c[i % 2] += *r;
                *r *= 0.5
            }
            Sh::R(b) => {
                b.grow(i % 2, 0.125);
                std::mem::swap(&mut b.lo, &mut b.hi)
            }
            Sh::T(a, b, c) => {
                std::mem::swap(a, c);
                b[0] = a[1]
            }
        }
        if i % 17 == 0 {
            s[k] = c;
        }
    }
    let h: Vec<String> = s.iter().step_by(13).map(|x| format!("{:?}", x)).collect();
    println!("{}", h.join("\n"));
    println!(
        "{}",
        (0..100)
            .map(ret_arr)
            .fold(0u32, |a, [x, y]| a.wrapping_mul(7) + x + y)
    );
    let it: Vec<_> = (0..20)
        .step_by(bb(3))
        .zip([1, 2, 3, 4, 5, 6, 7].iter().rev())
        .collect();
    println!("{:?}", it);
}
