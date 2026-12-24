// Struct-of-arrays vectors, aliasing in loops, hoisted reads, arenas, drops, sorting.
use mires_native_diff::*;
use std::cell::*;
use std::hint::black_box as bb;
use std::panic::*;
use std::rc::Rc;
#[derive(Clone, Debug, PartialEq, Default)]
struct B {
    x: f64,
    y: f64,
    id: u32,
    on: bool,
    name: String,
    w: i64,
}
fn mk(r: &mut Rng, i: u32) -> B {
    B {
        x: r.f(),
        y: -r.f(),
        id: i,
        on: i % 3 == 0,
        name: format!("n{}", i % 17),
        w: (i as i64) << 35,
    }
}
#[test]
fn soa_ops() {
    let mut r = Rng(1);
    let mut v: Vec<B> = (0..100).map(|i| mk(&mut r, i)).collect();
    let mut h = 0u64;
    for i in 0..5000u32 {
        let n = v.len() as u32;
        let k = r.below(n) as usize;
        let j = r.below(n) as usize;
        match r.below(16) {
            0 => v.swap(k, j),
            1 => {
                let e = v.remove(k);
                h = mix(h, e.id as u64);
                v.push(e)
            }
            2 => v.insert(k, mk(&mut r, i)),
            3 => {
                let e = v.swap_remove(k);
                v.insert(j.min(v.len()), e)
            }
            4 => {
                let (a, b) = v.split_at_mut(n as usize / 2);
                std::mem::swap(&mut a[0], &mut b[0]);
                a[0].x += 1.0;
            }
            5 => v[k] = v[j].clone(),
            6 => {
                let e = std::mem::take(&mut v[k]);
                h = mix(h, e.name.len() as u64)
            }
            7 => {
                let mut o: Vec<B> = v.iter().skip(k).take(3).cloned().collect();
                v.append(&mut o);
                assert!(o.is_empty())
            }
            8 => v.dedup_by(|a, b| a.id == b.id),
            9 => {
                if v.len() > 60 {
                    v.truncate(60)
                }
            }
            10 => {
                for e in v.iter_mut() {
                    e.x = e.x * 0.5 + e.y;
                    e.on = !e.on;
                    e.w ^= 1 << 34
                }
            }
            11 => v[k..].rotate_left(((n as usize) - k) / 2),
            12 => v.sort_by(|a, b| a.name.cmp(&b.name)),
            13 => v.reverse(),
            14 => {
                let e = &mut v[k];
                let nm = &mut e.name;
                nm.push('é');
                if nm.len() > 20 {
                    nm.clear()
                }
                e.id += 1
            }
            _ => {
                v.retain(|e| e.id % 11 != 5);
                let d: Vec<B> = v.drain(..v.len().min(2)).collect();
                v.extend(d)
            }
        }
        if v.len() < 30 {
            for q in 0..30 {
                v.push(mk(&mut r, q))
            }
        }
        h = v.iter().fold(h, |h, e| {
            mix(h, e.x.to_bits() ^ e.w as u64 ^ e.id as u64 ^ e.on as u64)
        });
    }
    println!("{h} {} {:?}", v.len(), &v[..5]);
}
#[test]
fn hoist_alias() {
    let mut g = vec![vec![1u32, 2, 3], vec![4, 5], vec![]];
    let mut t = 0;
    let mut i = 0;
    while i < g[0].len() {
        t += g[0][i];
        if i == 1 {
            g[0].push(10);
            g.swap(1, 2);
        }
        if g[0].len() > 6 {
            let m = g[0].clone();
            g[2] = m;
            break;
        }
        i += 1;
    }
    println!("{t} {:?}", g);
    struct H {
        n: usize,
        d: Vec<u32>,
        s: u32,
    }
    impl H {
        fn step(&mut self, i: usize) {
            self.s += self.d[i];
            if self.s % 5 == 0 {
                self.n = self.n.saturating_sub(1);
            }
            if i == 4 {
                self.d = vec![7; 30]
            }
        }
    }
    let mut h = H {
        n: 25,
        d: (0..30).collect(),
        s: 0,
    };
    let mut i = 0;
    while i < h.n {
        h.step(i);
        i += 1;
    }
    println!("{i} {} {}", h.n, h.s);
    let c = Cell::new(3);
    let mut o = vec![];
    let f = |x: i32| {
        if x % 4 == 0 {
            c.set(c.get() + 1)
        }
    };
    for x in 0..bb(20) {
        o.push(c.get() * x);
        f(x);
    }
    println!("{:?}", o);
    let rc = Rc::new(RefCell::new(vec![1]));
    let r2 = rc.clone();
    for i in 0..10 {
        let l = rc.borrow().len();
        if l < 6 {
            r2.borrow_mut().push(i + l)
        }
        let s: usize = rc.borrow().iter().sum();
        print!("{s} ");
    }
    println!();
}
#[derive(Debug, Clone, Copy)]
struct An {
    l: Option<usize>,
    r: Option<usize>,
    v: u32,
}
#[test]
fn arena_bounds() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut a: Vec<An> = vec![];
    let mut r = Rng(8);
    for i in 0..500u32 {
        let n = An {
            l: (i > 0).then(|| r.below(i) as usize),
            r: (i > 3).then(|| (i - 3) as usize),
            v: r.next_u32(),
        };
        a.push(n);
    }
    let mut s = vec![499usize];
    let mut h = 0u64;
    let mut c = 0;
    while let Some(k) = s.pop() {
        c += 1;
        if c > 3000 {
            break;
        }
        let n = a[k];
        h = mix(h, n.v as u64);
        if let Some(l) = n.l {
            s.push(l)
        }
        if let Some(q) = n.r {
            s.push(q)
        }
    }
    println!("{h} {c}");
    let idx = a.len() - 1;
    a.truncate(100);
    println!("{}", catch_unwind(AssertUnwindSafe(|| a[idx].v)).is_err());
    let i2 = a.len();
    a.push(a[0]);
    a.pop();
    println!(
        "{} {}",
        catch_unwind(AssertUnwindSafe(|| a[i2].v)).is_err(),
        a.get(i2).is_none()
    );
    let e = catch_unwind(AssertUnwindSafe(|| {
        let mut t = 0u32;
        #[expect(
            clippy::needless_range_loop,
            reason = "indexing one past the end must panic"
        )]
        for i in 0..=a.len() {
            t = t.wrapping_add(a[i].v)
        }
        t
    }));
    println!("{}", e.is_err());
    let mut st = vec![1u32; 5];
    let k = st.len();
    st.clear();
    println!("{}", catch_unwind(AssertUnwindSafe(|| st[k - 1])).is_err());
}
struct D<'a>(u32, &'a RefCell<Vec<u32>>);
impl Drop for D<'_> {
    fn drop(&mut self) {
        self.1.borrow_mut().push(self.0)
    }
}
#[test]
fn drop_order() {
    std::panic::set_hook(Box::new(|_| {}));
    let l = RefCell::new(vec![]);
    let show = |t: &str| {
        println!("{t} {:?}", l.borrow());
        l.borrow_mut().clear()
    };
    {
        let _a = D(1, &l);
        let v = vec![D(2, &l), D(3, &l)];
        let _b = (D(4, &l), D(5, &l));
        let [x, _] = [D(6, &l), D(7, &l)];
        drop(v);
        let _ = D(8, &l);
        let _z = x;
    }
    show("a");
    let mut v: Vec<D> = (0..10).map(|i| D(i, &l)).collect();
    v.drain(2..4);
    show("b");
    v.retain(|d| d.0 % 2 == 1);
    show("c");
    v[0] = D(50, &l);
    show("d");
    let mut it = v.into_iter();
    it.next();
    show("e");
    drop(it);
    show("f");
    let r = catch_unwind(AssertUnwindSafe(|| {
        let _q = D(60, &l);
        let _v: Vec<_> = vec![D(61, &l), D(62, &l)];
        if bb(true) {
            panic!("x")
        }
    }));
    println!("{}", r.is_err());
    show("g");
    let b: Box<dyn Fn() + '_> = {
        let d = D(70, &l);
        Box::new(move || println!("{}", d.0))
    };
    b();
    drop(b);
    show("h");
    let mut o = Some(D(80, &l));
    o = o.filter(|d| d.0 == 81);
    show("i");
    let _ = o.is_none();
    let rc = Rc::new(D(90, &l));
    let r2 = rc.clone();
    drop(rc);
    show("j");
    drop(r2);
    show("k");
    std::mem::forget(D(99, &l));
    let e: Result<D, D> = Err(D(91, &l));
    let _ = e.or_else(|x| {
        if x.0 > 1 {
            Ok::<D, D>(D(92, &l))
        } else {
            Err(x)
        }
    });
    show("l");
}
#[test]
fn retain_panic() {
    std::panic::set_hook(Box::new(|_| {}));
    let l = RefCell::new(vec![]);
    let mut v: Vec<D> = (0..8).map(|i| D(i, &l)).collect();
    let r = catch_unwind(AssertUnwindSafe(|| {
        v.retain(|d| {
            if d.0 == 5 {
                panic!("p")
            }
            d.0 % 2 == 0
        })
    }));
    println!(
        "{} {:?} {:?}",
        r.is_err(),
        v.iter().map(|d| d.0).collect::<Vec<_>>(),
        l.borrow()
    );
}
#[test]
fn sorts() {
    let mut r = Rng(21);
    let v: Vec<(i32, u32)> = (0..3000).map(|i| (r.below(50) as i32 - 25, i)).collect();
    let mut a = v.clone();
    a.sort_by_key(|x| x.0);
    assert!(a
        .windows(2)
        .all(|w| w[0].0 < w[1].0 || (w[0].0 == w[1].0 && w[0].1 < w[1].1)));
    let mut f: Vec<f64> = (0..1000)
        .map(|i| {
            if i % 97 == 0 {
                -0.0
            } else if i % 89 == 0 {
                0.0
            } else {
                r.f() * 1e3 - 500.0
            }
        })
        .collect();
    f.sort_by(|a, b| a.total_cmp(b));
    let z = f
        .iter()
        .filter(|x| **x == 0.0)
        .map(|x| x.is_sign_negative())
        .collect::<Vec<_>>();
    println!("{:?}", z);
    f.sort_by(|a, b| b.partial_cmp(a).unwrap());
    println!("{:?}", &f[..4]);
    let mut u: Vec<u64> = (0..500)
        .map(|_| (r.next_u32() as u64) << r.below(33))
        .collect();
    u.sort_unstable();
    println!("{:?} {}", &u[495..], u.is_sorted());
    u.sort_unstable_by_key(|x| std::cmp::Reverse(x % 1000));
    println!(
        "{}",
        u.iter()
            .map(|x| x % 1000)
            .collect::<Vec<_>>()
            .is_sorted_by(|a, b| a >= b)
    );
    let mut s: Vec<String> = (0..200)
        .map(|_| {
            ["é", "z", "😀", "\u{ffff}", "a", "Z", ""][r.below(7) as usize]
                .repeat(1 + r.below(2) as usize)
        })
        .collect();
    s.sort();
    s.dedup();
    println!("{:?}", s);
    println!("{:?}", u.binary_search_by(|p| p.cmp(&3)).is_err());
    let mut bb2: Vec<B> = (0..40).map(|i| mk(&mut r, i)).collect();
    bb2.sort_by(|a, b| b.x.partial_cmp(&a.x).unwrap().then(a.id.cmp(&b.id)));
    println!("{:?}", bb2.iter().map(|b| b.id).collect::<Vec<_>>());
    let mut w = v.clone();
    w.select_nth_unstable(1500);
    println!("{:?}", w[1500]);
}
#[test]
fn copies() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut a = [1u8, 2, 3, 4, 5, 6, 7, 8];
    a.copy_within(0..5, 2);
    println!("{:?}", a);
    let mut b = vec![0u32; 6];
    b[1..4].copy_from_slice(&[7, 8, 9]);
    println!("{:?}", b);
    println!(
        "{}",
        catch_unwind(AssertUnwindSafe(|| b[..2].copy_from_slice(&[1]))).is_err()
    );
    let z = vec![0f64; 100_000];
    println!("{}", z.iter().sum::<f64>() + z.len() as f64);
    let mut nb = vec![vec![0u8; 3]; 4];
    nb[1][2] = 5;
    println!("{:?}", nb);
    let mut c = vec![1i64 << 40; 5];
    c.resize(8, -1);
    c.extend_from_within(..2);
    c.fill(3);
    c.splice(1..3, [9, 8, 7]);
    println!("{:?}", c);
    let mut fl = vec![1.0f32; 3];
    fl[0] = 0.1;
    println!("{:?} {}", fl, fl[0] as f64);
    let s = [1u16, 2, 3, 4, 5];
    for c in s.chunks(2) {
        print!("{:?}", c)
    }
    for c in s.rchunks_exact(2) {
        print!("{:?}", c)
    }
    println!();
    let mut q = std::collections::VecDeque::new();
    for i in 0..40 {
        q.push_back(i);
        if i % 3 == 0 {
            q.pop_front();
        }
        if i % 7 == 0 {
            q.push_front(-i)
        }
    }
    q.rotate_left(5);
    q.make_contiguous().sort();
    println!("{:?}", q);
}
