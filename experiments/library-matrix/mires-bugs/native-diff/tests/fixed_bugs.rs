// One group per fix: shifts, loops, enums, slice-to-array casts, Cell::swap, spare Vec capacity.
use mires_native_diff::Rng64 as Rng;
use std::{
    cell::Cell,
    hint::black_box as bb,
    panic::catch_unwind,
    rc::{Rc, Weak},
};
#[inline(never)]
fn round_even(m: u64, sh: u32) -> u64 {
    let half = 1u64 << (sh - 1);
    let mask = (1u64 << sh) - 1;
    let t = m & mask;
    let odd = (m >> sh) & 1 == 1;
    let up = t > half || (odd && t == half);
    (m >> sh) + up as u64
}
#[inline(never)]
fn shifts(a: u32, b: i32, s: u32) -> [i64; 6] {
    [
        (a >> (s & 31)) as i64,
        (b >> (s & 31)) as i64,
        a.checked_shr(s).map_or(-1, |x| x as i64),
        a.wrapping_shl(s) as i64,
        (a >> 31) as i64 + ((a >> 1) < 0x8000_0000) as i64,
        a.rotate_left(s) as i64,
    ]
}
#[test]
fn shift_ranges() {
    let mut r = Rng(99);
    let mut h = 0u64;
    for i in 0..bb(6000u64) {
        let sh = 1 + (i % 12) as u32;
        let m = (r.n() >> 11 & !((1 << sh) - 1))
            | [1u64 << (sh - 1), 0, (1 << sh) - 1, (1 << (sh - 1)) + 1][(i % 4) as usize];
        h = h.wrapping_mul(1099511628211) ^ round_even(m, sh);
        let (a, b) = (r.n() as u32, r.n() as i32);
        for x in shifts(a, b, (i % 70) as u32) {
            h = h.rotate_left(5) ^ x as u64;
        }
        h ^= ((r.n() as i64) >> (i % 64)) as u64 ^ ((r.n() as u128) << (i % 128) >> 40) as u64;
        let k = (b as i8 >> (i % 8)) as i64;
        h = h.wrapping_add(k as u64);
    }
    println!("{h}");
    for f in [
        4503599627370497.5f64,
        4503599627370498.5,
        9007199254740993.0,
        0.1,
        16777217.0,
    ] {
        println!("{} {}", f, f as f32);
    }
    println!(
        "{:?} {:?}",
        "9007199254740993".parse::<f64>(),
        "16777217".parse::<f32>()
    );
}
#[test]
fn loop_writes() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut r = Rng(5);
    let mut out = vec![];
    for _ in 0..60 {
        let v: Vec<u32> = (0..40).map(|_| r.below(9) as u32).collect();
        let (mut lim, mut i, mut acc, mut st) = (v.len(), 0usize, 0u32, 0u8);
        'o: while i < lim {
            let base = lim * 2;
            let mut j = 0;
            'p: loop {
                match (v[(i + j) % v.len()], st) {
                    (0, _) => {
                        lim -= 1;
                        break 'p;
                    }
                    (1, 0) => {
                        st = 1;
                        j += 2;
                        continue 'p;
                    }
                    (2, 1) => {
                        st = 0;
                        i += 1;
                        continue 'o;
                    }
                    (3, _) if j > 3 => {
                        lim = lim.saturating_sub(2);
                        break;
                    }
                    (8, _) => {
                        acc ^= 7;
                        if acc > 9000 {
                            break 'o;
                        }
                        j += 1;
                    }
                    (x, _) => {
                        acc = acc.wrapping_mul(3) + x;
                        j += 1;
                    }
                }
                if j > 9 {
                    let q = catch_unwind(|| if acc % 5 == 0 { panic!("x") } else { 2 });
                    if q.is_err() {
                        lim = lim.saturating_sub(1);
                    }
                    break;
                }
            }
            acc = acc.wrapping_add((base - lim) as u32);
            i += 1;
        }
        out.push((i, lim, acc, st));
    }
    println!("{out:?}");
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
enum E {
    A = 1,
    B = 7,
    C = 200,
}
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(i8)]
enum N {
    M = -3,
    Z = 0,
    P = 5,
}
#[derive(Clone, Debug, PartialEq)]
enum W {
    Tag(E),
    Num(f64),
    Neg(N),
    Txt(String),
    Opt(Option<E>),
    Nil,
}
#[inline(never)]
fn step(w: W, k: u32) -> W {
    match w {
        W::Tag(E::A) => W::Num(k as f64),
        W::Tag(e) => W::Opt((e > E::B).then_some(e)),
        W::Num(x) if x > 20.0 => W::Neg(N::M),
        W::Num(x) => W::Tag(if x as u32 % 2 == 0 { E::A } else { E::C }),
        W::Neg(n) => W::Txt(format!("{}", n as i8)),
        W::Txt(s) => {
            if s == "-3" {
                W::Nil
            } else {
                W::Neg(N::P)
            }
        }
        W::Opt(Some(e)) => W::Num(e as u8 as f64),
        W::Opt(None) => W::Neg(N::Z),
        W::Nil => W::Tag(E::B),
    }
}
#[inline(never)]
fn res(k: u32) -> Result<E, N> {
    match k % 6 {
        0 => Ok(E::A),
        1 => Ok(E::B),
        2 => Ok(E::C),
        3 => Err(N::M),
        4 => Err(N::Z),
        _ => Err(N::P),
    }
}
#[test]
fn enums() {
    let mut w = W::Nil;
    for k in 0..bb(60) {
        w = step(w, k);
        println!("{w:?}");
    }
    for k in 0..bb(12) {
        let r = res(k);
        let o: Option<Option<E>> = if k % 4 == 0 { None } else { Some(r.ok()) };
        let u: Result<Result<E, N>, f64> = if k % 3 == 0 { Err(7.0) } else { Ok(r) };
        println!(
            "{r:?} {o:?} {u:?} {} {}",
            matches!(o, Some(None)),
            std::mem::size_of_val(&o)
        );
    }
}
#[test]
fn windows() {
    let mut b: Vec<u8> = (0..=255).cycle().take(700).collect();
    let mut h = [0x6a09e667u32, 0xbb67ae85, 3, 4];
    for o in (0..bb(630usize)).step_by(13) {
        let w: &[u8; 64] = b[o..o + 64].try_into().unwrap();
        #[expect(
            clippy::chunks_exact_to_as_chunks,
            reason = "exercise chunks_exact alongside as_chunks below"
        )]
        for (i, c) in w.chunks_exact(4).enumerate() {
            let x = u32::from_le_bytes(c.try_into().unwrap());
            h[i & 3] = h[i & 3].rotate_left(7).wrapping_add(x ^ h[(i + 1) & 3]);
        }
        let m: &mut [u8; 16] = (&mut b[o + 5..o + 21]).try_into().unwrap();
        m[0] ^= h[0] as u8;
        m[15] = m[1];
        m.swap(2, 9);
        if let Some((f, rest)) = b[o..].split_first_chunk::<8>() {
            h[3] ^= u64::from_be_bytes(*f) as u32 ^ rest.len() as u32;
        }
        if let Some(t) = b[..o + 9].last_chunk_mut::<4>() {
            *t = h[1].to_be_bytes();
        }
        let (ch, tail) = b[o..].as_chunks::<5>();
        h[2] = h[2].wrapping_add(ch[1][4] as u32 + tail.len() as u32);
    }
    println!("{h:x?} {:?}", b.iter().map(|x| *x as u64).sum::<u64>());
    let bad: Result<&[u8; 8], _> = b[..7].try_into();
    println!("{bad:?}");
}
struct C2 {
    w: Cell<f64>,
    h: Cell<f64>,
    s: Cell<String>,
    t: Cell<String>,
    a: [Cell<u64>; 4],
}
#[test]
fn cell_swaps() {
    let n = C2 {
        w: Cell::new(1.5),
        h: Cell::new(-2.0),
        s: Cell::new("s".into()),
        t: Cell::new("t".into()),
        a: [1, 2, 3, 1 << 60].map(Cell::new),
    };
    for i in 0..bb(7usize) {
        n.w.swap(&n.h);
        n.w.swap(&n.w);
        n.s.swap(&n.t);
        n.a[i % 4].swap(&n.a[(i * 3 + 1) % 4]);
        n.h.set(n.h.get() + i as f64);
    }
    println!(
        "{} {} {} {} {:?}",
        n.w.get(),
        n.h.get(),
        n.s.take(),
        n.t.take(),
        n.a
    );
    let v: Vec<C2> = (0..3)
        .map(|i| C2 {
            w: Cell::new(i as f64),
            h: Cell::new(9.0),
            s: Cell::default(),
            t: Cell::default(),
            a: Default::default(),
        })
        .collect();
    v[0].w.swap(&v[2].h);
    v[1].w.swap(&v[0].w);
    println!(
        "{:?}",
        v.iter().map(|c| (c.w.get(), c.h.get())).collect::<Vec<_>>()
    );
    let mut arr = [5u32, 6, 7, 8];
    let cs = Cell::from_mut(&mut arr[..]).as_slice_of_cells();
    for i in 0..bb(4usize) {
        cs[i].swap(&cs[3 - i]);
        cs[0].swap(&cs[i]);
    }
    println!("{arr:?}");
    let p = Cell::new([1, 2]);
    let q = Cell::new([3, 4]);
    p.swap(&q);
    println!("{:?} {:?}", p.get(), q.get());
}
#[derive(Clone, Debug)]
struct Dr(Rc<Cell<u32>>, u32);
impl Drop for Dr {
    fn drop(&mut self) {
        self.0
            .set(self.0.get().wrapping_mul(3).wrapping_add(self.1));
    }
}
#[test]
fn spare_capacity() {
    let c = Rc::new(Cell::new(0));
    let mut v: Vec<Option<Dr>> = Vec::with_capacity(16);
    let mut w: Vec<Weak<Dr>> = vec![];
    for i in 0..bb(50u32) {
        match i % 7 {
            0..=3 => v.push(if i % 5 == 0 {
                None
            } else {
                Some(Dr(c.clone(), i))
            }),
            4 => v.truncate(v.len() / 2),
            5 => v.resize(v.len() + 2, Some(Dr(c.clone(), 100 + i))),
            _ => {
                if i % 3 == 0 {
                    v.clear()
                } else if v.len() > 1 {
                    v.drain(1..).for_each(drop)
                }
            }
        }
        let r = Rc::new(Dr(c.clone(), i));
        w.push(Rc::downgrade(&r));
        let mut t = vec![Some(r), None];
        t.clear();
        assert!(w.last().unwrap().upgrade().is_none());
        println!("{} {} {}", c.get(), v.len(), Rc::strong_count(&c));
    }
    let mut z: Vec<Option<u32>> = vec![Some(5); 6];
    z.reserve(4);
    for x in z.iter_mut() {
        *x = Some(0);
    }
    let l = z.len();
    z.clear();
    z.resize(l, Some(0));
    println!("{z:?}");
    z.truncate(2);
    z.resize(4, Some(0));
    z.push(None);
    println!("{z:?}");
    let mut s = vec![String::from("a"); 3];
    s.clear();
    s.push("b".into());
    s.resize(4, "c".into());
    s.shrink_to_fit();
    println!("{s:?} {}", s.capacity() >= 4);
}
