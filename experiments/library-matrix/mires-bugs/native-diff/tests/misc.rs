// Enums and discriminants, integers, strings, dynamic dispatch, statics, iterator adapters.
use mires_native_diff::*;
use std::cell::*;
use std::hint::black_box as bb;
use std::num::*;
use std::panic::*;
use std::sync::*;
#[derive(Clone, Debug, PartialEq)]
enum E {
    N,
    I(i32),
    S(String),
    P(f64, bool),
    V(Vec<E>),
    O(Option<Box<E>>),
}
fn flip(e: &mut E) {
    *e = match std::mem::replace(e, E::N) {
        E::N => E::I(1),
        E::I(i) if i > 40 => E::S(i.to_string()),
        E::I(i) => E::I(i * 3),
        E::S(s) => E::P(s.len() as f64, s.is_empty()),
        E::P(a, b) => E::V(vec![
            E::I(a as i32),
            if b { E::N } else { E::S("q".into()) },
        ]),
        E::V(mut v) => {
            v.push(E::N);
            if v.len() > 4 {
                E::O(v.pop().map(Box::new))
            } else {
                E::V(v)
            }
        }
        E::O(o) => o.map_or(E::N, |b| *b),
    }
}
#[test]
fn enum_state() {
    let mut v = vec![E::N; 7];
    let mut h = 0u64;
    for i in 0..700usize {
        let k = i * 5 % 7;
        let was = matches!(v[k], E::I(_));
        flip(&mut v[k]);
        let is = matches!(v[k], E::I(_));
        h = mix(h, was as u64 * 2 + is as u64);
        if let E::V(x) = &mut v[k] {
            flip(&mut x[0]);
            if matches!(x[0], E::I(_)) {
                h = mix(h, 77)
            }
        }
        let d = std::mem::discriminant(&v[k]) == std::mem::discriminant(&v[(k + 1) % 7]);
        h = mix(h, d as u64);
    }
    println!("{h} {:?}", v);
}
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
#[repr(u8)]
enum C {
    A = 3,
    B = 200,
    D = 7,
}
#[derive(Clone, Copy)]
enum U {
    L(u32),
    R(u32),
    M(i32),
}
#[test]
fn diamonds() {
    let f = |u: U| match u {
        U::L(x) => x + 1,
        U::R(x) => x + 1,
        U::M(x) => x as u32,
    };
    let g = |u: U| match u {
        U::L(x) => x as i64,
        U::R(x) => x as i64,
        U::M(x) => x as i64,
    };
    for u in [U::L(u32::MAX - 1), U::R(5), U::M(-1)] {
        println!("{} {}", f(u), g(u));
    }
    println!(
        "{:?} {} {:?}",
        C::A < C::B,
        C::B as u8 as i8,
        C::D.max(C::A)
    );
    let o: Option<Option<bool>> = bb(Some(None));
    println!("{:?} {:?}", o, o.flatten());
    let r: Result<u8, ()> = bb(Err(()));
    println!("{:?}", r.ok().xor(Some(3)));
    let z: Option<Option<Option<()>>> = bb(Some(Some(None)));
    println!("{:?}", z);
}
#[cfg(not(debug_assertions))] // Overflows on purpose.
#[test]
fn ints() {
    let mut r = Rng(77);
    let mut h = 0u64;
    let mut t = String::new();
    for i in 0..4000u32 {
        let a = (r.next_u32() as u64) << 32 | r.next_u32() as u64;
        let s = r.below(64);
        let b = if i % 9 == 0 {
            [0, 1, u64::MAX, 1 << 63, 1 << 32, 1 << 53][(i / 9 % 6) as usize]
        } else {
            r.next_u32() as u64
        };
        for x in [
            a.wrapping_mul(b),
            a >> s,
            a << s,
            (a as i64 >> s) as u64,
            a.rotate_left(s),
            a.checked_div(b).unwrap_or(9),
            a.checked_rem(b).unwrap_or(8),
            (a as i64).wrapping_div((b as i64) | 1) as u64,
            a.leading_zeros() as u64,
            b.trailing_zeros() as u64,
            a.count_ones() as u64,
            a.saturating_sub(b),
            (a as i64).saturating_mul(b as i64) as u64,
            a.swap_bytes(),
            (a as f64).to_bits(),
            (a as i64 as f32).to_bits() as u64,
            (f64::from_bits(a) as i64) as u64,
            f64::from_bits(a) as u32 as u64,
            a.isqrt(),
            ((a as u128 * b as u128) >> 64) as u64,
            a.overflowing_add(b).1 as u64,
            a.abs_diff(b),
            (a as i32 as i64) as u64,
            a.pow(3u32.min(s)),
        ] {
            if i % 700 == 0 {
                t += &format!("{x} ");
            }
            h = mix(h, x)
        }
    }
    println!("{h}\n{t}");
}
#[test]
fn ints32() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut r = Rng(78);
    let mut h = 0u64;
    for i in 0..6000u32 {
        let a = r.next_u32();
        let b = if i % 7 == 0 {
            [0, 1, u32::MAX, 1 << 31, 31][(i / 7 % 5) as usize]
        } else {
            r.next_u32() >> r.below(32)
        };
        let s = b & 31;
        for x in [
            a.wrapping_mul(b),
            a << s,
            a >> s,
            (a as i32 >> s) as u32,
            a.wrapping_shl(b),
            a.checked_shl(b).unwrap_or(5),
            a.checked_div(b).unwrap_or(1),
            (a as i32).checked_div(b as i32).unwrap_or(2) as u32,
            (a as i32).wrapping_rem((b as i32) | 1) as u32,
            (a as i32).rem_euclid((b as i32 & 0xffff) | 1) as u32,
            (a as i32).div_euclid((b as i32 & 0xffff) | 1) as u32,
            (a as i32).checked_abs().unwrap_or(6) as u32,
            a as u16 as i16 as i32 as u32,
            a.checked_add(b).unwrap_or(3),
            (a as i32).overflowing_sub(b as i32).0 as u32,
            NonZeroU32::new(b).map_or(33, |n| {
                n.leading_zeros() ^ n.trailing_zeros() ^ (n.get() >> 3)
            }),
            (a as f32) as u32,
            (a as i32 as f64 * 1.5) as i32 as u32,
            a.reverse_bits(),
            a.next_power_of_two_or(b),
            a.midpoint(b),
            a.ilog2_or(b),
        ] {
            h = mix(h, x as u64)
        }
    }
    println!("{h}");
    for (f, n) in [
        (catch_unwind(|| bb(u32::MAX) + bb(1)).is_err(), 1),
        (catch_unwind(|| bb(i32::MIN) / bb(-1)).is_err(), 2),
        (catch_unwind(|| bb(5u8) - bb(6)).is_err(), 3),
        (catch_unwind(|| bb(1u32) / bb(0)).is_err(), 4),
        (catch_unwind(|| -bb(i64::MIN)).is_err(), 5),
    ] {
        if n != 1 && n != 3 && n != 5 {
            println!("{n} {f}")
        }
    }
}
trait X {
    fn next_power_of_two_or(self, b: u32) -> u32;
    fn ilog2_or(self, b: u32) -> u32;
}
impl X for u32 {
    fn next_power_of_two_or(self, b: u32) -> u32 {
        self.checked_next_power_of_two().unwrap_or(b)
    }
    fn ilog2_or(self, b: u32) -> u32 {
        self.checked_ilog2().unwrap_or(b)
    }
}
#[test]
fn strings() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut r = Rng(12);
    let pool = [
        "a", "B", "é", "ß", "😀", "İ", " ", "\n", "Σ", "z", "\u{0}", "0", "\u{7f}", "\u{80}",
    ];
    for i in 0..60 {
        let s: String = (0..r.below(14))
            .map(|_| pool[r.below(if i % 3 == 0 { 2 } else { 14 }) as usize])
            .collect();
        let l = s.to_lowercase();
        let u = s.to_uppercase();
        println!(
            "{:?} {:?} {:?} {:?} {} {} {}",
            s,
            l,
            u,
            s.to_ascii_uppercase(),
            s.len(),
            s.chars().count(),
            s.is_ascii()
        );
        println!(
            "{:?} {:?} {:?}",
            s.find('é'),
            s.rfind("z"),
            s.char_indices()
                .filter(|c| c.1.is_alphabetic())
                .map(|c| c.0)
                .collect::<Vec<_>>()
        );
        let m = (0..=s.len())
            .rev()
            .find(|k| s.is_char_boundary(*k / 2))
            .unwrap()
            / 2;
        let (a, b) = s.split_at(m);
        println!("{:?} {:?} {:?} {}", a, b, s.get(1..), a.cmp(b) as i32);
        println!(
            "{:?} {:?}",
            s.split(|c: char| c.is_whitespace()).collect::<Vec<_>>(),
            s.trim()
        );
        let mut t = s.clone();
        t.insert(m, 'Ω');
        t.pop();
        t.retain(|c| c != 'a');
        println!(
            "{:?} {:?} {:?}",
            t,
            s.bytes().rev().take(5).collect::<Vec<_>>(),
            s.replace("é", "ee").encode_utf16().count()
        );
        println!("{}", s.eq_ignore_ascii_case(&u));
    }
    println!(
        "{:?} {:?} {:?}",
        "12".parse::<u8>(),
        "-0".parse::<f64>(),
        "1e400".parse::<f32>()
    );
    println!(
        "{:?}",
        catch_unwind(|| {
            let s = String::from("é");
            s[bb(1)..].len()
        })
        .is_err()
    );
    println!(
        "{:>8.3}|{:<6}|{:^7}|{:+e}|{:#x}|{:08.2}|{:?}",
        std::f64::consts::PI,
        "ab",
        "é",
        1234.5,
        255,
        -1.5,
        1e21
    );
    println!(
        "{:?} {:?} {} {}",
        0.1 + 0.2,
        f32::MAX,
        f64::MIN_POSITIVE,
        1.0f64
    );
    let b = vec![0xffu8, b'a', 0xc3];
    println!(
        "{:?} {}",
        String::from_utf8(b.clone()).is_err(),
        String::from_utf8_lossy(&b)
    );
}
trait Sh {
    fn a(&self) -> f64;
    fn n(&self) -> String {
        format!("d{}", self.a())
    }
}
struct Q(f64);
struct R2(f64, f64);
impl Sh for Q {
    fn a(&self) -> f64 {
        self.0 * self.0
    }
}
impl Sh for R2 {
    fn a(&self) -> f64 {
        self.0 * self.1
    }
    fn n(&self) -> String {
        "r".into()
    }
}
trait One {
    fn go(&self, x: i32) -> i32;
}
struct Only(i32);
impl One for Only {
    fn go(&self, x: i32) -> i32 {
        x + self.0
    }
}
impl<T: One + ?Sized> One for &T {
    fn go(&self, x: i32) -> i32 {
        (**self).go(x) * 2
    }
}
fn inc(x: i32) -> i32 {
    x + 1
}
fn dbl(x: i32) -> i32 {
    x * 2
}
#[test]
fn dispatch() {
    let v: Vec<Box<dyn Sh>> = (0..6)
        .map(|i| {
            if i % 2 == 0 {
                Box::new(Q(i as f64)) as Box<dyn Sh>
            } else {
                Box::new(R2(i as f64, 0.5))
            }
        })
        .collect();
    println!("{:?}", v.iter().map(|s| s.n()).collect::<Vec<_>>());
    let o = Only(3);
    let d: &dyn One = &o;
    let dd: &dyn One = &d;
    println!("{} {}", d.go(1), dd.go(1));
    let fs: [fn(i32) -> i32; 3] = [inc, dbl, inc];
    let mut x = 1;
    for i in 0..bb(9) {
        let f = fs[i % 3];
        x = f(x);
        if i % 3 == 1 {
            x -= 1
        }
    }
    println!("{x}");
    let mut fv: Vec<Box<dyn FnMut() -> i32>> = vec![];
    for i in 0..4 {
        let mut c = i;
        fv.push(Box::new(move || {
            c += i;
            c
        }))
    }
    for _ in 0..3 {
        for f in &mut fv {
            print!("{} ", f())
        }
    }
    println!();
}
static CNT: Mutex<u32> = Mutex::new(0);
static LZ: LazyLock<Vec<u32>> = LazyLock::new(|| {
    *CNT.lock().unwrap() += 1;
    (0..5).collect()
});
static ON: OnceLock<String> = OnceLock::new();
thread_local! { static TL: RefCell<Vec<u32>> = const { RefCell::new(vec![]) }; static TC: Cell<u32> = { *CNT.lock().unwrap() += 10; Cell::new(4) } }
#[test]
fn statics() {
    println!("{}", CNT.lock().unwrap());
    println!("{} {}", LZ[2], LZ.len());
    println!("{}", CNT.lock().unwrap());
    println!("{} {}", ON.get().is_none(), ON.get_or_init(|| "x".into()));
    println!("{:?} {:?}", ON.set("y".into()), ON.get());
    TL.with_borrow_mut(|v| v.push(3));
    TL.with(|v| v.borrow_mut().push(4));
    println!("{:?}", TL.take());
    TC.set(TC.get() + 1);
    println!("{} {}", TC.get(), CNT.lock().unwrap());
    let o = OnceCell::new();
    println!("{} {}", o.get_or_init(|| 3), o.get_or_init(|| 4));
    static ONCE: Once = Once::new();
    let mut k = 0;
    for _ in 0..3 {
        ONCE.call_once(|| k += 1)
    }
    println!("{k}");
}
#[test]
fn iters() {
    let v: Vec<i32> = (0..40).collect();
    println!(
        "{:?}",
        v.iter()
            .rev()
            .step_by(7)
            .zip(v.chunks(3))
            .map(|(a, c)| a * c.iter().sum::<i32>())
            .collect::<Vec<_>>()
    );
    println!(
        "{:?}",
        v.iter()
            .skip_while(|x| **x < 5)
            .take_while(|x| **x < 12)
            .scan(0, |s, x| {
                *s += x;
                Some(*s)
            })
            .collect::<Vec<_>>()
    );
    let mut p = v.iter().peekable();
    let mut g: Vec<Vec<i32>> = vec![];
    while let Some(x) = p.next() {
        let mut c = vec![*x];
        while let Some(y) = p.next_if(|y| **y / 6 == x / 6) {
            c.push(*y)
        }
        g.push(c)
    }
    println!("{:?}", g);
    println!(
        "{:?} {:?}",
        v.iter().max_by_key(|x| *x % 7),
        v.iter().min_by_key(|x| *x % 7)
    );
    println!(
        "{:?}",
        v.iter()
            .flat_map(|x| std::iter::repeat_n(x, (*x % 3) as usize))
            .rev()
            .take(9)
            .collect::<Vec<_>>()
    );
    let (a, b): (Vec<i32>, Vec<i32>) = v.iter().partition(|x| *x % 5 == 0);
    println!("{:?} {}", a, b.len());
    println!(
        "{:?}",
        v.iter().try_fold(0i8, |a, x| a.checked_add(*x as i8))
    );
    let mut z = (0..3).chain(7..9).cycle();
    println!("{:?}", z.by_ref().skip(4).take(6).collect::<Vec<_>>());
    #[expect(
        clippy::double_ended_iterator_last,
        reason = "exercise last on a reversed range"
    )]
    let last = (1..=5).rev().last();
    println!("{last:?} {:?}", (0u8..=255).count());
    println!(
        "{:?}",
        "a,b;c"
            .split([',', ';'])
            .rev()
            .enumerate()
            .collect::<Vec<_>>()
    );
    let s: Result<Vec<i32>, String> = v
        .iter()
        .map(|x| {
            if *x == 30 {
                Err(format!("e{x}"))
            } else {
                Ok(*x)
            }
        })
        .collect();
    println!("{:?}", s);
    let mut arr = [5, 3, 8, 1];
    arr.sort();
    println!(
        "{:?} {:?}",
        arr.iter().position(|x| *x == 8),
        arr.map(|x| x * 2)
    );
}
