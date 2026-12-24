use mires_native_diff::*;
use std::collections::*;
use std::hash::*;
use std::rc::Rc;

#[test]
fn byte_array_hash_key() {
    let mut map = HashMap::new();
    for i in 0..std::hint::black_box(60u32) {
        map.insert(byte_key(i), i);
    }
    assert_eq!(map.len(), 50);
    assert_eq!(map.get(&byte_key(3)), Some(&53));
}

#[derive(Default, Clone)]
struct Fx(u64);
impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, b: &[u8]) {
        for x in b {
            self.0 = (self.0.rotate_left(5) ^ *x as u64).wrapping_mul(0x517cc1b727220a95);
        }
    }
}
type Fm<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
fn sorted<K: Ord + Clone, V: Clone, S>(m: &HashMap<K, V, S>) -> Vec<(K, V)> {
    let mut v: Vec<_> = m.iter().map(|(a, b)| (a.clone(), b.clone())).collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}
macro_rules! ops {
    ($name:ident, $map:ty, $k:expr) => {
        #[test]
        fn $name() {
            let key = $k;
            let mut r = Rng(99);
            let mut m: $map = Default::default();
            let mut b = BTreeMap::new();
            let mut h = 0u64;
            for i in 0..6000u32 {
                let k = key(r.below(180));
                match r.below(12) {
                    0..=3 => {
                        let x = m.insert(k.clone(), i as i64);
                        let y = b.insert(k, i as i64);
                        assert_eq!(x, y);
                        h = mix(h, x.unwrap_or(-1) as u64)
                    }
                    4 | 5 => {
                        let x = m.remove(&k);
                        assert_eq!(x, b.remove(&k));
                        h = mix(h, x.unwrap_or(-2) as u64)
                    }
                    6 => {
                        *m.entry(k.clone()).or_insert(7) += 3;
                        *b.entry(k).or_insert(7) += 3
                    }
                    7 => {
                        if let Some(v) = m.get_mut(&k) {
                            *v ^= 0x5_0000_0001
                        }
                        if let Some(v) = b.get_mut(&k) {
                            *v ^= 0x5_0000_0001
                        }
                    }
                    8 => {
                        m.entry(k.clone())
                            .and_modify(|v| *v -= 1)
                            .or_insert_with(|| -5);
                        b.entry(k).and_modify(|v| *v -= 1).or_insert_with(|| -5);
                    }
                    9 => {
                        assert_eq!(m.contains_key(&k), b.contains_key(&k));
                        assert_eq!(m.get(&k), b.get(&k));
                        assert_eq!(m.get_key_value(&k), b.get_key_value(&k))
                    }
                    10 if i % 40 == 0 => {
                        m.retain(|_, v| *v % 3 != 0);
                        b.retain(|_, v| *v % 3 != 0)
                    }
                    11 => {
                        if let hash_map::Entry::Occupied(o) = m.entry(k.clone()) {
                            let (a, c) = o.remove_entry();
                            assert_eq!(b.remove_entry(&k), Some((a, c)))
                        }
                    }
                    _ => {
                        for v in m.values_mut() {
                            *v += 1
                        }
                        for v in b.values_mut() {
                            *v += 1
                        }
                    }
                }
                assert_eq!(m.len(), b.len());
            }
            let c = m.clone();
            let s = sorted(&m);
            assert_eq!(s, b.clone().into_iter().collect::<Vec<_>>());
            m.clear();
            assert!(m.is_empty() && c.len() == b.len() && c != m);
            let mut d = c.clone();
            let mut t: Vec<_> = d.drain().collect();
            t.sort();
            assert_eq!(t, s);
            assert_eq!(d.len(), 0);
            d.extend(t.clone());
            assert_eq!(d, c);
            println!("{h} {:?}", s.iter().take(12).collect::<Vec<_>>());
        }
    };
}
ops!(u32_std, HashMap<u32, i64>, |x: u32| x.wrapping_mul(0x9E37_79B9));
ops!(i64_std, HashMap<i64, i64>, |x: u32| (x as i64 - 90) * 0x1_0000_0001);
ops!(u64_fx, Fm<u64, i64>, |x: u32| u64::MAX - (x as u64) * 3);
ops!(string_std, HashMap<String, i64>, |x: u32| match x % 5 { 0 => format!("é{x}"), 1 => "__proto__".to_string(), 2 => "constructor".into(), 3 => format!("😀{}", x / 5), _ => String::new() + &"a".repeat((x % 7) as usize) });
ops!(string_fx, Fm<String, i64>, |x: u32| format!("{}\u{0}{}", x % 9, x / 9));
ops!(char_std, HashMap<char, i64>, |x: u32| char::from_u32(0x1F600 + x).unwrap());
ops!(tuple_std, HashMap<(u32, u32), i64>, |x: u32| (x / 13, x % 13));
ops!(tuple_str, HashMap<(String, i32), i64>, |x: u32| (format!("{}", x % 13), -(x as i32) / 13));
ops!(bool_opt, HashMap<Option<u8>, i64>, |x: u32| if x % 7 == 0 {
    None
} else {
    Some((x % 7) as u8)
});
ops!(rcstr, HashMap<Rc<str>, i64>, |x: u32| Rc::<str>::from(
    format!("k{x}")
));
ops!(unit, HashMap<(), i64>, |_x: u32| ());
ops!(u128k, HashMap<u128, i64>, |x: u32| (x as u128) << 70 | 5);
#[derive(Clone, Debug, PartialOrd, Ord)]
struct Ci(String);
impl PartialEq for Ci {
    fn eq(&self, o: &Ci) -> bool {
        self.0.eq_ignore_ascii_case(&o.0)
    }
}
impl Eq for Ci {}
impl Hash for Ci {
    fn hash<H: Hasher>(&self, h: &mut H) {
        for b in self.0.bytes() {
            h.write_u8(b.to_ascii_lowercase())
        }
    }
}
#[derive(Clone, Copy, Debug)]
struct Mod(u32);
impl PartialEq for Mod {
    fn eq(&self, o: &Mod) -> bool {
        self.0 % 10 == o.0 % 10
    }
}
impl Eq for Mod {}
impl Hash for Mod {
    fn hash<H: Hasher>(&self, h: &mut H) {
        (self.0 % 10).hash(h)
    }
}
#[test]
fn custom_eq() {
    let mut m = HashMap::new();
    for s in ["Abc", "aBC", "x", "X", "é", "É"] {
        println!("{:?}", m.insert(Ci(s.into()), s));
    }
    let mut v: Vec<_> = m.iter().map(|(k, v)| (k.0.clone(), *v)).collect();
    v.sort();
    println!("{:?}", v);
    println!("{:?}", m.get(&Ci("ABC".into())));
    let mut s = HashSet::new();
    println!(
        "{:?}",
        (0..30).map(|i| s.insert(Mod(i))).filter(|x| *x).count()
    );
    println!("{:?}", s.get(&Mod(25)));
    println!("{:?}", s.replace(Mod(25)));
    println!("{:?}", s.get(&Mod(5)));
    let mut fm: Fm<Mod, u32> = Fm::default();
    for i in 0..30 {
        *fm.entry(Mod(i)).or_default() += i;
    }
    let mut w: Vec<_> = fm.into_iter().map(|(k, v)| (k.0, v)).collect();
    w.sort();
    println!("{:?}", w);
}
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Key {
    A,
    B(i32),
    C { s: String, n: u64 },
    D(Box<Key>),
}
#[test]
fn enum_keys_nested() {
    let mut m: HashMap<Key, Vec<Key>> = HashMap::new();
    let mk = |i: i32| match i % 4 {
        0 => Key::A,
        1 => Key::B(i % 9),
        2 => Key::C {
            s: format!("{}", i % 6),
            n: (i as u64 % 5) << 40,
        },
        _ => Key::D(Box::new(Key::B(i % 5))),
    };
    for i in 0..300 {
        m.entry(mk(i)).or_default().push(mk(i * 7 + 1));
        if i % 11 == 0 {
            m.remove(&mk(i + 2));
        }
    }
    let mut v: Vec<_> = m
        .iter()
        .map(|(k, v)| (k.clone(), v.len(), v.last().cloned()))
        .collect();
    v.sort();
    println!("{:?}", v);
    let mut n: HashMap<String, HashMap<String, Vec<u32>>> = HashMap::new();
    for i in 0..500u32 {
        n.entry(format!("o{}", i % 7))
            .or_default()
            .entry(format!("i{}", i % 11))
            .or_default()
            .push(i);
        if i % 50 == 0 {
            if let Some(q) = n.get_mut("o3") {
                q.remove("i4");
            }
        }
    }
    let c = n.clone();
    n.get_mut("o1").unwrap().get_mut("i1").unwrap().clear();
    let mut o: Vec<_> = c
        .iter()
        .map(|(a, b)| {
            (
                a.clone(),
                b.values().map(|v| v.iter().sum::<u32>()).sum::<u32>(),
                b.len(),
            )
        })
        .collect();
    o.sort();
    println!("{:?} {}", o, n["o1"]["i1"].len());
}
struct D(u32, Rc<std::cell::RefCell<Vec<u32>>>);
impl Drop for D {
    fn drop(&mut self) {
        self.1.borrow_mut().push(self.0)
    }
}
#[test]
fn value_drops() {
    let log = Rc::new(std::cell::RefCell::new(vec![]));
    let mut m = HashMap::new();
    for i in 0..20u32 {
        m.insert(i % 6, D(i, log.clone()));
    }
    println!("{:?}", log.borrow());
    m.remove(&3);
    m.remove(&77);
    println!("{:?}", log.borrow().last());
    m.insert(1, D(100, log.clone()));
    let x = m.entry(2).or_insert(D(200, log.clone()));
    x.0 += 1000;
    println!("{:?}", log.borrow());
    m.retain(|k, _| k % 2 == 0);
    let l = log.borrow().len();
    println!("{l}");
    drop(m);
    let mut z = log.borrow().clone();
    z.sort();
    println!("{:?} {}", z, Rc::strong_count(&log));
}
#[test]
fn sets() {
    let a: HashSet<i32> = (0..50).collect();
    let b: HashSet<i32> = (25..80).step_by(3).collect();
    let s = |i: Vec<i32>| {
        let mut v = i;
        v.sort();
        v
    };
    println!(
        "{:?}\n{:?}\n{:?}\n{:?}",
        s(a.intersection(&b).copied().collect()),
        s(a.difference(&b).copied().collect()),
        s(b.difference(&a).copied().collect()),
        s((&a ^ &b).into_iter().collect())
    );
    println!(
        "{} {} {}",
        a.is_subset(&b),
        a.is_disjoint(&b),
        (&a | &b).len()
    );
    let mut c = a.clone();
    println!("{:?} {:?} {}", c.take(&3), c.take(&3), a.contains(&3));
    let t: HashSet<&str> = "a b a c b".split(' ').collect();
    println!("{}", t.len());
}
