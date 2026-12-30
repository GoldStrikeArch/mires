#![allow(dead_code, unused)]
use std::hint::black_box;
#[derive(Clone, Copy, Debug, PartialEq)]
struct P {
    id: u32,
    ok: bool,
}
fn ps(n: u32) -> Vec<P> {
    (0..n)
        .map(|i| P {
            id: i,
            ok: i % 3 != 2,
        })
        .collect()
}
#[derive(Clone, Copy)]
struct N<'a> {
    v: &'a [P],
    i: usize,
}
struct It<'a> {
    cur: Option<N<'a>>,
}
impl<'a> Iterator for It<'a> {
    type Item = N<'a>;
    fn next(&mut self) -> Option<N<'a>> {
        let n = self.cur.take();
        self.cur = n.and_then(|n| (n.i + 1 < n.v.len()).then(|| N { v: n.v, i: n.i + 1 }));
        n
    }
}
pub fn show() {
    let v = ps(black_box(6));
    println!(
        "{:?}",
        It {
            cur: Some(N { v: &v, i: 0 })
        }
        .filter(|n| n.v[n.i].ok)
        .last()
        .map(|n| n.i)
    );
}
