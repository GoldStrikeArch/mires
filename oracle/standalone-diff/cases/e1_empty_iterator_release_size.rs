#![allow(dead_code, unused)]
#[derive(Clone, Copy)]
struct N<'a> {
    v: &'a [u32],
    i: usize,
}
struct It<'a> {
    cur: Option<N<'a>>,
}
impl<'a> N<'a> {
    fn next(self) -> Option<N<'a>> {
        if self.i + 1 < self.v.len() {
            Some(N {
                v: self.v,
                i: self.i + 1,
            })
        } else {
            None
        }
    }
}
impl<'a> Iterator for It<'a> {
    type Item = N<'a>;
    fn next(&mut self) -> Option<N<'a>> {
        let n = self.cur.take();
        self.cur = n.and_then(|n| n.next());
        n
    }
}
fn it(v: &[u32]) -> It<'_> {
    It {
        cur: if v.is_empty() {
            None
        } else {
            Some(N { v, i: 0 })
        },
    }
}
fn f(v: &[u32]) -> u32 {
    let mut s = 0;
    for n in it(v) {
        s += n.v[n.i];
    }
    s
}
pub fn show() {
    println!("{} {}", f(&[1, 2, 3]), f(&[]));
}
