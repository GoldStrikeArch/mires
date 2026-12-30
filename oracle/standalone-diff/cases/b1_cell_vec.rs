use std::cell::Cell;
struct Q(Cell<Vec<String>>);
impl Q {
    fn push(&self, s: &str) {
        let mut v = self.0.take();
        v.push(s.to_string());
        self.0.set(v);
    }
    fn drain(&self) -> Vec<String> {
        self.0.take()
    }
}
pub fn show() {
    let q = Q(Cell::new(Vec::new()));
    q.push("a");
    q.push("b");
    println!("{:?}", q.drain());
    q.push("c");
    println!("{:?} {:?}", q.drain(), q.drain());
}
