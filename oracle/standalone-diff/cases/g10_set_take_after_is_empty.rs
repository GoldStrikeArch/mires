use std::collections::HashSet;
use std::mem;

#[derive(Default)]
pub struct Watcher {
    changed: HashSet<String>,
    runs: u32,
}

impl Watcher {
    pub fn touch(&mut self, f: &str) {
        self.changed.insert(f.to_string());
    }

    pub fn flush(&mut self) -> Option<HashSet<String>> {
        if self.changed.is_empty() {
            return None;
        }
        self.runs += 1;
        Some(mem::take(&mut self.changed))
    }
}

#[inline(never)]
pub fn drive(w: &mut Watcher, names: &[&str]) -> usize {
    for n in names {
        w.touch(n);
    }
    w.flush().map(|s| s.len()).unwrap_or(0)
}

pub fn show() {
    let mut w = Watcher::default();
    let a = drive(&mut w, &["a.rs", "b.rs", "a.rs"]);
    let b = drive(&mut w, &[]);
    let c = drive(&mut w, &["c.rs"]);
    println!("{a} {b} {c} runs {}", w.runs);
}
