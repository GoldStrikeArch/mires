use std::collections::HashMap;
use std::mem;

pub struct Cache {
    hot: HashMap<u32, String>,
    cold: HashMap<u32, String>,
}

impl Cache {
    #[inline(never)]
    pub fn rotate(&mut self) {
        if self.hot.len() >= 2 {
            self.cold = mem::take(&mut self.hot);
        }
    }
}

#[inline(never)]
fn take_direct(m: &mut HashMap<u32, String>) -> HashMap<u32, String> {
    mem::take(m)
}

pub fn show() {
    let mut c = Cache {
        hot: HashMap::new(),
        cold: HashMap::new(),
    };
    c.hot.insert(1, "a".into());
    c.hot.insert(2, "b".into());
    c.rotate();
    let drained = take_direct(&mut c.cold);
    println!(
        "hot {} cold {} drained {}",
        c.hot.len(),
        c.cold.len(),
        drained.len()
    );
}
