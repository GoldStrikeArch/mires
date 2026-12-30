use std::collections::HashMap;
struct Cache {
    fresh: HashMap<u32, String>,
    old: HashMap<u32, String>,
}
pub fn show() {
    let mut c = Cache {
        fresh: HashMap::new(),
        old: HashMap::new(),
    };
    c.fresh.insert(1, "one".into());
    c.fresh.insert(2, "two".into());
    c.old = std::mem::take(&mut c.fresh);
    c.fresh.insert(3, "three".into());
    println!(
        "{} {} {:?} {:?}",
        c.fresh.len(),
        c.old.len(),
        c.old.get(&1),
        c.fresh.get(&3)
    );
}
