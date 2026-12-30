// expect: ["a", "b"]
use mires::collections::HashMap;

pub fn show() {
    let mut m: HashMap<u32, String> = HashMap::new();
    m.insert(1, "b".into());
    m.insert(2, "a".into());
    let mut v: Vec<String> = m.values().cloned().collect();
    v.sort();
    println!("{v:?}");
}
