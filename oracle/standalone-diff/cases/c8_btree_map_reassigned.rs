use std::collections::BTreeMap;
pub fn show() {
    let mut seen: BTreeMap<u32, u32>;
    let mut sizes = vec![];
    for day in 0..4u32 {
        seen = BTreeMap::new();
        seen.insert(day, 1);
        sizes.push(seen.len());
    }
    println!("{sizes:?}");
}
