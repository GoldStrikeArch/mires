use rustc_hash::{FxHashMap, FxHashSet};

#[test]
fn fx_map_and_set_operations() {
    let mut map: FxHashMap<String, u32> = FxHashMap::default();
    for i in 0..100u32 {
        map.insert(format!("key_{i}"), i * i);
    }
    assert_eq!(map.len(), 100);
    assert_eq!(map.get("key_42"), Some(&1764));
    assert_eq!(map.remove("key_42"), Some(1764));
    assert_eq!(map.len(), 99);

    let set: FxHashSet<u64> = (0..50).map(|x| x * 3).collect();
    assert!(set.contains(&99));
    assert!(!set.contains(&100));
}
