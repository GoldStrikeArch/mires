use hashbrown::{HashMap, HashSet};

#[test]
fn hashbrown_non_scalar_grow_remove_rehash() {
    let mut map: HashMap<String, Vec<i32>> = HashMap::new();
    for i in 0..48 {
        map.insert(format!("key_{i:02}"), vec![i, i * 2, i * 3]);
    }
    assert_eq!(map.len(), 48);
    assert_eq!(map.get("key_17"), Some(&vec![17, 34, 51]));
    for i in (0..48).step_by(2) {
        assert!(map.remove(&format!("key_{i:02}")).is_some());
    }
    assert_eq!(map.len(), 24);
    for i in 100..136 {
        map.insert(format!("new_{i}"), vec![i]);
    }
    assert_eq!(map.len(), 60);
    assert_eq!(map.get("key_17"), Some(&vec![17, 34, 51]));
    assert_eq!(map.get("new_120"), Some(&vec![120]));

    let mut set: HashSet<String> = HashSet::new();
    for i in 0..32 {
        set.insert(format!("item_{i}"));
    }
    assert!(set.contains("item_25"));
    assert!(!set.contains("item_99"));
}
