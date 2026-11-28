use indexmap::{IndexMap, IndexSet};

#[test]
fn indexmap_basic_ops() {
    let mut map = IndexMap::new();
    map.insert("alpha", 1);
    map.insert("beta", 2);
    map.insert("gamma", 3);
    assert_eq!(map.get("beta"), Some(&2));
    assert_eq!(map.get_index(1), Some((&"beta", &2)));
    assert_eq!(map.shift_remove("beta"), Some(2));
    let keys: Vec<_> = map.keys().copied().collect();
    assert_eq!(keys, vec!["alpha", "gamma"]);
    let mut set = IndexSet::new();
    for i in 0..40 {
        set.insert(i * 3);
    }
    assert_eq!(set.len(), 40);
    assert!(set.contains(&33));
}
