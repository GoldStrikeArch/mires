use ahash::{AHashMap, AHashSet};

#[test]
fn ahash_map_and_set() {
    let mut map = AHashMap::new();
    for i in 0..100i32 {
        map.insert(format!("k{i}"), i * 10);
    }
    assert_eq!(map.get("k57"), Some(&570));
    assert_eq!(map.remove("k57"), Some(570));
    assert_eq!(map.len(), 99);

    let mut set = AHashSet::new();
    for x in [10u64, 20, 30, 10] {
        set.insert(x);
    }
    assert_eq!(set.len(), 3);
    assert!(set.contains(&20));
}
