use hashlink::{LinkedHashMap, LruCache};

#[test]
fn hashlink_ordered_map_and_lru() {
    let mut map: LinkedHashMap<String, Vec<u32>> = LinkedHashMap::new();
    for i in 0..24u32 {
        map.insert(format!("k{i}"), vec![i, i + 10]);
    }
    assert_eq!(map.len(), 24);
    assert_eq!(map.remove("k5"), Some(vec![5, 15]));
    map.to_back("k0");
    assert_eq!(map.back().map(|(k, _)| k.as_str()), Some("k0"));
    assert_eq!(map.front().map(|(k, _)| k.as_str()), Some("k1"));

    let mut lru = LruCache::new(3);
    lru.insert("a", 1);
    lru.insert("b", 2);
    lru.insert("c", 3);
    assert_eq!(lru.get("a"), Some(&1));
    lru.insert("d", 4);
    assert_eq!(lru.get("b"), None);
    assert_eq!(lru.get("a"), Some(&1));
}
