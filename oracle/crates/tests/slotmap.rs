use slotmap::{new_key_type, DenseSlotMap, SecondaryMap, SlotMap, SparseSecondaryMap};

new_key_type! {
    struct EntityKey;
}

#[test]
fn slotmap_generational_aba_and_secondary_maps() {
    let mut sm: SlotMap<EntityKey, String> = SlotMap::with_key();
    let k1 = sm.insert("alpha".into());
    let k2 = sm.insert("beta".into());
    let k3 = sm.insert_with_key(|k| format!("self:{k:?}"));
    assert_eq!(sm.len(), 3);
    assert!(sm[k3].starts_with("self:"));

    let mut sec: SecondaryMap<EntityKey, u32> = SecondaryMap::new();
    sec.insert(k1, 100);
    sec.insert(k2, 200);

    let mut sparse: SparseSecondaryMap<EntityKey, bool> = SparseSecondaryMap::new();
    sparse.insert(k2, true);

    assert_eq!(sm.remove(k1), Some("alpha".into()));
    assert!(!sm.contains_key(k1));
    assert_eq!(sm.get(k1), None);

    // Re-inserting reuses the freed slot with a bumped generation; stale k1 stays invalid.
    let k1_new = sm.insert("gamma".into());
    assert_ne!(k1, k1_new);
    assert_eq!(sm.get(k1), None);
    assert_eq!(sm.get(k1_new).map(String::as_str), Some("gamma"));
    assert_eq!(sec.get(k1_new), None);
    assert_eq!(sec.get(k2), Some(&200));
    assert_eq!(sparse.get(k2), Some(&true));

    sm.retain(|_, v| v != "beta");
    assert_eq!(sm.len(), 2);
    assert!(!sm.contains_key(k2));

    let mut dense = DenseSlotMap::new();
    let d1 = dense.insert(10i32);
    let d2 = dense.insert(20i32);
    let d3 = dense.insert(30i32);
    dense.remove(d1);
    assert_eq!(dense.get(d1), None);
    assert_eq!(dense.get(d2), Some(&20));
    let mut vals: Vec<i32> = dense.values().copied().collect();
    vals.sort_unstable();
    assert_eq!(vals, vec![20, 30]);
    assert_eq!(dense.get(d3), Some(&30));
}
