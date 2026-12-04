use roaring::{RoaringBitmap, RoaringTreemap};

#[test]
fn roaring_bitmap_set_ops_rank_select_and_serialization() {
    let mut a = RoaringBitmap::new();
    // Mix array containers, bitmap containers (>4096 dense elements), and high-chunk keys.
    a.insert_range(0..5_000);
    for i in (100_000..101_000).step_by(3) {
        a.insert(i);
    }
    let mut b = RoaringBitmap::new();
    b.insert_range(2_500..7_500);
    b.insert(100_000);

    let union = &a | &b;
    let inter = &a & &b;
    let diff = &a - &b;
    let sym = &a ^ &b;

    assert_eq!(inter.len(), 2_501);
    assert_eq!(union.len(), a.len() + b.len() - inter.len());
    assert_eq!(diff.len(), a.len() - inter.len());
    assert_eq!(sym.len(), union.len() - inter.len());
    assert_eq!(a.min(), Some(0));
    assert_eq!(a.rank(4_999), 5_000);
    assert_eq!(a.select(5_000), Some(100_000));

    // Portable Roaring format serialization roundtrip.
    let mut bytes = Vec::new();
    a.serialize_into(&mut bytes).unwrap();
    let decoded = RoaringBitmap::deserialize_from(&bytes[..]).unwrap();
    assert_eq!(decoded, a);

    // 64-bit RoaringTreemap.
    let mut tm = RoaringTreemap::new();
    tm.insert(0);
    tm.insert(1u64 << 33);
    tm.insert(u64::MAX - 1);
    assert_eq!(tm.len(), 3);
    assert!(tm.contains(1u64 << 33));
    assert!(!tm.contains((1u64 << 33) + 1));
}
