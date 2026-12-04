use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

#[derive(Zeroize, ZeroizeOnDrop)]
struct SecretBundle {
    key: [u8; 32],
    nonce: u64,
    label: String,
    extra: Vec<u8>,
}

#[test]
fn zeroize_primitives_collections_and_derive() {
    let mut arr = [0xAAu8; 32];
    arr.zeroize();
    assert_eq!(arr, [0u8; 32]);

    let mut vec = vec![1u32, 2, 3, 4, 5];
    vec.zeroize();
    assert!(vec.is_empty());

    let mut s = String::from("top-secret-password");
    s.zeroize();
    assert!(s.is_empty());

    let mut bundle = SecretBundle {
        key: [0x55; 32],
        nonce: 0xDEAD_BEEF_CAFE_BABE,
        label: "session".into(),
        extra: vec![9, 8, 7],
    };
    bundle.zeroize();
    assert_eq!(bundle.key, [0u8; 32]);
    assert_eq!(bundle.nonce, 0);
    assert!(bundle.label.is_empty());
    assert!(bundle.extra.is_empty());

    let z = Zeroizing::new(vec![10u8, 20, 30, 40]);
    assert_eq!(z.len(), 4);
    assert_eq!(z[2], 30);
    drop(z);
}
