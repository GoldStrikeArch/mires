use uuid::{Uuid, Variant, Version};

#[test]
fn parse_format_v3_v4_v5_v7_and_v8() {
    let u = Uuid::parse_str("6ba7b810-9dad-11d1-80b4-00c04fd430c8").unwrap();
    assert_eq!(u, Uuid::NAMESPACE_DNS);
    assert_eq!(
        u.hyphenated().to_string(),
        "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
    );
    assert_eq!(u.simple().to_string(), "6ba7b8109dad11d180b400c04fd430c8");

    let v5 = Uuid::new_v5(&Uuid::NAMESPACE_DNS, b"python.org");
    assert_eq!(v5.to_string(), "886313e1-3b8a-5372-9b90-0c9aee199e5d");

    let v3 = Uuid::new_v3(&Uuid::NAMESPACE_DNS, b"python.org");
    assert_eq!(v3.to_string(), "6fa459ea-ee8a-3ca4-894e-db77e160355e");

    let v8 = Uuid::new_v8([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
    assert_eq!(v8.get_version_num(), 8);

    // Zero-config OS CSPRNG v4 and v7 UUIDs.
    let v4a = Uuid::new_v4();
    let v4b = Uuid::new_v4();
    assert_eq!(v4a.get_version(), Some(Version::Random));
    assert_eq!(v4a.get_variant(), Variant::RFC4122);
    assert_ne!(v4a, v4b);

    let v7 = Uuid::now_v7();
    assert_eq!(v7.get_version(), Some(Version::SortRand));
    assert_eq!(v7.get_variant(), Variant::RFC4122);
    assert_eq!(Uuid::parse_str(&v7.to_string()).unwrap(), v7);
}
