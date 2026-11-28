use hmac::{Hmac, Mac};
use sha2::Sha256;

type HmacSha256 = Hmac<Sha256>;

#[test]
fn rfc4231_test_cases() {
    // RFC 4231 Test Case 2: key = "Jefe", data = "what do ya want for nothing?"
    let mut mac = HmacSha256::new_from_slice(b"Jefe").unwrap();
    mac.update(b"what do ya want for nothing?");
    let result = mac.finalize().into_bytes();
    let hex: String = result.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        hex,
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    );

    // Verification roundtrip with long key (>64 bytes, triggers key hashing)
    let long_key = vec![0xaau8; 131];
    let mut m1 = HmacSha256::new_from_slice(&long_key).unwrap();
    m1.update(b"Test Using Larger Than Block-Size Key - Hash Key First");
    let tag = m1.finalize().into_bytes();
    let mut m2 = HmacSha256::new_from_slice(&long_key).unwrap();
    m2.update(b"Test Using Larger Than Block-Size Key - Hash Key First");
    assert!(m2.verify_slice(&tag).is_ok());
}
