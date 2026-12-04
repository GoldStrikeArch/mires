use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};

#[test]
fn rfc8032_vector_and_sign_verify_roundtrip() {
    // RFC 8032 Section 7.1 TEST 1 (empty message).
    let seed: [u8; 32] =
        hex::decode("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
            .unwrap()
            .try_into()
            .unwrap();
    let expected_pk = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a";
    let expected_sig = concat!(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155",
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    );

    let sk = SigningKey::from_bytes(&seed);
    let vk: VerifyingKey = sk.verifying_key();
    assert_eq!(hex::encode(vk.to_bytes()), expected_pk);

    let sig: Signature = sk.sign(b"");
    assert_eq!(hex::encode(sig.to_bytes()), expected_sig);
    assert!(vk.verify(b"", &sig).is_ok());
    assert!(vk.verify_strict(b"", &sig).is_ok());

    // Tampered message & tampered signature must be rejected.
    assert!(vk.verify(b"x", &sig).is_err());
    let mut bad_bytes = sig.to_bytes();
    bad_bytes[0] ^= 0x01;
    let bad_sig = Signature::from_bytes(&bad_bytes);
    assert!(vk.verify(b"", &bad_sig).is_err());

    // Non-empty message roundtrip.
    let msg = b"The quick brown fox jumps over the lazy dog";
    let sig2 = sk.sign(msg);
    assert!(vk.verify_strict(msg, &sig2).is_ok());
}
