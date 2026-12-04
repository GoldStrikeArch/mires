use p256::ecdh::diffie_hellman;
use p256::ecdsa::signature::{Signer, Verifier};
use p256::ecdsa::{Signature, SigningKey, VerifyingKey};
use p256::{PublicKey, SecretKey};

#[test]
fn p256_ecdsa_sign_verify_and_ecdh() {
    let alice_bytes = [0x1au8; 32];
    let bob_bytes = [0x2bu8; 32];

    let sk = SigningKey::from_slice(&alice_bytes).unwrap();
    let vk = VerifyingKey::from(&sk);

    let msg = b"NIST P-256 deterministic RFC 6979 ECDSA test";
    let sig: Signature = sk.sign(msg);
    assert!(vk.verify(msg, &sig).is_ok());
    assert!(vk.verify(b"different message", &sig).is_err());

    // SEC1 encoded point roundtrip.
    let encoded = vk.to_encoded_point(true);
    let vk2 = VerifyingKey::from_encoded_point(&encoded).unwrap();
    assert_eq!(vk, vk2);
    assert!(vk2.verify(msg, &sig).is_ok());

    // ECDH shared secret agreement.
    let alice_sk = SecretKey::from_slice(&alice_bytes).unwrap();
    let bob_sk = SecretKey::from_slice(&bob_bytes).unwrap();
    let alice_pk: PublicKey = alice_sk.public_key();
    let bob_pk: PublicKey = bob_sk.public_key();

    let ss_ab = diffie_hellman(alice_sk.to_nonzero_scalar(), bob_pk.as_affine());
    let ss_ba = diffie_hellman(bob_sk.to_nonzero_scalar(), alice_pk.as_affine());
    assert_eq!(ss_ab.raw_secret_bytes(), ss_ba.raw_secret_bytes());
}
