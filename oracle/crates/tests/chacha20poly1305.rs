use chacha20poly1305::aead::{Aead, AeadInPlace, KeyInit, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce, XChaCha20Poly1305, XNonce};

#[test]
fn rfc8439_aead_vector_and_tamper_rejection() {
    // RFC 8439 Section 2.8.2 AEAD test vector.
    let key_bytes =
        hex::decode("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f").unwrap();
    let nonce_bytes = hex::decode("070000004041424344454647").unwrap();
    let aad = hex::decode("50515253c0c1c2c3c4c5c6c7").unwrap();
    let plaintext = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";

    let cipher = ChaCha20Poly1305::new(Key::from_slice(&key_bytes));
    let nonce = Nonce::from_slice(&nonce_bytes);
    let ct = cipher
        .encrypt(
            nonce,
            Payload {
                msg: plaintext.as_slice(),
                aad: &aad,
            },
        )
        .unwrap();

    let expected_ct = concat!(
        "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6",
        "3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b36",
        "92ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc",
        "3ff4def08e4b7a9de576d26586cec64b6116",
        "1ae10b594f09e26a7e902ecbd0600691"
    );
    assert_eq!(hex::encode(&ct), expected_ct);

    let pt = cipher
        .decrypt(
            nonce,
            Payload {
                msg: &ct,
                aad: &aad,
            },
        )
        .unwrap();
    assert_eq!(pt, plaintext);

    // Wrong AAD or flipped ciphertext bit must fail authentication.
    assert!(cipher
        .decrypt(
            nonce,
            Payload {
                msg: &ct,
                aad: b"wrong-aad",
            }
        )
        .is_err());
    let mut tampered = ct.clone();
    tampered[5] ^= 0x80;
    assert!(cipher
        .decrypt(
            nonce,
            Payload {
                msg: &tampered,
                aad: &aad,
            }
        )
        .is_err());
}

#[test]
fn xchacha20poly1305_detached_in_place() {
    let key = Key::from_slice(&[0x42u8; 32]);
    let cipher = XChaCha20Poly1305::new(key);
    let nonce = XNonce::from_slice(&[0x11u8; 24]);
    let mut buf = b"extended nonce authenticated message".to_vec();
    let tag = cipher
        .encrypt_in_place_detached(nonce, b"hdr", &mut buf)
        .unwrap();
    assert_ne!(&buf[..], b"extended nonce authenticated message");
    cipher
        .decrypt_in_place_detached(nonce, b"hdr", &mut buf, &tag)
        .unwrap();
    assert_eq!(&buf[..], b"extended nonce authenticated message");
}
