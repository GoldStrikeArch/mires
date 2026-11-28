use chacha20::cipher::{KeyIvInit, StreamCipher, StreamCipherSeek};
use chacha20::ChaCha20;

#[test]
fn rfc8439_encryption_decryption_and_seek() {
    let key: [u8; 32] = core::array::from_fn(|i| i as u8);
    let nonce: [u8; 12] = [0, 0, 0, 0, 0, 0, 0, 0x4a, 0, 0, 0, 0];
    let plaintext = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
    let mut buf = plaintext.to_vec();

    let mut enc = ChaCha20::new(&key.into(), &nonce.into());
    enc.seek(64u32); // block counter = 1 (RFC 8439 Section 2.4.2)
    enc.apply_keystream(&mut buf);
    assert_ne!(&buf[..], &plaintext[..]);
    assert_eq!(&buf[..8], &[0x6e, 0x2e, 0x35, 0x9a, 0x25, 0x68, 0xf9, 0x80]);

    let mut dec = ChaCha20::new(&key.into(), &nonce.into());
    dec.seek(64u32);
    dec.apply_keystream(&mut buf);
    assert_eq!(&buf[..], &plaintext[..]);
}
