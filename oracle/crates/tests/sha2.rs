use sha2::{Digest, Sha256, Sha384, Sha512};

#[test]
fn sha256_known_vectors_and_streaming() {
    assert_eq!(
        format!("{:x}", Sha256::digest(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(b"hello world")),
        "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
    );
    let payload: Vec<u8> = (0..512u32).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
    let oneshot = Sha256::digest(&payload);
    for chunk in [1, 7, 31, 64, 65, 130] {
        let mut h = Sha256::new();
        for c in payload.chunks(chunk) {
            h.update(c);
        }
        assert_eq!(h.finalize(), oneshot);
    }
}

#[test]
fn sha384_and_sha512_vectors() {
    assert_eq!(
        format!("{:x}", Sha512::digest(b"abc")),
        "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
    );
    let mut h384 = Sha384::new();
    h384.update(b"The quick brown fox ");
    h384.update(b"jumps over the lazy dog");
    assert_eq!(
        format!("{:x}", h384.finalize()),
        "ca737f1014a48f4c0b6dd43cb177b0afd9e5169367544c494011e3317dbf9a509cb1e5dc1e85a941bbee3d7f2afbc9b1"
    );
}
