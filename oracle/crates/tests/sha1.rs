use sha1::{Digest, Sha1};

#[test]
fn sha1_vectors_and_streaming() {
    assert_eq!(
        format!("{:x}", Sha1::digest(b"The quick brown fox jumps over the lazy dog")),
        "2fd4e1c67a2d28fced849ee1bb76e7391b93eb12"
    );
    let mut h = Sha1::new();
    h.update(b"The quick brown fox ");
    h.update(b"jumps over the lazy dog");
    assert_eq!(format!("{:x}", h.finalize()), "2fd4e1c67a2d28fced849ee1bb76e7391b93eb12");
}
