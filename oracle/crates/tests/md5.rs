use md5::{Digest, Md5};

#[test]
fn md5_rfc1321_vectors() {
    assert_eq!(format!("{:x}", Md5::digest(b"")), "d41d8cd98f00b204e9800998ecf8427e");
    assert_eq!(format!("{:x}", Md5::digest(b"abc")), "900150983cd24fb0d6963f7d28e17f72");
    let mut h = Md5::new();
    h.update(b"message ");
    h.update(b"digest");
    assert_eq!(format!("{:x}", h.finalize()), "f96b697d7cb7938d525a2f31aaf161d0");
}
