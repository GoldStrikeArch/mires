use memchr::{memchr, memchr2, memchr3, memmem, memrchr};

#[test]
fn memchr_and_memmem_search() {
    let hay = b"the quick brown fox jumps over the lazy dog";
    assert_eq!(memchr(b'q', hay), Some(4));
    assert_eq!(memrchr(b'o', hay), Some(41));
    assert_eq!(memchr2(b'z', b'x', hay), Some(18));
    assert_eq!(memchr3(b'!', b'?', b'j', hay), Some(20));

    let positions: Vec<usize> = memmem::find_iter(b"ababa abab", b"aba").collect();
    assert_eq!(positions, vec![0, 6]);
    assert_eq!(memmem::find(b"hello", b""), Some(0));
    assert_eq!(memmem::rfind(b"foo bar foo", b"foo"), Some(8));
}
