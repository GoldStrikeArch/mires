use std::hint::black_box;

pub fn show() {
    let mut s = black_box(String::from("🪐ö"));
    let snap = s.clone();
    let snap_len = snap.len();

    // Mutate at UTF-8 char boundaries and verify independent snapshot never aliases.
    s.insert_str(0, "a:");
    s.replace_range(2..6, "п");
    let bad_slice = s.get(0..3); // splits 2-byte 'п' at byte index 2..4
    let indices: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();

    let mut bytes = s.clone().into_bytes();
    bytes.push(b'!');
    let roundtrip = String::from_utf8(bytes).unwrap();

    println!(
        "{snap} {snap_len} {s} {} {:?} {:?} {roundtrip}",
        s.len(),
        bad_slice,
        indices
    );
}
