use ropey::Rope;

#[test]
fn rope_multichunk_utf8_edits_and_cow_clone() {
    let mut base = String::new();
    for i in 0..200 {
        base.push_str(&format!("line {i:03}: café 日本語 🦀\n"));
    }

    let mut rope = Rope::from_str(&base);
    assert_eq!(rope.len_lines(), 201);
    assert_eq!(rope.len_bytes(), base.len());
    assert_eq!(rope.len_chars(), base.chars().count());

    // CoW clone stays independent across mutations.
    let snapshot = rope.clone();

    let line50_start = rope.line_to_char(50);
    let line51_start = rope.line_to_char(51);
    rope.remove(line50_start..line51_start);
    rope.insert(line50_start, "REPLACED LINE 50 🚀\n");

    assert_eq!(rope.line(50).to_string(), "REPLACED LINE 50 🚀\n");
    assert_eq!(snapshot.line(50).to_string(), "line 050: café 日本語 🦀\n");

    // UTF-16 index conversion consistency on surrogate pair emoji.
    let slice = rope.line(50);
    let u16_len = slice.len_utf16_cu();
    assert_eq!(u16_len, slice.to_string().encode_utf16().count());

    // Reconstruct full text via chunks iterator.
    let collected: String = rope.chunks().collect();
    assert_eq!(collected.len(), rope.len_bytes());
    assert_eq!(snapshot.to_string(), base);
}
