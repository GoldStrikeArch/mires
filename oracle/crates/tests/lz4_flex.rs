#[test]
fn lz4_compress_decompress_roundtrip() {
    let mut input = Vec::new();
    for i in 0..80 {
        input.extend_from_slice(format!("mires-lz4-block-{i:02}-repetitive-payload!").as_bytes());
    }
    let compressed = lz4_flex::compress_prepend_size(&input);
    assert!(compressed.len() < input.len() / 2);
    let decompressed = lz4_flex::decompress_size_prepended(&compressed).unwrap();
    assert_eq!(decompressed, input);
}
