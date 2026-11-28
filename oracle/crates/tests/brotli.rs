use std::io::{Read, Write};

#[test]
fn brotli_compress_decompress_roundtrip() {
    let mut input = Vec::new();
    for i in 0..100 {
        input.extend_from_slice(format!("brotli-mires-row-{i:03}: the quick brown fox jumps!\n").as_bytes());
    }
    let mut compressed = Vec::new();
    {
        let mut w = brotli::CompressorWriter::new(&mut compressed, 4096, 4, 20);
        w.write_all(&input).unwrap();
        w.flush().unwrap();
    }
    assert!(compressed.len() < input.len() / 3);
    let mut decompressed = Vec::new();
    brotli::Decompressor::new(compressed.as_slice(), 4096)
        .read_to_end(&mut decompressed)
        .unwrap();
    assert_eq!(decompressed, input);
}
