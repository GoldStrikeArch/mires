#[test]
fn blake3_vectors_streaming_and_xof() {
    assert_eq!(
        blake3::hash(b"").to_hex().as_str(),
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    );
    let data: Vec<u8> = (0..2500u32).map(|i| (i % 251) as u8).collect();
    let oneshot = blake3::hash(&data);

    let mut hasher = blake3::Hasher::new();
    for chunk in data.chunks(137) {
        hasher.update(chunk);
    }
    assert_eq!(hasher.finalize(), oneshot);

    let mut xof = [0u8; 64];
    hasher.finalize_xof().fill(&mut xof);
    assert_eq!(&xof[..32], oneshot.as_bytes());
    assert_ne!(&xof[32..], &[0u8; 32]);
}
