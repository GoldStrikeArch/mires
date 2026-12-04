#[test]
fn qoi_rgb_and_rgba_roundtrip_and_validation() {
    let w = 24u32;
    let h = 16u32;

    // RGBA image exercising flat runs, small diffs, luma diffs, hash index hits, and full RGBA ops.
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            if y < 4 {
                rgba.extend_from_slice(&[20, 40, 60, 255]); // long flat run
            } else if y < 8 {
                rgba.extend_from_slice(&[
                    (20 + x) as u8,
                    (40 + (x % 3)) as u8,
                    (60 + (y % 2)) as u8,
                    255,
                ]); // small diffs
            } else {
                rgba.extend_from_slice(&[
                    ((x * 37 + y * 13) & 0xff) as u8,
                    ((x * 11 + y * 53) & 0xff) as u8,
                    ((x ^ y) * 9) as u8,
                    if x % 4 == 0 { 180 } else { 255 },
                ]);
            }
        }
    }

    let encoded = qoi::encode_to_vec(&rgba, w, h).unwrap();
    assert_eq!(&encoded[..4], b"qoif");
    let (hdr, decoded) = qoi::decode_to_vec(&encoded).unwrap();
    assert_eq!(hdr.width, w);
    assert_eq!(hdr.height, h);
    assert_eq!(hdr.channels, qoi::Channels::Rgba);
    assert_eq!(decoded, rgba);

    // RGB roundtrip.
    let rgb: Vec<u8> = rgba
        .chunks_exact(4)
        .flat_map(|c| [c[0], c[1], c[2]])
        .collect();
    let enc_rgb = qoi::encode_to_vec(&rgb, w, h).unwrap();
    let (hdr_rgb, dec_rgb) = qoi::decode_to_vec(&enc_rgb).unwrap();
    assert_eq!(hdr_rgb.channels, qoi::Channels::Rgb);
    assert_eq!(dec_rgb, rgb);

    // Invalid magic rejected.
    assert!(qoi::decode_to_vec(b"nope000000000000000000").is_err());
}
