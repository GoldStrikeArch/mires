use std::io::Cursor;

fn build_valid_stored_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(data);
        let mut h = crc32fast::Hasher::new();
        h.update(tag);
        h.update(data);
        out.extend_from_slice(&h.finalize().to_be_bytes());
    }

    let mut out = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"tEXt", b"Software\0mires-oracle");

    let row_bytes = (width as usize) * 4;
    let mut raw = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for y in 0..(height as usize) {
        raw.push(0); // Filter::NoFilter
        raw.extend_from_slice(&rgba[y * row_bytes..(y + 1) * row_bytes]);
    }
    // RFC 1950 zlib wrapper around a single RFC 1951 stored deflate block.
    assert!(raw.len() <= u16::MAX as usize);
    let len = raw.len() as u16;
    let nlen = !len;
    let mut zlib = Vec::with_capacity(2 + 5 + raw.len() + 4);
    zlib.extend_from_slice(&[0x78, 0x01]); // CMF/FLG (deflate, fastest, valid header checksum)
    zlib.push(0x01); // BFINAL=1, BTYPE=00 (stored)
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&nlen.to_le_bytes());
    zlib.extend_from_slice(&raw);
    let adler = adler2::adler32_slice(&raw);
    zlib.extend_from_slice(&adler.to_be_bytes());

    chunk(&mut out, b"IDAT", &zlib);
    chunk(&mut out, b"IEND", &[]);
    out
}

#[test]
fn png_decode_rgba_text_and_crc_validation() {
    let width = 8u32;
    let height = 6u32;
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.push((x * 32) as u8);
            pixels.push((y * 40) as u8);
            pixels.push(((x ^ y) * 25) as u8);
            pixels.push(if (x + y) % 2 == 0 { 128 } else { 255 });
        }
    }

    let encoded = build_valid_stored_png(width, height, &pixels);
    let decoder = png::Decoder::new(Cursor::new(&encoded));
    let mut reader = decoder.read_info().unwrap();
    assert_eq!(reader.info().width, width);
    assert_eq!(reader.info().height, height);
    assert_eq!(reader.info().color_type, png::ColorType::Rgba);
    assert_eq!(reader.info().uncompressed_latin1_text.len(), 1);
    assert_eq!(
        reader.info().uncompressed_latin1_text[0].text,
        "mires-oracle"
    );

    let mut decoded = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut decoded).unwrap();
    assert_eq!(&decoded[..info.buffer_size()], &pixels[..]);

    // Corrupted IDAT byte must fail CRC/decoding.
    let mut corrupt = encoded.clone();
    let mid = corrupt.len() / 2;
    corrupt[mid] ^= 0xFF;
    let mut bad_reader = png::Decoder::new(Cursor::new(&corrupt))
        .read_info()
        .unwrap();
    let mut scratch = vec![0u8; bad_reader.output_buffer_size().unwrap()];
    assert!(bad_reader.next_frame(&mut scratch).is_err());
}
