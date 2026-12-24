use miniz_oxide::inflate::core::{decompress, inflate_flags::*, DecompressorOxide};
#[test]
fn inflate_stored() {
    // zlib stream with one stored block, "hello"
    let d = [
        0x78u8, 0x01, 0x01, 5, 0, 0xfa, 0xff, b'h', b'e', b'l', b'l', b'o', 0x06, 0x2c, 0x02, 0x15,
    ];
    let mut r = Box::<DecompressorOxide>::default();
    let mut o = [0u8; 16];
    println!(
        "{:?} {:?}",
        decompress(
            &mut r,
            &d,
            &mut o,
            0,
            TINFL_FLAG_PARSE_ZLIB_HEADER | TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF
        ),
        o
    );
}
#[test]
fn inflate_fixed() {
    let d = [0x4bu8, 0x4c, 0x4a, 0x4e, 0x49, 0x4d, 0x4b, 0x07, 0x00]; // "abcdefg"
    let mut r = DecompressorOxide::new();
    let mut o = [0u8; 16];
    println!(
        "{:?} {:?}",
        decompress(
            &mut r,
            &d,
            &mut o,
            0,
            TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF
        ),
        o
    );
    println!("{:?}", miniz_oxide::inflate::decompress_to_vec(&d));
}
#[test]
fn deflate_only() {
    for l in [0u8, 1, 6, 9] {
        println!(
            "{:?}",
            miniz_oxide::deflate::compress_to_vec(b"abcabcabcabcabc hello hello", l)
        );
    }
}
