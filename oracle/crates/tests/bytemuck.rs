use bytemuck::{
    bytes_of, cast, cast_slice, cast_slice_mut, from_bytes, pod_read_unaligned, try_cast_slice,
};

#[test]
fn pod_scalar_casts_slice_views_and_unaligned_reads() {
    let mut words: [u32; 2] = [0x0403_0201, 0x0807_0605];
    let bytes: &[u8] = cast_slice(&words);
    assert_eq!(bytes, &[1, 2, 3, 4, 5, 6, 7, 8]);

    let bytes_mut: &mut [u8] = cast_slice_mut(&mut words);
    bytes_mut[0] = 0xFF;
    assert_eq!(words[0], 0x0403_02FF);

    let single: u32 = 0x1122_3344;
    let raw: &[u8] = bytes_of(&single);
    assert_eq!(raw, &[0x44, 0x33, 0x22, 0x11]);
    let back: &u32 = from_bytes(raw);
    assert_eq!(*back, single);

    let f: f32 = cast(0x3f80_0000u32);
    assert_eq!(f, 1.0_f32);
    let bits: u32 = cast(2.0_f32);
    assert_eq!(bits, 0x4000_0000);

    // Unaligned read from offset 1.
    let unaligned_buf = [0u8, 0x78, 0x56, 0x34, 0x12, 0u8];
    let val: u32 = pod_read_unaligned(&unaligned_buf[1..5]);
    assert_eq!(val, 0x1234_5678);

    // Mismatched size must return an Err cleanly.
    assert!(try_cast_slice::<u8, u32>(&[1, 2, 3]).is_err());
}
