use bytemuck::{
    bytes_of, cast, cast_slice, cast_slice_mut, from_bytes, pod_read_unaligned, try_cast_slice,
    zeroed_box, zeroed_vec, Zeroable,
};

#[derive(Copy, Clone, Debug, PartialEq, Zeroable)]
#[repr(C)]
struct ZeroHeader {
    magic: u32,
    flags: u16,
    version: u16,
    offset: u64,
}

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

#[test]
fn zeroable_zeroed_scalars_arrays_structs_and_allocations() {
    assert_eq!(u32::zeroed(), 0);
    assert_eq!(i64::zeroed(), 0);
    assert_eq!(f64::zeroed(), 0.0);
    assert_eq!(<[u16; 8]>::zeroed(), [0u16; 8]);

    let hdr: ZeroHeader = Zeroable::zeroed();
    assert_eq!(
        hdr,
        ZeroHeader {
            magic: 0,
            flags: 0,
            version: 0,
            offset: 0,
        }
    );

    let boxed: Box<ZeroHeader> = zeroed_box();
    assert_eq!(*boxed, hdr);

    let mut vec: Vec<u32> = zeroed_vec(16);
    assert_eq!(vec.len(), 16);
    assert!(vec.iter().all(|&x| x == 0));
    vec[3] = 42;
    assert_eq!(vec[3], 42);
}
