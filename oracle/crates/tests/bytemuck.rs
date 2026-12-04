use bytemuck::{
    bytes_of, bytes_of_mut, cast, cast_slice, cast_slice_mut, from_bytes, from_bytes_mut,
    pod_read_unaligned, try_cast_slice, zeroed_box, zeroed_vec, Pod, Zeroable,
};

#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
struct ZeroHeader {
    magic: u32,
    flags: u16,
    version: u16,
    offset: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
struct Vertex {
    pos: [f32; 3],
    color: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
struct MixedPod {
    tag: u8,
    delta: i8,
    count: u16,
    id: u32,
    big: u64,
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

#[test]
fn pod_struct_bytes_of_from_bytes_and_cast_slice() {
    let mut v = Vertex {
        pos: [1.0, -2.5, 0.25],
        color: 0x1122_3344,
    };
    let raw = bytes_of(&v);
    assert_eq!(raw.len(), 16);
    assert_eq!(&raw[0..4], &1.0_f32.to_le_bytes());
    assert_eq!(&raw[4..8], &(-2.5_f32).to_le_bytes());
    assert_eq!(&raw[8..12], &0.25_f32.to_le_bytes());
    assert_eq!(&raw[12..16], &[0x44, 0x33, 0x22, 0x11]);

    let mut owned_bytes = raw.to_vec();
    let parsed: &Vertex = from_bytes(&owned_bytes);
    assert_eq!(*parsed, v);

    let parsed_mut: &mut Vertex = from_bytes_mut(&mut owned_bytes);
    parsed_mut.pos[1] = 4.0;
    parsed_mut.color = 0xAABB_CCDD;
    assert_eq!(&owned_bytes[4..8], &4.0_f32.to_le_bytes());
    assert_eq!(&owned_bytes[12..16], &[0xDD, 0xCC, 0xBB, 0xAA]);

    let raw_mut = bytes_of_mut(&mut v);
    raw_mut[12] = 0x99;
    assert_eq!(v.color, 0x1122_3399);

    let mut verts = [
        Vertex {
            pos: [1.0, 2.0, 3.0],
            color: 0x0102_0304,
        },
        Vertex {
            pos: [4.0, 5.0, 6.0],
            color: 0x0506_0708,
        },
    ];
    let slice_bytes: &[u8] = cast_slice(&verts);
    assert_eq!(slice_bytes.len(), 32);
    assert_eq!(&slice_bytes[12..16], &[4, 3, 2, 1]);
    assert_eq!(&slice_bytes[28..32], &[8, 7, 6, 5]);
    let slice_bytes_mut: &mut [u8] = cast_slice_mut(&mut verts);
    slice_bytes_mut[28] = 0xFE;
    assert_eq!(verts[1].color, 0x0506_07FE);

    let roundtrip_buf: Vec<u8> = cast_slice::<Vertex, u8>(&verts).to_vec();
    let roundtrip: &[Vertex] = cast_slice(&roundtrip_buf);
    assert_eq!(roundtrip, &verts);

    let m = MixedPod {
        tag: 0x7A,
        delta: -5,
        count: 0x1234,
        id: 0xDEAD_BEEF,
        big: 0x0102_0304_0506_0708,
    };
    let m_bytes = bytes_of(&m).to_vec();
    assert_eq!(m_bytes.len(), 16);
    assert_eq!(m_bytes[0], 0x7A);
    assert_eq!(m_bytes[1], (-5i8) as u8);
    assert_eq!(&m_bytes[2..4], &[0x34, 0x12]);
    assert_eq!(&m_bytes[4..8], &[0xEF, 0xBE, 0xAD, 0xDE]);
    assert_eq!(
        &m_bytes[8..16],
        &[0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01]
    );
    let m_back: &MixedPod = from_bytes(&m_bytes);
    assert_eq!(*m_back, m);

    let mut unaligned = vec![0xAAu8];
    unaligned.extend_from_slice(&m_bytes);
    unaligned.push(0xBB);
    let read_m: MixedPod = pod_read_unaligned(&unaligned[1..17]);
    assert_eq!(read_m, m);
}
