// Compiler bug (MIRES-ECO-013): `zerocopy::FromBytes::ref_from_bytes` fails in dev profile with
// `runtime error: rustc_codegen_js: this pointer does not name a valid offset field of the target
// aggregate` (passes 100% in release-size & release-speed). Gated on `cfg(not(debug_assertions))`
// until fixed; `read_from_bytes` is additionally ignored for MIRES-ECO-004 (`WeakMap.set`).
#![cfg(not(debug_assertions))]

use zerocopy::byteorder::big_endian::{U16, U32, U64};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

#[repr(C)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
struct PacketHeader {
    magic: U32,
    version: U16,
    flags: U16,
    timestamp: U64,
}

#[test]
fn zerocopy_packet_header_ref_and_prefix_parse() {
    let hdr = PacketHeader {
        magic: U32::new(0x4D49_5253), // "MIRS"
        version: U16::new(2),
        flags: U16::new(0x0105),
        timestamp: U64::new(0x0102_0304_0506_0708),
    };
    let wire = hdr.as_bytes();
    assert_eq!(wire.len(), 16);
    assert_eq!(&wire[0..4], b"MIRS");
    assert_eq!(&wire[4..6], &[0x00, 0x02]);
    assert_eq!(&wire[6..8], &[0x01, 0x05]);

    let parsed_ref = PacketHeader::ref_from_bytes(wire).unwrap();
    assert_eq!(*parsed_ref, hdr);
    assert_eq!(parsed_ref.magic.get(), 0x4D49_5253);
    assert_eq!(parsed_ref.timestamp.get(), 0x0102_0304_0506_0708);

    let mut packet = wire.to_vec();
    packet.extend_from_slice(b"payload-data");
    let (hdr_ref, rest) = PacketHeader::ref_from_prefix(&packet).unwrap();
    assert_eq!(*hdr_ref, hdr);
    assert_eq!(rest, b"payload-data");

    assert!(PacketHeader::ref_from_bytes(&packet[..8]).is_err());
}

#[test]
#[ignore = "Compiler bug (MIRES-ECO-004): zerocopy::FromBytes::read_from_bytes -> Unalign::into_inner -> ManuallyDrop::into_inner throws TypeError: Invalid value used as weak map key in __rt.box"]
fn zerocopy_read_from_bytes() {
    let wire = [
        0x4D, 0x49, 0x52, 0x53, 0x00, 0x02, 0x01, 0x05, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08,
    ];
    let parsed = PacketHeader::read_from_bytes(&wire).unwrap();
    assert_eq!(parsed.magic.get(), 0x4D49_5253);
}
