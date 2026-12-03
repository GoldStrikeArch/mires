//! Regression for `MIRES-016` (multi-niche / multi-field niche enum transmutes):
//! POD transmutes and equality for niche enums whose untagged variant holds multiple fields,
//! non-zero-offset niches, nested niche enums, struct payloads, and padded niche layouts.

#![no_std]
#![no_main]

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use core::hint::black_box;
use core::mem::transmute;
use core::num::{NonZeroU16, NonZeroU8};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PairNiche {
    A(bool, bool),
    B,
    C,
    D,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OffsetNiche {
    A(u8, bool),
    B,
    C,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NestedOffsetNiche {
    In(OffsetNiche),
    D,
    E,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StructNiche {
    Data {
        head: u16,
        nz: NonZeroU8,
        flag: bool,
    },
    Empty1,
    Empty2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(align(4))]
struct AlignedBool(bool);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PaddedNiche {
    Val(AlignedBool),
    N1,
    N2,
}

#[inline(never)]
fn roundtrip_pair(v: PairNiche) -> (u16, PairNiche) {
    let raw: u16 = unsafe { transmute(v) };
    let back: PairNiche = unsafe { transmute(black_box(raw)) };
    (raw, back)
}

#[inline(never)]
fn roundtrip_offset(v: OffsetNiche) -> ([u8; 2], OffsetNiche) {
    let raw: [u8; 2] = unsafe { transmute(v) };
    let back: OffsetNiche = unsafe { transmute(black_box(raw)) };
    (raw, back)
}

#[inline(never)]
fn roundtrip_nested(v: NestedOffsetNiche) -> ([u8; 2], NestedOffsetNiche) {
    let raw: [u8; 2] = unsafe { transmute(v) };
    let back: NestedOffsetNiche = unsafe { transmute(black_box(raw)) };
    (raw, back)
}

#[inline(never)]
fn roundtrip_struct(v: StructNiche) -> (u32, StructNiche) {
    let raw: u32 = unsafe { transmute(v) };
    let back: StructNiche = unsafe { transmute(black_box(raw)) };
    (raw, back)
}

#[inline(never)]
fn roundtrip_opt_tuple(v: Option<(u8, NonZeroU8)>) -> (u16, Option<(u8, NonZeroU8)>) {
    let raw: u16 = unsafe { transmute(v) };
    let back: Option<(u8, NonZeroU8)> = unsafe { transmute(black_box(raw)) };
    (raw, back)
}

#[inline(never)]
fn roundtrip_opt_pair(v: Option<PairNiche>) -> (u16, Option<PairNiche>) {
    let raw: u16 = unsafe { transmute(v) };
    let back: Option<PairNiche> = unsafe { transmute(black_box(raw)) };
    (raw, back)
}

#[inline(never)]
fn roundtrip_padded(v: PaddedNiche) -> (u32, PaddedNiche) {
    let raw: u32 = unsafe { transmute(v) };
    let back: PaddedNiche = unsafe { transmute(black_box(raw)) };
    (raw, back)
}

#[inline(never)]
fn roundtrip_opt_nz16(v: Option<(NonZeroU16, bool)>) -> ([u8; 4], Option<(NonZeroU16, bool)>) {
    let raw: [u8; 4] = unsafe { transmute(v) };
    let back: Option<(NonZeroU16, bool)> = unsafe { transmute(black_box(raw)) };
    (raw, back)
}

#[no_mangle]
pub extern "C" fn rust_entry() {
    // 1. PairNiche <-> u16 (2-field bool niche enum)
    let pairs = [
        PairNiche::A(false, false),
        PairNiche::A(false, true),
        PairNiche::A(true, false),
        PairNiche::A(true, true),
        PairNiche::B,
        PairNiche::C,
        PairNiche::D,
    ];
    let mut pair_raws = [0u16; 7];
    for (i, &p) in pairs.iter().enumerate() {
        let (raw, back) = roundtrip_pair(black_box(p));
        assert_eq!(back, p);
        pair_raws[i] = raw;
    }
    // Distinct variants must encode to distinct u16 patterns.
    for i in 0..7 {
        for j in (i + 1)..7 {
            assert_ne!(pair_raws[i], pair_raws[j]);
        }
    }

    // 2. OffsetNiche <-> [u8; 2] (niche at byte offset 1)
    for v in [
        OffsetNiche::A(0x00, false),
        OffsetNiche::A(0xAB, true),
        OffsetNiche::A(0xFF, false),
        OffsetNiche::B,
        OffsetNiche::C,
    ] {
        let (_, back) = roundtrip_offset(black_box(v));
        assert_eq!(back, v);
    }

    // 3. NestedOffsetNiche <-> [u8; 2] (nested niche inside non-zero-offset field)
    for v in [
        NestedOffsetNiche::In(OffsetNiche::A(0x12, false)),
        NestedOffsetNiche::In(OffsetNiche::A(0xFE, true)),
        NestedOffsetNiche::In(OffsetNiche::B),
        NestedOffsetNiche::In(OffsetNiche::C),
        NestedOffsetNiche::D,
        NestedOffsetNiche::E,
    ] {
        let (_, back) = roundtrip_nested(black_box(v));
        assert_eq!(back, v);
    }

    // 4. StructNiche <-> u32 (3-field struct variant with multiple niche-bearing fields)
    for v in [
        StructNiche::Data {
            head: 0x1234,
            nz: NonZeroU8::new(1).unwrap(),
            flag: false,
        },
        StructNiche::Data {
            head: 0xABCD,
            nz: NonZeroU8::new(255).unwrap(),
            flag: true,
        },
        StructNiche::Empty1,
        StructNiche::Empty2,
    ] {
        let (_, back) = roundtrip_struct(black_box(v));
        assert_eq!(back, v);
    }

    // 5. Option<(u8, NonZeroU8)> <-> u16
    for v in [
        None,
        Some((0x00, NonZeroU8::new(1).unwrap())),
        Some((0x7F, NonZeroU8::new(200).unwrap())),
        Some((0xFF, NonZeroU8::new(255).unwrap())),
    ] {
        let (_, back) = roundtrip_opt_tuple(black_box(v));
        assert_eq!(back, v);
    }

    // 6. Option<PairNiche> <-> u16 (nested multi-niche Option over 2-field niche enum)
    for v in [
        None,
        Some(PairNiche::A(false, true)),
        Some(PairNiche::A(true, false)),
        Some(PairNiche::B),
        Some(PairNiche::C),
        Some(PairNiche::D),
    ] {
        let (_, back) = roundtrip_opt_pair(black_box(v));
        assert_eq!(back, v);
    }

    // 7. PaddedNiche <-> u32 (aligned niche-bearing payload with trailing padding)
    for v in [
        PaddedNiche::Val(AlignedBool(false)),
        PaddedNiche::Val(AlignedBool(true)),
        PaddedNiche::N1,
        PaddedNiche::N2,
    ] {
        let (_, back) = roundtrip_padded(black_box(v));
        assert_eq!(back, v);
    }

    // 8. Option<(NonZeroU16, bool)> <-> [u8; 4]
    for v in [
        None,
        Some((NonZeroU16::new(1).unwrap(), false)),
        Some((NonZeroU16::new(0xBEEF).unwrap(), true)),
    ] {
        let (_, back) = roundtrip_opt_nz16(black_box(v));
        assert_eq!(back, v);
    }

    print_u32(494);
}
