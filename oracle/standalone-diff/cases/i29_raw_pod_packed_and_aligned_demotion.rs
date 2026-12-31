// Regression for raw-POD byte-buffer operations (`#[repr(packed)]` 19-byte records,
// `#[repr(C)]` 32-byte records on a size-divisible zeroed `Vec<u8>`, `align_to::<u32>()`,
// raw byte checksums, and clean drop).

use std::hint::black_box;
use std::ptr::{addr_of, addr_of_mut};

#[repr(packed)]
#[derive(Clone, Copy)]
struct PackedHeader {
    magic: u8,
    seq: u32,
    ts: u64,
    flags: u16,
    crc: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Header32 {
    seq: u32,
    flags: u32,
    ts: u64,
    crc: u32,
    a: u32,
    b: u64,
}

#[inline(never)]
fn test_packed_and_align_to(seed: u32) -> (u8, u32, u64, u16, u32, u32, u32) {
    let mut buf: Vec<u8> = vec![0u8; 64];
    unsafe {
        let p = buf.as_mut_ptr().add(32) as *mut PackedHeader;
        addr_of_mut!((*p).magic).write(0xab);
        addr_of_mut!((*p).seq).write(0x1122_3344u32.wrapping_add(seed));
        addr_of_mut!((*p).ts).write(0x0102_0304_0506_0708u64 ^ u64::from(seed));
        addr_of_mut!((*p).flags).write(0x5a5a);
        addr_of_mut!((*p).crc).write(0x9e37_79b9u32.wrapping_mul(seed | 1));
    }
    let (magic, seq, ts, flags, crc) = unsafe {
        let p = buf.as_ptr().add(32) as *const PackedHeader;
        (
            addr_of!((*p).magic).read(),
            addr_of!((*p).seq).read(),
            addr_of!((*p).ts).read(),
            addr_of!((*p).flags).read(),
            addr_of!((*p).crc).read(),
        )
    };
    let (pre, mid, suf) = unsafe { buf.align_to::<u32>() };
    let mut wsum = 0u32;
    for &b in pre {
        wsum = wsum.wrapping_add(u32::from(b));
    }
    for &w in mid {
        wsum = wsum.wrapping_add(w);
    }
    for &b in suf {
        wsum = wsum.wrapping_add(u32::from(b));
    }
    let bsum = buf.iter().fold(0u32, |a, &b| a.wrapping_add(u32::from(b)));
    (magic, seq, ts, flags, crc, wsum, bsum)
}

#[inline(never)]
fn test_aligned32_zeroed_vec(seed: u32) -> (u64, u64) {
    // 256 is divisible by sizeof(Header32) == 32; starting at offset 0 must keep byte-view
    // access valid alongside struct writes/reads and clean `Vec<u8>` drop.
    let mut buf: Vec<u8> = vec![0u8; 256];
    let base = buf.as_mut_ptr();
    for i in 0..8usize {
        unsafe {
            let p = base.add(i * 32) as *mut Header32;
            addr_of_mut!((*p).seq).write(seed.wrapping_mul(131).wrapping_add(i as u32));
            addr_of_mut!((*p).flags).write((i as u32) ^ 0x5a5a);
            addr_of_mut!((*p).ts).write((u64::from(seed) << 16) ^ (i as u64));
            addr_of_mut!((*p).crc).write(0x9e37_79b9u32.wrapping_mul(i as u32 + seed));
            addr_of_mut!((*p).a).write(i as u32 * 7 + 3);
            addr_of_mut!((*p).b).write(0x1020_3040_5060_7080u64.wrapping_add(i as u64));
        }
    }
    let mut acc = 0u64;
    for i in 0..8usize {
        unsafe {
            let p = base.add(i * 32) as *const Header32;
            acc = acc.wrapping_add(
                u64::from(addr_of!((*p).seq).read())
                    ^ addr_of!((*p).ts).read()
                    ^ u64::from(addr_of!((*p).crc).read())
                    ^ addr_of!((*p).b).read(),
            );
        }
    }
    let bsum = buf
        .iter()
        .step_by(8)
        .fold(0u64, |a, &b| a.wrapping_add(u64::from(b)));
    (acc, bsum)
}

pub fn show() {
    let p = test_packed_and_align_to(black_box(5));
    let a = test_aligned32_zeroed_vec(black_box(9));
    println!("{p:?} {a:?}");
}
