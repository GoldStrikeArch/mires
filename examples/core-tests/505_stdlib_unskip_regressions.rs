//! Regression for the 5 compiler & runtime bugs uncovered while unskipping full
//! `coretests`/`alloctests` across `dev` and `release-speed`:
//! 1. `i64_pair`: `NonZero<u64>` niche unpack preserving unsigned `>>> 0` inside `BigInt(...)`.
//! 2. `loop_opt/hoist`: bracket-index property writes (`f["i1"] = ...`) must invalidate LICM
//!    hoisting (triggered by `VecDeque` equality/hashing after rotation).
//! 3. `intrinsics`: `try_lower_local_scalar_byte_copy` handling `ByteView` (`ThinPtr`) sources
//!    via `charCodeAt` (triggered by `core::hash::sip::u8to64_le` on `&str`).
//! 4. `ptr.rs` + `runtime/shim.js::retype_rc`: unwrapping ZST slice `*mut [()]` nested slot
//!    objects when reshaping `RcInner<[()]>` (triggered by `Rc<[()]>::from_iter`).
//! 5. `runtime/shim.js::erase_array`: registering `_boxes` with `totalSize` stride when unwrapping
//!    an indirect array element (triggered by `slice::rotate_right` on `[[u32; 4]]`).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::collections::VecDeque;
use alloc::rc::Rc;
use core::hash::{Hash, Hasher};
use core::hint::black_box;
use core::num::NonZero;

#[inline(never)]
fn check_nonzero_isqrt(n: u64) {
    let a = n.isqrt();
    if let Some(nz) = NonZero::new(n) {
        let b = nz.isqrt().get();
        assert_eq!(a, b);
    }
}

#[allow(deprecated)]
#[inline(never)]
fn sip_hash_str(s: &str) -> u64 {
    let mut h = core::hash::SipHasher::new();
    s.hash(&mut h);
    h.finish()
}

#[allow(deprecated)]
#[inline(never)]
fn sip_hash_bytes(b: &[u8]) -> u64 {
    let mut h = core::hash::SipHasher::new();
    h.write(b);
    h.write_u8(0xff);
    h.finish()
}

#[no_mangle]
pub extern "C" fn rust_entry() {
    // 1. NonZero<u64>::isqrt with low word having bit 31 set (u64::MAX -> isqrt = 0xffff_ffff)
    for n in [1u64, (1u64 << 62) - 1, 1u64 << 62, u64::MAX - 1, u64::MAX] {
        check_nonzero_isqrt(black_box(n));
    }

    // 2. VecDeque rotation equality & hashing (LICM bracket-index write)
    let mut d1: VecDeque<i32> = (0..10).collect();
    let mut d2: VecDeque<i32> = (0..10).collect();
    for rot in 0..10 {
        d1.rotate_left(1);
        d2.rotate_left(1);
        assert_eq!(black_box(&d1), black_box(&d2));
        let _ = rot;
    }
    let mut d3 = VecDeque::with_capacity(16);
    for x in 0..8 {
        d3.push_back(x);
    }
    d3.pop_front();
    d3.pop_front();
    d3.push_back(8);
    d3.push_back(9);
    let d4: VecDeque<i32> = (2..10).collect();
    assert_eq!(black_box(&d3), black_box(&d4));

    // 3. SipHasher on &str (bstr ThinPtr + local scalar byte copy)
    let s = black_box("hello world! 1234567890");
    assert_eq!(sip_hash_str(s), sip_hash_bytes(s.as_bytes()));
    let short = black_box("abcde");
    assert_eq!(sip_hash_str(short), sip_hash_bytes(short.as_bytes()));

    // 4. Rc<[()]>::from_iter TrustedLen ZST slice allocation + drop
    let rc_zst: Rc<[()]> = black_box(0..7usize).map(|_| ()).collect();
    assert_eq!(rc_zst.len(), 7);
    let rc_zst2 = Rc::clone(&rc_zst);
    let weak = Rc::downgrade(&rc_zst2);
    drop(weak);
    drop(rc_zst2);
    drop(rc_zst);

    // 5. slice::rotate_right on [[u32; 4]; 10] (erase_array _boxes + synthetic addr span)
    let mut arr: [[u32; 4]; 10] = core::array::from_fn(|i| [i as u32, 0, 0, i as u32 * 3]);
    for k in 1..10 {
        let mut copy = black_box(arr);
        copy.rotate_right(k);
        assert_eq!(copy[0][0], (10 - k) as u32);
        copy.rotate_left(k);
        assert_eq!(copy, arr);
    }
    arr.rotate_right(6);
    assert_eq!(arr[0], [4, 0, 0, 12]);

    print_u32(505);
}
