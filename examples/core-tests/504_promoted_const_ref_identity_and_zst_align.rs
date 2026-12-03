//! Regression for `BUG-UPSTREAM-009` and `BUG-UPSTREAM-010`:
//! - Promoted immutable `&'static` constant arrays (including `u64` / `BigInt` under ES2018)
//!   share static pointer identity across uses (`ptr::eq`).
//! - ZST constant references (`&()`, `&Foo` with `#[repr(align(4))]`) and offset ZST pointers
//!   preserve alignment and wrapping byte offsets, `&[]` matches `<Box<[i32]>>::default().as_ptr()`,
//!   and `static FOO: Foo = Foo` keeps a distinct address (`!= 4`).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::hint::black_box;

type Big = [u64; 8];
struct Pair<'a> {
    #[allow(dead_code)]
    a: isize,
    b: &'a Big,
}
const BIG_X: &'static Big = &[13, 14, 10, 13, 11, 14, 14, 15];
const PAIR_Y: &'static Pair<'static> = &Pair { a: 15, b: BIG_X };

#[repr(align(4))]
struct AlignedZst;

static STATIC_ZST: AlignedZst = AlignedZst;

const ZST_A: *const () = (&() as *const ()).wrapping_byte_add(2);
const ZST_B: *const () = (&AlignedZst as *const _ as *const ()).wrapping_byte_add(usize::MAX);
const ZST_C: *const () = (&AlignedZst as *const _ as *const ()).wrapping_byte_add(2);

#[no_mangle]
pub extern "C" fn rust_entry() {
    // BUG-UPSTREAM-009: promoted &'static [u64; 8] identity
    assert_eq!(
        black_box(BIG_X as *const Big),
        black_box(PAIR_Y.b as *const Big)
    );
    assert_eq!(PAIR_Y.b[0], 13);
    assert_eq!(PAIR_Y.b[7], 15);

    // BUG-UPSTREAM-010: ZST alignment and offset arithmetic
    let u: &'static () = black_box(&());
    assert_eq!(u as *const () as usize, 1);
    let f: &'static AlignedZst = black_box(&AlignedZst);
    assert_eq!(f as *const AlignedZst as usize, 4);

    assert_eq!(black_box(ZST_A).addr(), 3);
    assert_eq!(black_box(ZST_B).addr(), 3);
    assert_eq!(black_box(ZST_C).addr(), 6);

    assert_eq!(Vec::<i32>::new().as_ptr(), <&[i32]>::default().as_ptr());
    assert_eq!(Box::<[i32]>::default().as_ptr(), (&[]).as_ptr());
    assert_ne!(&STATIC_ZST as *const AlignedZst as usize, 4);

    print_u32(504);
}
