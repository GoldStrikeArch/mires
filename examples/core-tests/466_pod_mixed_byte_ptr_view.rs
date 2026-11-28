//! Mixed byte+pointer POD struct byte views (`semver::Identifier`-style inline byte storage).

#![no_std]
#![no_main]

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use core::hint::black_box;
use core::mem::transmute;
use core::ptr::{self, NonNull};
use core::slice;

#[repr(C)]
#[derive(Clone, Copy)]
struct InlineId {
    head: NonNull<u8>,
    tail: [u8; 4],
}

#[inline(never)]
fn id_bytes(id: &InlineId) -> &[u8] {
    unsafe { slice::from_raw_parts(ptr::from_ref(id).cast::<u8>(), 8) }
}

#[inline(never)]
fn id_bytes_mut(id: &mut InlineId) -> &mut [u8] {
    unsafe { slice::from_raw_parts_mut(ptr::from_mut(id).cast::<u8>(), 8) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_entry() {
    let raw: [u8; 8] = black_box(*b"alpha.1\0");
    let mut id: InlineId = unsafe { transmute(raw) };
    let b = id_bytes(&id);
    print_u32(u32::from(b[0]));
    print_u32(u32::from(b[4]));
    print_u32(u32::from(b[6]));
    print_u32(u32::from(b[7]));

    // Mutate both pointer-field byte and tail-array byte via aliasing byte view.
    let bm = id_bytes_mut(&mut id);
    bm[0] = b'B';
    bm[6] = b'2';
    let b2 = id_bytes(&id);
    print_u32(u32::from(b2[0]));
    print_u32(u32::from(b2[6]));
    print_u32(u32::from(id.tail[2]));
}
