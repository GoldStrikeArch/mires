use std::ptr;

#[repr(C)]
struct HasPadding(u16, u8);

pub fn show() {
    let mut b1 = [0x11u8, 0x22, 0x33, 0x44];
    let mut b2 = [0xaau8, 0xbb, 0xcc, 0xdd];
    unsafe {
        ptr::swap_nonoverlapping(
            b1.as_mut_ptr().cast::<HasPadding>(),
            b2.as_mut_ptr().cast::<HasPadding>(),
            1,
        );
    }
    println!("{b1:02x?} {b2:02x?}");
}
