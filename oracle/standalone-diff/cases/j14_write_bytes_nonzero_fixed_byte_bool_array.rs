// Regression R08: Non-zero `ptr::write_bytes` over fixed-size one-byte element arrays
// (`[bool; 4]`, `[u8; 4]`, `[i8; 4]`, `[[u8; 2]; 2]`, `MaybeUninit<[u8; 4]>`).

use std::hint::black_box;
use std::mem::MaybeUninit;
use std::ptr;

pub fn show() {
    let mut b_arr = black_box([false; 4]);
    let mut u8_arr = black_box([0u8; 4]);
    let mut i8_arr = black_box([0i8; 4]);
    let mut nested = black_box([[0u8; 2]; 2]);
    let mut mu = MaybeUninit::<[u8; 4]>::uninit();
    unsafe {
        ptr::write_bytes(&mut b_arr as *mut [bool; 4], 1, 1);
        ptr::write_bytes(&mut u8_arr as *mut [u8; 4], 0x5A, 1);
        ptr::write_bytes(&mut i8_arr as *mut [i8; 4], 0xFE, 1);
        ptr::write_bytes(&mut nested as *mut [[u8; 2]; 2], 0x3C, 1);
        ptr::write_bytes(mu.as_mut_ptr(), 0xA5, 1);
        let init = mu.assume_init();
        println!("b={b_arr:?} u8={u8_arr:?} i8={i8_arr:?} nested={nested:?} mu={init:?}");
    }
}
