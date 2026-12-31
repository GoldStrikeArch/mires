// Regression for Cheerp-style `BYTE_LAYOUT` POD unions (partial/unequal-size overwrites,
// float/int bit punning, escaping `&mut` field borrows, copy independence, zeroed arrays)
// and Tier-2 non-POD unions (`ManuallyDrop` sibling clearing and drop soundness).

use std::hint::black_box;
use std::mem::ManuallyDrop;

#[repr(C)]
#[derive(Clone, Copy)]
struct LowHi {
    lo: u32,
    hi: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union Pod8 {
    b: u8,
    w: u16,
    u32_val: u32,
    f32_val: f32,
    u64_val: u64,
    f64_val: f64,
    bytes: [u8; 8],
    pair: LowHi,
}

#[repr(C)]
union NonPod {
    text: ManuallyDrop<String>,
    nums: ManuallyDrop<Vec<u32>>,
    raw: u64,
}

#[inline(never)]
fn mutate_u32_ref(r: &mut u32, delta: u32) {
    *r = r.wrapping_add(delta);
}

#[inline(never)]
fn test_pod_union(seed: u64) -> (u64, u32, u32, u32, u64, u64, [u8; 8]) {
    let mut u = Pod8 { u64_val: seed };
    // Partial smaller-field overwrites must preserve upper bytes!
    u.w = 0x1234;
    u.b = 0x56;
    let after_partial = unsafe { u.u64_val };

    // Escaping `&mut` borrow through a union field must update the shared byte buffer.
    let saved_copy = u;
    unsafe {
        mutate_u32_ref(&mut u.u32_val, 0x0001_0000);
    }
    let lo_after = unsafe { u.pair.lo };
    let hi_after = unsafe { u.pair.hi };
    let copy_lo = unsafe { saved_copy.pair.lo };

    // Float <-> int bit punning.
    u.f32_val = black_box(3.5f32);
    let f32_bits = unsafe { u.u32_val };
    u.f64_val = black_box(-12.25f64);
    let f64_bits = unsafe { u.u64_val };

    // Zeroed array of POD unions + partial byte write.
    let mut arr: [Pod8; 2] = unsafe { [std::mem::zeroed(), std::mem::zeroed()] };
    arr[1].pair = LowHi {
        lo: f32_bits,
        hi: lo_after,
    };
    unsafe {
        arr[1].bytes[0] ^= 0xff;
    }
    let arr_bytes = unsafe { arr[1].bytes };

    (
        after_partial,
        lo_after,
        hi_after,
        copy_lo,
        u64::from(f32_bits),
        f64_bits,
        arr_bytes,
    )
}

#[inline(never)]
fn test_non_pod_union(n: u32) -> (String, usize, u64) {
    let mut u = NonPod {
        text: ManuallyDrop::new(format!("val-{n}")),
    };
    let s1 = unsafe { ManuallyDrop::take(&mut u.text) };
    // Overwrite with another `ManuallyDrop` variant and mutate through `&mut`.
    u.nums = ManuallyDrop::new(vec![n, n + 1, n + 2]);
    unsafe {
        (*u.nums).push(n + 3);
    }
    let v = unsafe { ManuallyDrop::take(&mut u.nums) };
    u.raw = 0xfeed_face_cafe_0000u64 | u64::from(n);
    let r = unsafe { u.raw };
    (s1, v.len() + v[3] as usize, r)
}

pub fn show() {
    let pod = test_pod_union(black_box(0x8877_6655_4433_2211));
    let non_pod = test_non_pod_union(black_box(17));
    println!("{pod:?} {non_pod:?}");
}
