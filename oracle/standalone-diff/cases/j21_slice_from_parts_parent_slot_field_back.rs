// Regression C3: `byte_sub` from a struct field or nested struct field back to its parent
// followed by `slice::from_raw_parts` (both element slices and byte slices) must preserve
// parent slot metadata (`$es`, `$pr`, byte views) and resolve nested field-back chains.

use std::hint::black_box;
use std::mem::{offset_of, size_of};
use std::ptr;
use std::slice;

#[repr(C)]
struct Inner {
    x: u32,
    y: u32,
}

#[repr(C)]
struct Mid {
    tag: u64,
    inner: Inner,
}

#[repr(C)]
struct Outer {
    hdr: u64,
    mid: Mid,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PodOuter {
    a: u32,
    b: u32,
    c: u32,
}

#[repr(C)]
struct PrefixWrap {
    first: PodOuter,
    extra: u64,
}

#[inline(never)]
unsafe fn recover_mid_slice<'a>(p_inner: *const Inner) -> &'a [Mid] {
    let p_mid = p_inner.byte_sub(offset_of!(Mid, inner)).cast::<Mid>();
    slice::from_raw_parts(p_mid, 1)
}

#[inline(never)]
unsafe fn recover_outer_slice<'a>(p_mid: *const Mid) -> &'a [Outer] {
    let p_outer = p_mid.byte_sub(offset_of!(Outer, mid)).cast::<Outer>();
    slice::from_raw_parts(p_outer, 1)
}

#[inline(never)]
unsafe fn recover_pod_bytes<'a>(p_b: *const u32) -> &'a [u8] {
    let p_pod = p_b.byte_sub(offset_of!(PodOuter, b)).cast::<u8>();
    slice::from_raw_parts(p_pod, size_of::<PodOuter>())
}

#[inline(never)]
unsafe fn recover_pod_slice<'a>(p_b: *const u32) -> &'a [PodOuter] {
    let p_pod = p_b.byte_sub(offset_of!(PodOuter, b)).cast::<PodOuter>();
    slice::from_raw_parts(p_pod, 1)
}

pub fn show() {
    let arr = black_box([
        Outer {
            hdr: 10,
            mid: Mid {
                tag: 20,
                inner: Inner { x: 1, y: 2 },
            },
        },
        Outer {
            hdr: 100,
            mid: Mid {
                tag: 200,
                inner: Inner { x: 30, y: 40 },
            },
        },
    ]);

    let (mid_tag, inner_xy, outer_hdr, outer_tag) = unsafe {
        let base: *const Outer = &arr[1];
        let p_mid = ptr::addr_of!((*base).mid);
        let p_inner = ptr::addr_of!((*p_mid).inner);
        let mid_sl = recover_mid_slice(p_inner);
        let outer_sl = recover_outer_slice(mid_sl.as_ptr());
        (
            mid_sl[0].tag,
            (mid_sl[0].inner.x, mid_sl[0].inner.y),
            outer_sl[0].hdr,
            outer_sl[0].mid.tag,
        )
    };

    let pods = black_box([
        PodOuter { a: 1, b: 2, c: 3 },
        PodOuter {
            a: 0x0102_0304,
            b: 0x0506_0708,
            c: 0x090a_0b0c,
        },
    ]);
    let (pod_sum, pod_c) = unsafe {
        let base: *const PodOuter = &pods[1];
        let p_b = ptr::addr_of!((*base).b);
        let bs = recover_pod_bytes(p_b);
        let sl = recover_pod_slice(p_b);
        let sum: u32 = bs.iter().map(|&b| u32::from(b)).sum();
        (sum, sl[0].c)
    };

    let wrapped = black_box(PrefixWrap {
        first: PodOuter {
            a: 0x0001_0002,
            b: 0x0003_0004,
            c: 0x0005_0006,
        },
        extra: 999,
    });
    let (wrap_sum, wrap_a, wrap_extra) = unsafe {
        let base: *const PrefixWrap = &wrapped;
        let p_first = ptr::addr_of!((*base).first);
        let p_b = ptr::addr_of!((*p_first).b);
        let bs = recover_pod_bytes(p_b);
        let sl = recover_pod_slice(p_b);
        let sum: u32 = bs.iter().map(|&b| u32::from(b)).sum();
        (sum, sl[0].a, wrapped.extra)
    };

    println!(
        "nested=({mid_tag},{},{},{outer_hdr},{outer_tag}) pod=({pod_sum},{pod_c:#x}) wrap=({wrap_sum},{wrap_a:#x},{wrap_extra})",
        inner_xy.0, inner_xy.1
    );
}
