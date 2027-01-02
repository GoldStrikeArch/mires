// Regression H4:
// 1. Overwriting `MaybeUninit<FlatStruct>`, `ManuallyDrop<MaybeUninit<Pair>>`,
//    `MaybeUninit<[u32; 4]>`, and `MaybeUninit<Pod8>` via `&mut` (including `*dst = MaybeUninit::uninit()`)
//    must not peel through transparent unions into an inline field/element overwrite.
// 2. Overwriting a `FlatFields` struct, plain struct, tuple, enum, or `Vec` slot containing a
//    `NullNiche Option<Inner>` where `Inner` has raw pointer identity observed must preserve
//    `Inner`'s identity (not bypass `_boxes` tracking via premature `is_indirect` filtering).

use std::hint::black_box;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::ptr;

#[derive(Clone, Copy)]
struct FlatStruct {
    a: u32,
    b: u32,
    c: i32,
}

#[derive(Clone, Copy)]
struct Pair {
    x: u32,
    y: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union Pod8 {
    u64_val: u64,
    pair: [u32; 2],
    bytes: [u8; 8],
}

#[derive(Clone, Copy)]
struct Inner {
    val: u32,
    tag: u32,
}

struct OuterFlatOpt {
    coords: Pair,
    opt: Option<Inner>,
    seq: u32,
}

struct OuterPlainOpt {
    label: u32,
    opt: Option<Inner>,
}

enum Holder {
    Opt(Option<Inner>),
    Num(u32),
}

#[inline(never)]
fn overwrite_mu_struct(dst: &mut MaybeUninit<FlatStruct>, val: MaybeUninit<FlatStruct>) {
    *dst = val;
}

#[inline(never)]
fn overwrite_md_mu_pair(
    dst: &mut ManuallyDrop<MaybeUninit<Pair>>,
    val: ManuallyDrop<MaybeUninit<Pair>>,
) {
    *dst = val;
}

#[inline(never)]
fn overwrite_mu_arr(dst: &mut MaybeUninit<[u32; 4]>, val: MaybeUninit<[u32; 4]>) {
    *dst = val;
}

#[inline(never)]
fn overwrite_mu_pod(dst: &mut MaybeUninit<Pod8>, val: MaybeUninit<Pod8>) {
    *dst = val;
}

#[inline(never)]
fn overwrite_pod(dst: &mut Pod8, val: Pod8) {
    *dst = val;
}

#[inline(never)]
fn overwrite_outer_flat(dst: &mut OuterFlatOpt, val: OuterFlatOpt) {
    *dst = val;
}

#[inline(never)]
fn overwrite_outer_plain(dst: &mut OuterPlainOpt, val: OuterPlainOpt) {
    *dst = val;
}

#[inline(never)]
fn overwrite_tuple(dst: &mut (u32, Option<Inner>), val: (u32, Option<Inner>)) {
    *dst = val;
}

#[inline(never)]
fn overwrite_holder(dst: &mut Holder, val: Holder) {
    *dst = val;
}

#[inline(never)]
fn observe_inner_ptr(opt: &Option<Inner>) -> *const Inner {
    match opt {
        Some(inner) => black_box(inner as *const Inner),
        None => ptr::null(),
    }
}

fn opt_pair(opt: Option<Inner>) -> Option<(u32, u32)> {
    opt.map(|i| (i.val, i.tag))
}

pub fn show() {
    // 1a. `MaybeUninit<FlatStruct>` transitions: uninit -> init -> uninit -> uninit -> init.
    let mut mu_s: MaybeUninit<FlatStruct> = MaybeUninit::uninit();
    overwrite_mu_struct(
        &mut mu_s,
        MaybeUninit::new(FlatStruct {
            a: black_box(1),
            b: black_box(2),
            c: black_box(-3),
        }),
    );
    overwrite_mu_struct(&mut mu_s, MaybeUninit::uninit());
    overwrite_mu_struct(&mut mu_s, MaybeUninit::uninit());
    overwrite_mu_struct(
        &mut mu_s,
        MaybeUninit::new(FlatStruct {
            a: black_box(11),
            b: black_box(22),
            c: black_box(-33),
        }),
    );
    let final_s = unsafe { mu_s.assume_init() };

    // 1b. `ManuallyDrop<MaybeUninit<Pair>>` transitions.
    let mut md_mu_p = ManuallyDrop::new(MaybeUninit::<Pair>::uninit());
    overwrite_md_mu_pair(
        &mut md_mu_p,
        ManuallyDrop::new(MaybeUninit::new(Pair {
            x: black_box(5),
            y: black_box(6),
        })),
    );
    overwrite_md_mu_pair(&mut md_mu_p, ManuallyDrop::new(MaybeUninit::uninit()));
    overwrite_md_mu_pair(
        &mut md_mu_p,
        ManuallyDrop::new(MaybeUninit::new(Pair {
            x: black_box(55),
            y: black_box(66),
        })),
    );
    let final_p = unsafe { ManuallyDrop::into_inner(md_mu_p).assume_init() };

    // 1c. `MaybeUninit<[u32; 4]>` transitions.
    let mut mu_arr: MaybeUninit<[u32; 4]> = MaybeUninit::uninit();
    overwrite_mu_arr(&mut mu_arr, MaybeUninit::new(black_box([1, 2, 3, 4])));
    overwrite_mu_arr(&mut mu_arr, MaybeUninit::uninit());
    overwrite_mu_arr(&mut mu_arr, MaybeUninit::new(black_box([9, 8, 7, 6])));
    let final_arr = unsafe { mu_arr.assume_init() };

    // 1d. `MaybeUninit<Pod8>` + direct `Pod8` (`ByteLayoutUnion`) overwrite.
    let mut mu_pod: MaybeUninit<Pod8> = MaybeUninit::uninit();
    overwrite_mu_pod(
        &mut mu_pod,
        MaybeUninit::new(Pod8 {
            pair: [black_box(0x1122_3344), black_box(0x5566_7788)],
        }),
    );
    overwrite_mu_pod(&mut mu_pod, MaybeUninit::uninit());
    overwrite_mu_pod(
        &mut mu_pod,
        MaybeUninit::new(Pod8 {
            u64_val: black_box(0x0102_0304_0506_0708),
        }),
    );
    let mut pod = unsafe { mu_pod.assume_init() };
    overwrite_pod(
        &mut pod,
        Pod8 {
            pair: [black_box(0xaaaa_bbbb), black_box(0xcccc_dddd)],
        },
    );
    let pod_bytes = unsafe { pod.bytes };

    // 2a. `OuterFlatOpt` (`FlatFields` + `NullNiche Option<Inner>`): pointer identity preserved!
    let mut flat_opt = black_box(OuterFlatOpt {
        coords: Pair { x: 1, y: 2 },
        opt: Some(Inner { val: 10, tag: 1 }),
        seq: 1,
    });
    let p_flat_1 = observe_inner_ptr(&flat_opt.opt);
    overwrite_outer_flat(
        &mut flat_opt,
        OuterFlatOpt {
            coords: Pair {
                x: black_box(3),
                y: black_box(4),
            },
            opt: Some(Inner {
                val: black_box(77),
                tag: black_box(2),
            }),
            seq: 2,
        },
    );
    let p_flat_2 = observe_inner_ptr(&flat_opt.opt);
    let flat_same_addr = ptr::eq(p_flat_1, p_flat_2);
    let flat_mid = (
        flat_opt.coords.x,
        flat_opt.coords.y,
        opt_pair(flat_opt.opt),
        flat_opt.seq,
    );
    overwrite_outer_flat(
        &mut flat_opt,
        OuterFlatOpt {
            coords: Pair { x: 5, y: 6 },
            opt: None,
            seq: 3,
        },
    );
    let flat_is_none = flat_opt.opt.is_none();
    overwrite_outer_flat(
        &mut flat_opt,
        OuterFlatOpt {
            coords: Pair { x: 7, y: 8 },
            opt: Some(Inner { val: 99, tag: 3 }),
            seq: 4,
        },
    );
    let flat_end = (
        flat_opt.coords.x,
        flat_opt.coords.y,
        opt_pair(flat_opt.opt),
        flat_opt.seq,
    );

    // 2b. Plain struct `OuterPlainOpt` + slot overwrite in `Vec<OuterFlatOpt>`.
    let mut plain_opt = black_box(OuterPlainOpt {
        label: 10,
        opt: Some(Inner { val: 20, tag: 1 }),
    });
    let p_plain_1 = observe_inner_ptr(&plain_opt.opt);
    overwrite_outer_plain(
        &mut plain_opt,
        OuterPlainOpt {
            label: 11,
            opt: Some(Inner { val: 21, tag: 2 }),
        },
    );
    let p_plain_2 = observe_inner_ptr(&plain_opt.opt);
    let plain_same_addr = ptr::eq(p_plain_1, p_plain_2);

    let mut vec_opt = vec![OuterFlatOpt {
        coords: Pair { x: 1, y: 1 },
        opt: Some(Inner { val: 50, tag: 5 }),
        seq: 10,
    }];
    let p_vec_1 = observe_inner_ptr(&vec_opt[0].opt);
    vec_opt[0] = OuterFlatOpt {
        coords: Pair { x: 2, y: 3 },
        opt: Some(Inner { val: 60, tag: 6 }),
        seq: 11,
    };
    let p_vec_2 = observe_inner_ptr(&vec_opt[0].opt);
    let vec_same_addr = ptr::eq(p_vec_1, p_vec_2);
    let vec_end = (
        vec_opt[0].coords.x,
        vec_opt[0].coords.y,
        opt_pair(vec_opt[0].opt),
        vec_opt[0].seq,
    );

    // 2c. Tuple `(u32, Option<Inner>)` and enum `Holder::Opt(Option<Inner>)`.
    let mut tup = black_box((1u32, Some(Inner { val: 30, tag: 7 })));
    let p_tup_1 = observe_inner_ptr(&tup.1);
    overwrite_tuple(&mut tup, (2u32, Some(Inner { val: 31, tag: 8 })));
    let p_tup_2 = observe_inner_ptr(&tup.1);
    let tup_same_addr = ptr::eq(p_tup_1, p_tup_2);

    let mut holder = black_box(Holder::Opt(Some(Inner { val: 40, tag: 9 })));
    let p_hold_1 = match &holder {
        Holder::Opt(o) => observe_inner_ptr(o),
        Holder::Num(_) => ptr::null(),
    };
    overwrite_holder(&mut holder, Holder::Opt(Some(Inner { val: 41, tag: 10 })));
    let p_hold_2 = match &holder {
        Holder::Opt(o) => observe_inner_ptr(o),
        Holder::Num(_) => ptr::null(),
    };
    let hold_same_addr = ptr::eq(p_hold_1, p_hold_2);
    let hold_mid = match &holder {
        Holder::Opt(o) => opt_pair(*o),
        Holder::Num(_) => None,
    };
    overwrite_holder(&mut holder, Holder::Num(123));
    let hold_end = match holder {
        Holder::Opt(_) => 0,
        Holder::Num(n) => n,
    };

    println!(
        "mu=(({},{},{}),({},{}),{final_arr:?},{pod_bytes:?}) flat=({flat_same_addr},{flat_is_none},{flat_mid:?},{flat_end:?}) plain=({plain_same_addr},{},{:?}) vec=({vec_same_addr},{vec_end:?}) tup=({tup_same_addr},{},{:?}) hold=({hold_same_addr},{hold_mid:?},{hold_end})",
        final_s.a,
        final_s.b,
        final_s.c,
        final_p.x,
        final_p.y,
        plain_opt.label,
        opt_pair(plain_opt.opt),
        tup.0,
        opt_pair(tup.1),
    );
}
