//! Verifies same-width `PtrToPtr` / `transmute_copy` scalar, pointer, signedness, and bool
//! reinterpretations, `usize -> fn()` resolution, and Dioxus-style callable closure reference
//! transmutes (`&T -> &Closure -> &dyn Fn`).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::alloc::{alloc, alloc_zeroed, dealloc, Layout};
use alloc::rc::Rc;
use core::cell::RefCell;
use core::hint::black_box;
use core::mem::{size_of, size_of_val, transmute, transmute_copy, MaybeUninit};
use core::ops::Deref;
use core::ptr::NonNull;

fn fn_a() -> u32 {
    10
}

fn fn_b() -> u32 {
    20
}

#[inline(never)]
fn fn_ptr_tc_matches_addr(f: fn() -> u32) -> bool {
    let f = black_box(f);
    let tc: usize = unsafe { transmute_copy(&f) };
    let direct: usize = unsafe { transmute::<fn() -> u32, usize>(f) };
    let addr = f as *const () as usize;
    black_box(tc) == black_box(addr) && black_box(direct) == black_box(addr) && (tc as u64) != 0
}

#[inline(never)]
fn fn_ptr_roundtrip_both(f: fn() -> u32) -> u32 {
    let addr = black_box(f) as *const () as usize;
    let via_tc: fn() -> u32 = unsafe { transmute_copy(&addr) };
    let via_direct: fn() -> u32 = unsafe { transmute(black_box(addr)) };
    black_box(via_tc)() * 100 + black_box(via_direct)()
}

#[inline(never)]
fn raw_and_ref_tc_match_addr(r: &u32) -> bool {
    let r = black_box(r);
    let p = r as *const u32;
    let tc_p: usize = unsafe { transmute_copy(&p) };
    let tc_r: usize = unsafe { transmute_copy(&r) };
    let addr = p as usize;
    black_box(tc_p) == black_box(addr) && black_box(tc_r) == black_box(addr) && addr != 0
}

#[inline(never)]
fn check_signedness_and_bool_tc() -> bool {
    let u16_max = black_box(u16::MAX);
    let i16_val: i16 = unsafe { transmute_copy(&u16_max) };
    let u32_max = black_box(u32::MAX);
    let i32_val: i32 = unsafe { transmute_copy(&u32_max) };
    let i32_neg = black_box(-1i32);
    let u32_from_i32: u32 = unsafe { transmute_copy(&i32_neg) };
    let u64_max = black_box(u64::MAX);
    let i64_val: i64 = unsafe { transmute_copy(&u64_max) };
    let u128_max = black_box(u128::MAX);
    let i128_val: i128 = unsafe { transmute_copy(&u128_max) };

    let b_true = black_box(true);
    let b_false = black_box(false);
    let u_from_t: u8 = unsafe { transmute_copy(&b_true) };
    let u_from_f: u8 = unsafe { transmute_copy(&b_false) };
    let one = black_box(1u8);
    let zero = black_box(0u8);
    let t_from_u: bool = unsafe { transmute_copy(&one) };
    let f_from_u: bool = unsafe { transmute_copy(&zero) };

    // Live write-through aliasing via cast raw pointers.
    let mut cell_u32 = black_box(0u32);
    unsafe {
        *(&mut cell_u32 as *mut u32 as *mut i32) = -7;
    }
    let mut cell_bool = black_box(false);
    unsafe {
        *(&mut cell_bool as *mut bool as *mut u8) = 1;
    }

    black_box(i16_val) == -1
        && black_box(i32_val) == -1
        && black_box(u32_from_i32) == u32::MAX
        && black_box(i64_val) == -1
        && black_box(i128_val) == -1
        && black_box(u_from_t) == 1
        && black_box(u_from_f) == 0
        && black_box(t_from_u)
        && !black_box(f_from_u)
        && black_box(cell_u32) == (-7i32) as u32
        && black_box(cell_bool)
}

#[derive(Clone)]
struct Sig {
    inner: Rc<RefCell<u32>>,
    generation: u32,
}

impl Sig {
    fn read(&self) -> u32 {
        *self.inner.borrow() + self.generation
    }

    unsafe fn deref_impl<'a>(&self) -> &'a dyn Fn() -> u32
    where
        Self: Sized + 'a,
    {
        let uninit_callable = MaybeUninit::<Self>::uninit();
        let uninit_closure = move || Self::read(unsafe { &*uninit_callable.as_ptr() });
        assert_eq!(size_of_val(&uninit_closure), size_of::<Self>());
        fn cast_lifetime<'a, T>(_a: &T, b: &'a T) -> &'a T {
            b
        }
        let reference_to_closure = cast_lifetime(&uninit_closure, unsafe { transmute(self) });
        reference_to_closure as &_
    }
}

impl Deref for Sig {
    type Target = dyn Fn() -> u32;
    fn deref(&self) -> &Self::Target {
        unsafe { self.deref_impl() }
    }
}

#[derive(Clone, Copy)]
struct SmallSig(u32);

impl SmallSig {
    fn read(&self) -> u32 {
        self.0 + 5
    }

    unsafe fn deref_impl<'a>(&self) -> &'a dyn Fn() -> u32
    where
        Self: Sized + 'a,
    {
        let uninit_callable = MaybeUninit::<Self>::uninit();
        let uninit_closure = move || Self::read(unsafe { &*uninit_callable.as_ptr() });
        assert_eq!(size_of_val(&uninit_closure), size_of::<Self>());
        fn cast_lifetime<'a, T>(_a: &T, b: &'a T) -> &'a T {
            b
        }
        let reference_to_closure = cast_lifetime(&uninit_closure, unsafe { transmute(self) });
        reference_to_closure as &_
    }
}

impl Deref for SmallSig {
    type Target = dyn Fn() -> u32;
    fn deref(&self) -> &Self::Target {
        unsafe { self.deref_impl() }
    }
}

#[inline(never)]
fn call_dyn(f: &dyn Fn() -> u32) -> u32 {
    black_box(f)()
}

#[inline(never)]
fn invoke_fn_fast_dev(f: fn() -> u32) -> u32 {
    f()
}

#[repr(C)]
#[derive(Clone, Copy)]
union FnUnion {
    addr: usize,
    f: fn() -> u32,
}

#[repr(C)]
struct IndirectU32 {
    a: u32,
}

#[repr(C)]
struct PairU32 {
    x: u32,
    y: u32,
}

#[repr(C)]
struct PairF32 {
    x: f32,
    y: f32,
}

#[repr(C)]
struct PairI32 {
    x: i32,
    y: i32,
}

#[repr(C)]
struct ArrU32 {
    arr: [u32; 2],
}

#[repr(C)]
struct ArrU8 {
    arr: [u8; 8],
}

#[inline(never)]
fn check_fast_dev_and_unsize_fn_calls() -> u32 {
    let addr = black_box(fn_a as *const () as usize);
    let u = black_box(FnUnion { addr });
    let f_union = unsafe { u.f };
    let words: [u16; 2] = black_box([(addr & 0xffff) as u16, (addr >> 16) as u16]);
    let f_words: fn() -> u32 = unsafe { *(words.as_ptr() as *const fn() -> u32) };
    let opt_fn: Option<fn() -> u32> = unsafe { transmute(addr) };
    let f_arr: [fn() -> u32; 1] = unsafe { transmute(black_box([addr])) };
    invoke_fn_fast_dev(black_box(f_union))
        + invoke_fn_fast_dev(black_box(f_words))
        + black_box(opt_fn).unwrap()()
        + invoke_fn_fast_dev(black_box(f_arr[0]))
}

#[inline(never)]
fn check_pod_view_unwrap_overlap_and_proto() -> bool {
    struct S {
        x: u32,
        b: bool,
    }
    let s = black_box(S { x: 42, b: true });
    let p_i32 = black_box((&s.x as *const u32) as *const i32);
    let slice_i32: *const [i32] = core::ptr::slice_from_raw_parts(p_i32, black_box(1usize));
    let slice_u32: *const [u32] = black_box(slice_i32) as *const [u32];
    let len1 = unsafe { (&*slice_u32).len() };

    let s0: *const [u32] = core::slice::from_ref(&s.x);
    let s1 = black_box(s0) as *const [i32];
    let sub: *const [i32] = unsafe { &(&*s1)[..0] };
    let s2 = black_box(sub) as *const [u32];
    let len0 = unsafe { (&*s2).len() };

    let p_u8 = (&s.b as *const bool) as *const u8;
    let slice_u8: *const [u8] = core::ptr::slice_from_raw_parts(p_u8, 1);
    let slice_bool: *const [bool] = black_box(slice_u8) as *const [bool];
    let len_bool = unsafe { (&*slice_bool).len() };

    let mut arr: [u32; 4] = black_box([1, 2, 3, 4]);
    let src = arr.as_ptr() as *const i32;
    let dst = unsafe { (arr.as_mut_ptr() as *mut i32).add(1) };
    unsafe {
        core::ptr::copy(black_box(src), black_box(dst), 3);
    }

    struct HasProto {
        __proto__: u8,
    }
    let mut hp = black_box(HasProto { __proto__: 255 });
    let p_i8 = (&mut hp.__proto__ as *mut u8) as *mut i8;
    let val: i8 = black_box(-2);
    unsafe {
        core::ptr::copy_nonoverlapping(&val, black_box(p_i8), 1);
    }

    let layout = Layout::from_size_align(4, 1).unwrap();
    let raw = unsafe { alloc(layout) };
    unsafe {
        raw.add(1).write(1u8);
    }
    let p_bool = black_box(raw) as *const bool;
    let sparse_b = unsafe { *black_box(p_bool).add(1) };
    unsafe { dealloc(raw, layout) };

    len1 == 1
        && len0 == 0
        && len_bool == 1
        && arr == [1, 1, 2, 3]
        && black_box(hp.__proto__) == 254
        && black_box(sparse_b)
}

#[inline(never)]
fn check_indirect_field_and_pointer_transmute_copy() -> bool {
    let ind = black_box(IndirectU32 { a: 77 });
    let r_ind: &IndirectU32 = &ind;
    let p_u32: *const u32 = unsafe { transmute_copy(&r_ind) };
    let v1 = unsafe { *black_box(p_u32) };

    let raw_val: u32 = black_box(88);
    let p_raw: *const u32 = &raw_val;
    let r_back: &IndirectU32 = unsafe { transmute_copy(&p_raw) };
    let v2 = black_box(r_back).a;

    let pf = black_box(PairF32 { x: 1.0, y: 2.0 });
    let pu: PairU32 = unsafe { transmute_copy(&pf) };
    let f32_bits_ok = black_box(pu.x) == 0x3f80_0000;

    let pmax = black_box(PairU32 { x: u32::MAX, y: 1 });
    let pi: PairI32 = unsafe { transmute_copy(&pmax) };
    let sign_ok = black_box(pi.x) == -1;

    let au = black_box(ArrU32 {
        arr: [0x0403_0201, 0x0807_0605],
    });
    let ab: ArrU8 = unsafe { transmute_copy(&au) };
    let arr_ok = black_box(ab.arr[1]) == 2 && black_box(ab.arr[4]) == 5;

    let ca = black_box(u32::MAX);
    let cb = black_box(1u32);
    let clos_u32 = move || ca.wrapping_add(cb);
    let p_arr_i32 = (&clos_u32 as *const _) as *const [i32; 2];
    let arr_i32 = unsafe { *black_box(p_arr_i32) };
    if black_box(false) {
        clos_u32();
    }
    let clos_arr_ok = arr_i32[0] == -1 && arr_i32[1] == 1;

    let s_nn = black_box(IndirectU32 { a: 99 });
    let opt_nn: Option<NonNull<IndirectU32>> = Some(NonNull::from(&s_nn));
    let opt_ref: Option<&IndirectU32> = unsafe { transmute_copy(&opt_nn) };
    let ref_direct: &IndirectU32 = unsafe { transmute_copy(&opt_nn) };
    let opt_none: Option<NonNull<u32>> = black_box(None);
    let null_i32: *const i32 = unsafe { transmute_copy(&opt_none) };

    let x_max: u32 = black_box(u32::MAX);
    let opt_nn_u32: Option<NonNull<u32>> = Some(NonNull::from(&x_max));
    let p_i32: *const i32 = unsafe { transmute_copy(&opt_nn_u32) };
    let opt_i32_ok = unsafe { *black_box(p_i32) } == -1;

    let pair = black_box(PairU32 { x: 10, y: 32 });
    let mu = MaybeUninit::<PairU32>::uninit();
    let clos = move || {
        let p = unsafe { &*mu.as_ptr() };
        p.x + p.y
    };
    fn cast_ref_tc<'a, T>(_witness: &T, src: &'a PairU32) -> &'a T {
        unsafe { transmute_copy(&src) }
    }
    let c_ref = cast_ref_tc(&clos, &pair);
    let dyn_fn: &dyn Fn() -> u32 = c_ref;
    let clos_tc_ok = black_box(dyn_fn)() == 42;

    v1 == 77
        && v2 == 88
        && f32_bits_ok
        && sign_ok
        && arr_ok
        && clos_arr_ok
        && opt_ref.unwrap().a == 99
        && black_box(ref_direct).a == 99
        && black_box(null_i32).is_null()
        && opt_i32_ok
        && clos_tc_ok
}

#[repr(C)]
struct WithPtrU32 {
    p: *const u32,
    tag: u32,
}

#[repr(C)]
struct WithPtrI32 {
    p: *const i32,
    tag: u32,
}

#[repr(C)]
struct WithPtrU8 {
    p: *const u8,
    tag: u32,
}

#[repr(C)]
struct WithRefPair<'a> {
    r: &'a PairU32,
    tag: u32,
}

#[repr(C)]
struct WithRefTup<'a> {
    r: &'a (u32, u32),
    tag: u32,
}

#[repr(C)]
struct WithSliceU32<'a> {
    s: &'a [u32],
    tag: u32,
}

#[repr(C)]
struct WithSliceI32<'a> {
    s: &'a [i32],
    tag: u32,
}

#[repr(C)]
struct WithOptRefU32<'a> {
    r: Option<&'a u32>,
    tag: u32,
}

#[repr(C)]
struct WithOptRefI32<'a> {
    r: Option<&'a i32>,
    tag: u32,
}

#[repr(C)]
struct WithOptNn {
    p: Option<NonNull<u32>>,
    tag: u32,
}

#[repr(C)]
struct WithUsizeTag {
    a: usize,
    tag: u32,
}

#[repr(C)]
struct WithFnUpcast {
    p: *const u32,
    f: fn() -> u32,
}

#[inline(never)]
fn check_round2_nested_casts_slices_and_aliasing() -> bool {
    // 1. Nested ptr / ref / slice / Option<&T> / Option<NonNull<T>> struct transmutes & live writes.
    let u_max: u32 = black_box(u32::MAX);
    let u_other: u32 = black_box(0x8000_0001u32);
    let mut s_ptr = black_box(WithPtrU32 { p: &u_max, tag: 7 });
    let s_ptr_i: WithPtrI32 = unsafe { transmute_copy(&s_ptr) };
    let nested_ptr_rd_ok = unsafe { *black_box(s_ptr_i.p) } == -1 && s_ptr_i.tag == 7;
    let p_mut_i = black_box(&mut s_ptr as *mut WithPtrU32 as *mut WithPtrI32);
    unsafe {
        (*p_mut_i).p = (&u_other as *const u32) as *const i32;
        (*p_mut_i).tag = 99;
    }
    let nested_ptr_wr_ok = unsafe { *black_box(s_ptr.p) } == 0x8000_0001 && s_ptr.tag == 99;

    let bytes4: [u8; 4] = black_box([0x78, 0x56, 0x34, 0x12]);
    let s_pu8 = black_box(WithPtrU8 {
        p: bytes4.as_ptr(),
        tag: 3,
    });
    let s_pu32: WithPtrU32 = unsafe { transmute_copy(&s_pu8) };
    let nested_width_ok = unsafe { *black_box(s_pu32.p) } == 0x1234_5678 && s_pu32.tag == 3;

    let pair = black_box(PairU32 { x: 11, y: 22 });
    let s_rp = black_box(WithRefPair { r: &pair, tag: 4 });
    let s_rt: WithRefTup<'_> = unsafe { transmute_copy(&s_rp) };
    let nested_ref_ok = s_rt.r.0 == 11 && s_rt.r.1 == 22 && s_rt.tag == 4;

    let arr_u32: [u32; 2] = black_box([u32::MAX, 5]);
    let s_su = black_box(WithSliceU32 {
        s: &arr_u32,
        tag: 6,
    });
    let s_si: WithSliceI32<'_> = unsafe { transmute_copy(&s_su) };
    let nested_slice_ok = s_si.s.len() == 2 && s_si.s[0] == -1 && s_si.s[1] == 5 && s_si.tag == 6;

    let s_oru = black_box(WithOptRefU32 {
        r: Some(&u_max),
        tag: 8,
    });
    let s_ori: WithOptRefI32<'_> = unsafe { transmute_copy(&s_oru) };
    let nested_opt_ref_ok = *s_ori.r.unwrap() == -1 && s_ori.tag == 8;

    let mut s_onn = black_box(WithOptNn {
        p: Some(NonNull::from(&u_max)),
        tag: 12,
    });
    let s_usz: WithUsizeTag = unsafe { transmute_copy(&s_onn) };
    let expected_addr = (&u_max as *const u32) as usize;
    let s_onn_back: WithOptNn = unsafe { transmute_copy(&s_usz) };
    let nested_opt_nn_ok = s_usz.a == expected_addr
        && s_usz.tag == 12
        && unsafe { *s_onn_back.p.unwrap().as_ptr() } == u32::MAX
        && s_onn_back.tag == 12;
    let p_mut_usz = black_box(&mut s_onn as *mut WithOptNn as *mut WithUsizeTag);
    unsafe {
        (*p_mut_usz).a = 0;
        (*p_mut_usz).tag = 13;
    }
    let nested_opt_nn_wr_ok = s_onn.p.is_none() && s_onn.tag == 13;

    // 2. Equal-size indirect slice casts.
    let pairs_u = black_box([PairU32 { x: u32::MAX, y: 2 }, PairU32 { x: 3, y: u32::MAX }]);
    let sl_pu: *const [PairU32] = &pairs_u[..];
    let sl_pi = unsafe { &*(black_box(sl_pu) as *const [PairI32]) };
    let sl_tup = unsafe { &*(black_box(sl_pu) as *const [(u32, u32)]) };
    let pairs_f = black_box([PairF32 { x: 1.0, y: -2.0 }, PairF32 { x: 0.5, y: 4.0 }]);
    let sl_pf: *const [PairF32] = &pairs_f[..];
    let sl_pf_u = unsafe { &*(black_box(sl_pf) as *const [PairU32]) };
    let opt_nns = black_box([Some(NonNull::from(&u_max)), None]);
    let sl_onn: *const [Option<NonNull<u32>>] = &opt_nns[..];
    let sl_usz = unsafe { &*(black_box(sl_onn) as *const [usize]) };
    let slice_ind_ok = sl_pi.len() == 2
        && sl_pi[0].x == -1
        && sl_pi[1].y == -1
        && sl_tup.len() == 2
        && sl_tup[0].0 == u32::MAX
        && sl_tup[1].0 == 3
        && sl_pf_u.len() == 2
        && sl_pf_u[0].x == 0x3f80_0000
        && sl_pf_u[1].y == 0x4080_0000
        && sl_usz.len() == 2
        && sl_usz[0] == expected_addr
        && sl_usz[1] == 0;

    // 3. Upcasting PtrToPtr (`*const *const u32 -> *const WithFnUpcast`) with indirect fn call.
    let up = black_box(WithFnUpcast { p: &u_max, f: fn_b });
    let p_prefix = black_box((&up as *const WithFnUpcast) as *const *const u32);
    let p_up = black_box(p_prefix as *const WithFnUpcast);
    let upcast_fn_ok = unsafe { ((*p_up).f)() } == 20 && unsafe { *((*p_up).p) } == u32::MAX;

    // 4. `isize -> *const u32`, `[u8; 4] -> *const u32`, `[usize; 1] -> [*const u32; 1]` transmutes.
    let local_v = black_box(0x55aa_1234u32);
    let addr_u = black_box((&local_v as *const u32) as usize);
    let addr_i = black_box(addr_u as isize);
    let p_from_i: *const u32 = unsafe { transmute(addr_i) };
    let addr_bytes: [u8; 4] = black_box(addr_u.to_le_bytes());
    let p_from_bytes: *const u32 = unsafe { transmute(addr_bytes) };
    let p_arr: [*const u32; 1] = unsafe { transmute(black_box([addr_u])) };
    let int_to_raw_ok = unsafe { *black_box(p_from_i) } == 0x55aa_1234
        && unsafe { *black_box(p_from_bytes) } == 0x55aa_1234
        && unsafe { *black_box(p_arr[0]) } == 0x55aa_1234;

    // 5. `alloc` and `alloc_zeroed` bool byte-backing aliasing back to `*const u8`.
    let layout = Layout::from_size_align(4, 1).unwrap();
    let hz = unsafe { alloc_zeroed(layout) };
    let hzb = black_box(hz) as *mut bool;
    unsafe {
        hzb.add(1).write(true);
    }
    let zeroed_bool_alias_ok = unsafe { *hz.add(1) } == 1 && unsafe { *hzb.add(1) };
    unsafe { dealloc(hz, layout) };

    // 6. Live `&mut *po` writes through `*mut usize as *mut Option<NonNull<u32>>` (dev + release).
    let mut raw_slot: usize = black_box(0);
    let po = black_box(&mut raw_slot as *mut usize as *mut Option<NonNull<u32>>);
    let r_opt: &mut Option<NonNull<u32>> = unsafe { &mut *po };
    *r_opt = Some(NonNull::from(&local_v));
    let mut_opt_some_ok = black_box(raw_slot) == addr_u;
    *r_opt = None;
    let mut_opt_none_ok = black_box(raw_slot) == 0;

    // 7. `Option<NonNull<u32>> <-> f32` round-trip (Some + None + -0.0f32).
    let opt_some: Option<NonNull<u32>> = black_box(Some(NonNull::from(&local_v)));
    let f_some: f32 = unsafe { transmute_copy(&opt_some) };
    let opt_back: Option<NonNull<u32>> = unsafe { transmute_copy(&f_some) };
    let opt_none_f: Option<NonNull<u32>> = black_box(None);
    let f_none: f32 = unsafe { transmute_copy(&opt_none_f) };
    let opt_none_back: Option<NonNull<u32>> = unsafe { transmute_copy(&f_none) };
    let opt_f32_ok = unsafe { *opt_back.unwrap().as_ptr() } == 0x55aa_1234
        && f_none.to_bits() == 0
        && opt_none_back.is_none();

    // 8. Overlapping `copy` across `byte_sign` / `bool` views over the same buffer + scaled TA bool.
    let mut bs: [u8; 4] = black_box([1, 2, 3, 4]);
    let s_i8 = bs.as_ptr() as *const i8;
    let d_i8 = unsafe { (bs.as_mut_ptr() as *mut i8).add(1) };
    unsafe {
        core::ptr::copy(black_box(s_i8), black_box(d_i8), 3);
    }
    let mut word: u32 = black_box(0x0001_0001);
    let p_word_u8 = (&mut word as *mut u32) as *mut u8;
    let p_word_bool = black_box(p_word_u8) as *mut bool;
    let scaled_b0 = unsafe { *p_word_bool };
    let scaled_b1_before = unsafe { *p_word_bool.add(1) };
    unsafe {
        p_word_bool.add(1).write(true);
    }
    let overlap_and_scaled_ok =
        bs == [1, 1, 2, 3] && scaled_b0 && !scaled_b1_before && black_box(word) == 0x0001_0101;

    nested_ptr_rd_ok
        && nested_ptr_wr_ok
        && nested_width_ok
        && nested_ref_ok
        && nested_slice_ok
        && nested_opt_ref_ok
        && nested_opt_nn_ok
        && nested_opt_nn_wr_ok
        && slice_ind_ok
        && upcast_fn_ok
        && int_to_raw_ok
        && zeroed_bool_alias_ok
        && mut_opt_some_ok
        && mut_opt_none_ok
        && opt_f32_ok
        && overlap_and_scaled_ok
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    print_bool(fn_ptr_tc_matches_addr(fn_a) && fn_ptr_tc_matches_addr(fn_b));
    print_u32(fn_ptr_roundtrip_both(fn_a));
    print_u32(fn_ptr_roundtrip_both(fn_b));

    let x = black_box(123u32);
    print_bool(raw_and_ref_tc_match_addr(&x));
    print_bool(check_signedness_and_bool_tc());

    let sig = Sig {
        inner: Rc::new(RefCell::new(40)),
        generation: 2,
    };
    let a = sig();
    *sig.inner.borrow_mut() = 100;
    let b = sig();
    print_u32(a * 1000 + b);

    *sig.inner.borrow_mut() = 200;
    let c = call_dyn(&*sig);
    *sig.inner.borrow_mut() = 300;
    let d = call_dyn(&*sig);
    print_u32(c * 1000 + d);

    let small = black_box(SmallSig(37));
    print_u32(small() * 100 + call_dyn(&*small));

    print_u32(check_fast_dev_and_unsize_fn_calls());
    print_bool(check_pod_view_unwrap_overlap_and_proto());
    print_bool(check_indirect_field_and_pointer_transmute_copy());
    print_bool(check_round2_nested_casts_slices_and_aliasing());
}
