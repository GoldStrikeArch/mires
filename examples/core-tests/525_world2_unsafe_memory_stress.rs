//! Comprehensive World-2 / unsafe-Rust memory stress test covering real-world
//! unsafe idioms out of the box (zero manual flags):
//! 1. Buffer takeover across compatible element types (`Vec<PointA>` -> `Vec<PointB>`, `Vec<u32>` -> `Vec<f32>`).
//! 2. Word/float buffer reinterpretation (`u32`/`f32`, `u64`/`f64`, slices & raw alloc).
//! 3. Emptied storage reuse across compatible / disjoint types (`Vec<u64>` -> `Vec<i64>`, raw slab reuse).
//! 4. Pointer-containing byte copies (`Box`, `String`, deterministic drop tracking).
//! 5. `container_of` / nested-field pointer recovery via `core::mem::offset_of!` + `byte_sub`.
//! 6. Low-bit pointer tagging & `ptr::mask` / `map_addr` / `with_exposed_provenance`.
//! 7. Over-aligned allocations (`align = 32, 64, 128`) with read/write/realloc/dealloc.
//! 8. `ThinBox`-style header + payload single-block packing via `Layout::extend`.
//! 9. `bumpalo`-style heterogeneous bump arena (upward & downward carving).
//! 10. `Rc<str>::from_raw` & `Arc<str>::from_raw` round-trip.
//! 11. `smallvec`-style inline-vs-heap union with spill, growth, and drop safety.

#![no_std]
#![no_main]
#![feature(ptr_mask)]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::alloc::{alloc, alloc_zeroed, dealloc, realloc, Layout};
use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::hint::black_box;
use core::mem::{self, offset_of, ManuallyDrop, MaybeUninit};
use core::ptr;
use core::slice;

// ---------------------------------------------------------------------------
// 1. Buffer takeover across compatible element types
// ---------------------------------------------------------------------------
#[repr(C)]
struct PointA {
    x: i32,
    y: i32,
}

#[repr(C)]
struct PointB {
    u: i32,
    v: i32,
}

#[inline(never)]
fn test_vec_buffer_takeover() {
    print_str("1:vec_takeover");
    let mut va = Vec::with_capacity(6);
    va.push(PointA { x: 10, y: 20 });
    va.push(PointA { x: 30, y: 40 });
    va.push(PointA { x: 50, y: 60 });
    let mut va = ManuallyDrop::new(va);
    let ptr = va.as_mut_ptr() as *mut PointB;
    let len = va.len();
    let cap = va.capacity();
    let mut vb: Vec<PointB> = unsafe { Vec::from_raw_parts(ptr, len, cap) };
    vb.push(PointB { u: 70, v: 80 });
    let sum: i32 = vb.iter().map(|p| p.u * 3 + p.v).sum();
    print_i32(sum);
    print_usize(vb.len());
    drop(vb);

    let mut vu: Vec<u32> = Vec::with_capacity(4);
    vu.push(1.5f32.to_bits());
    vu.push(2.5f32.to_bits());
    let mut vu = ManuallyDrop::new(vu);
    let mut vf: Vec<f32> =
        unsafe { Vec::from_raw_parts(vu.as_mut_ptr() as *mut f32, vu.len(), vu.capacity()) };
    vf.push(3.0f32);
    print_f64((vf[0] + vf[1] + vf[2]) as f64);
    drop(vf);
}

// ---------------------------------------------------------------------------
// 2. Word/float buffer reinterpretation (`u32`/`f32`, `u64`/`f64`)
// ---------------------------------------------------------------------------
#[inline(never)]
fn test_word_float_reinterpret() {
    print_str("2:word_float");
    // 2a. Vec<u32> -> &[f32] via raw pointer slice reinterpretation.
    let v_u32: Vec<u32> = vec![
        1.5f32.to_bits(),
        (-2.25f32).to_bits(),
        3.75f32.to_bits(),
        0.5f32.to_bits(),
    ];
    let f32_slice: &[f32] =
        unsafe { slice::from_raw_parts(black_box(v_u32.as_ptr()) as *const f32, v_u32.len()) };
    let sum_f32 = f32_slice[0] + f32_slice[1] + f32_slice[2] + f32_slice[3];
    print_f64(sum_f32 as f64);

    // 2b. Mutable word/float reinterpretation (`Vec<u32>` mutated via `*mut f32`).
    let mut mut_words: Vec<u32> = vec![0u32; 4];
    unsafe {
        let fp = black_box(mut_words.as_mut_ptr()) as *mut f32;
        *fp.add(0) = 1.5;
        *fp.add(1) = -3.25;
        *fp.add(2) = 4.75;
        *fp.add(3) = 2.0;
    }
    let msum = f32::from_bits(mut_words[0])
        + f32::from_bits(mut_words[1])
        + f32::from_bits(mut_words[2])
        + f32::from_bits(mut_words[3]);
    print_f64(msum as f64);

    // 2c. Vec<f64> -> &[u64] via raw pointer slice reinterpretation.
    let v_f64: Vec<f64> = vec![1.0f64, -2.5f64];
    let u64_slice: &[u64] =
        unsafe { slice::from_raw_parts(black_box(v_f64.as_ptr()) as *const u64, v_f64.len()) };
    print_bool(u64_slice[0] == 1.0f64.to_bits() && u64_slice[1] == (-2.5f64).to_bits());

    // 2d. Raw alloc_zeroed (64B) written as u32, read back as f32 and cross-width u64.
    let layout = Layout::from_size_align(64, 8).unwrap();
    unsafe {
        let raw = alloc_zeroed(layout);
        let p_u32 = raw as *mut u32;
        *p_u32.add(0) = 4.25f32.to_bits();
        *p_u32.add(1) = 1.75f32.to_bits();
        let p_f32 = black_box(raw) as *const f32;
        print_f64((*p_f32.add(0) + *p_f32.add(1)) as f64);

        let p_f64 = black_box(raw.add(16)) as *mut f64;
        *p_f64 = -12.5f64;
        let p_u64 = black_box(raw.add(16)) as *const u64;
        print_bool(*p_u64 == (-12.5f64).to_bits());

        *p_u32.add(8) = 0x1122_3344;
        *p_u32.add(9) = 0x5566_7788;
        let pair_u64 = *(black_box(raw.add(32)) as *const u64);
        print_bool(pair_u64 == 0x5566_7788_1122_3344u64);
        dealloc(raw, layout);
    }

    // 2e. Raw unzeroed alloc written as u32, read as f32.
    let layout2 = Layout::from_size_align(16, 4).unwrap();
    unsafe {
        let raw = alloc(layout2);
        let p_u32 = raw as *mut u32;
        *p_u32.add(0) = 2.5f32.to_bits();
        *p_u32.add(1) = 5.5f32.to_bits();
        let p_f32 = black_box(raw) as *const f32;
        print_f64((*p_f32.add(0) + *p_f32.add(1)) as f64);
        dealloc(raw, layout2);
    }
}

// ---------------------------------------------------------------------------
// 3. Emptied storage reuse across different types
// ---------------------------------------------------------------------------
#[repr(C)]
struct ReuseA {
    a: u64,
    b: u32,
}

#[repr(C)]
struct ReuseB {
    x: u32,
    y: u32,
    z: u32,
    w: u32,
}

#[inline(never)]
fn test_emptied_storage_reuse() {
    print_str("3:storage_reuse");
    // 3a. Cleared Vec<u64> buffer reused as Vec<i64>.
    let mut v1: Vec<u64> = Vec::with_capacity(4);
    v1.push(10);
    v1.push(20);
    v1.clear();
    let mut v1 = ManuallyDrop::new(v1);
    let mut v2: Vec<i64> =
        unsafe { Vec::from_raw_parts(v1.as_mut_ptr() as *mut i64, 0, v1.capacity()) };
    v2.push(-5);
    v2.push(42);
    print_i64(v2[0] + v2[1]);
    drop(v2);

    // 3b. Raw alloc block storing ReuseA then carving ReuseB & u32 into unused slab space.
    let layout = Layout::from_size_align(48, 8).unwrap();
    unsafe {
        let raw = alloc(layout);
        let pa = raw as *mut ReuseA;
        pa.write(ReuseA {
            a: 0x0102_0304_0506_0708,
            b: 99,
        });
        let got_a = pa.read();
        print_u64(got_a.a);
        print_u32(got_a.b);

        let pb_hi = raw.add(16) as *mut ReuseB;
        pb_hi.write(ReuseB {
            x: 1,
            y: 2,
            z: 3,
            w: 4,
        });
        let got_b = pb_hi.read();
        print_u32(got_b.x + got_b.y + got_b.z + got_b.w);

        let pu_tail = black_box(raw.add(32)) as *mut u32;
        *pu_tail.add(0) = 111;
        *pu_tail.add(1) = 222;
        print_u32(*pu_tail.add(0) + *pu_tail.add(1));

        dealloc(raw, layout);
    }
}

// ---------------------------------------------------------------------------
// 4. Pointer-containing byte copies (`Box`, `String`, deterministic drop)
// ---------------------------------------------------------------------------
struct DropToken<'a> {
    id: u32,
    log: &'a Cell<u32>,
}

impl Drop for DropToken<'_> {
    fn drop(&mut self) {
        self.log.set(self.log.get() + self.id);
    }
}

struct WithHeap<'a> {
    b: Box<u32>,
    s: String,
    tag: u32,
    _tok: DropToken<'a>,
}

#[inline(never)]
fn test_pointer_containing_byte_copy() {
    print_str("4:ptr_byte_copy");
    let drops = Cell::new(0u32);
    let src = ManuallyDrop::new(WithHeap {
        b: Box::new(42),
        s: String::from("world2-opaque"),
        tag: 777,
        _tok: DropToken {
            id: 100,
            log: &drops,
        },
    });
    let size = mem::size_of::<WithHeap>();
    let align = mem::align_of::<WithHeap>();
    let layout = Layout::from_size_align(size, align).unwrap();

    unsafe {
        let raw1 = alloc(layout);
        let raw2 = alloc(layout);
        ptr::copy_nonoverlapping((&*src) as *const WithHeap as *const u8, raw1, size);
        ptr::copy_nonoverlapping(raw1, raw2, size);

        let mut dst = MaybeUninit::<WithHeap>::uninit();
        ptr::copy_nonoverlapping(raw2, dst.as_mut_ptr() as *mut u8, size);
        let recovered = dst.assume_init();

        print_u32(*recovered.b);
        print_str(&recovered.s);
        print_u32(recovered.tag);
        print_u32(drops.get());

        drop(recovered);
        print_u32(drops.get());

        dealloc(raw1, layout);
        dealloc(raw2, layout);
    }
}

// ---------------------------------------------------------------------------
// 5. `container_of` / nested-field pointer recovery via `offset_of!` + `byte_sub`
// ---------------------------------------------------------------------------
#[repr(C)]
struct FieldHost {
    head: u64,
    leaf: u32,
}

#[repr(C)]
struct NonPodContainer {
    head: u32,
    label: &'static str,
    tail: u32,
}

#[repr(C)]
struct Inner {
    pad: u16,
    leaf: u32,
    tail: u64,
}

#[repr(C)]
struct Outer {
    header: u64,
    inner: Inner,
    label: &'static str,
}

#[inline(never)]
unsafe fn recover_outer<'a>(leaf_ptr: *const u32) -> &'a Outer {
    unsafe {
        let inner_ptr = leaf_ptr.byte_sub(offset_of!(Inner, leaf)) as *const Inner;
        &*(inner_ptr.byte_sub(offset_of!(Outer, inner)) as *const Outer)
    }
}

#[inline(never)]
unsafe fn recover_outer_mut<'a>(leaf_ptr: *mut u32) -> &'a mut Outer {
    unsafe {
        let inner_ptr = leaf_ptr.byte_sub(offset_of!(Inner, leaf)) as *mut Inner;
        &mut *(inner_ptr.byte_sub(offset_of!(Outer, inner)) as *mut Outer)
    }
}

#[inline(never)]
fn test_container_of() {
    print_str("5:container_of");
    // 5a. 1-level direct container_of (`*const u32` -> `byte_sub` -> `*const FieldHost`).
    let host = FieldHost { head: 77, leaf: 88 };
    let host_rec = unsafe {
        &*(black_box(&host.leaf as *const u32).byte_sub(offset_of!(FieldHost, leaf))
            as *const FieldHost)
    };
    print_u64(host_rec.head + host_rec.leaf as u64);

    // 5b. 1-level non-POD container_of via `*const u8`.
    let np = NonPodContainer {
        head: 51,
        label: "non-pod",
        tail: 9,
    };
    let np_rec = unsafe {
        let p = (&np.tail as *const u32) as *const u8;
        &*(black_box(p).sub(offset_of!(NonPodContainer, tail)) as *const NonPodContainer)
    };
    print_u32(np_rec.head);
    print_str(np_rec.label);

    // 5c. Nested stack Outer -> Inner -> leaf recovery + mutation.
    let mut stack_outer = Outer {
        header: 11,
        inner: Inner {
            pad: 2,
            leaf: 333,
            tail: 4444,
        },
        label: "stack-outer",
    };
    unsafe {
        let leaf_ref: *mut u32 = &mut stack_outer.inner.leaf;
        let rec = recover_outer_mut(black_box(leaf_ref));
        rec.header += 100;
        print_u64(rec.header);
        print_u64(rec.inner.tail);
        print_str(rec.label);
    }

    // 5d. Nested heap Box<Outer> -> Inner -> leaf recovery.
    let boxed = Box::new(Outer {
        header: 22,
        inner: Inner {
            pad: 3,
            leaf: 555,
            tail: 6666,
        },
        label: "box-outer",
    });
    unsafe {
        let leaf_ref: *const u32 = &boxed.inner.leaf;
        let rec = recover_outer(black_box(leaf_ref));
        print_u64(rec.header);
        print_u32(rec.inner.leaf);
        print_str(rec.label);
    }
    drop(boxed);
}

// ---------------------------------------------------------------------------
// 6. Pointer tagging & `ptr::mask` / `map_addr` / `with_exposed_provenance`
// ---------------------------------------------------------------------------
#[repr(align(16))]
struct Aligned16 {
    a: u32,
    b: u32,
    c: u64,
}

#[inline(never)]
fn test_ptr_tagging_and_mask() {
    print_str("6:ptr_mask");
    // 6a. 16-byte aligned Box with ptr::map_addr + ptr::mask.
    let b = Box::new(Aligned16 {
        a: 10,
        b: 20,
        c: 300,
    });
    let raw = Box::into_raw(b);
    print_bool((raw as usize) & 0xF == 0);
    let tagged = black_box(raw).map_addr(|a| a | 0x5);
    print_usize((tagged as usize) & 0xF);
    let untagged = black_box(tagged).mask(!0xFusize);
    unsafe {
        (*untagged).a += 7;
        (*untagged).c += 99;
        let b2 = Box::from_raw(untagged);
        print_u32(b2.a + b2.b);
        print_u64(b2.c);
    }

    // 6b. Raw alloc 16B-aligned with exposed provenance + mask.
    let layout = Layout::from_size_align(32, 16).unwrap();
    unsafe {
        let p = alloc(layout) as *mut u32;
        *p.add(0) = 1234;
        *p.add(1) = 5678;
        let exposed = p.expose_provenance() | 0xA;
        let restored = ptr::with_exposed_provenance_mut::<u32>(black_box(exposed)).mask(!0xFusize);
        print_u32(*restored.add(0) + *restored.add(1));
        dealloc(restored as *mut u8, layout);
    }
}

// ---------------------------------------------------------------------------
// 7. Over-aligned allocations (`align = 32, 64, 128`) + realloc + dealloc
// ---------------------------------------------------------------------------
#[inline(never)]
fn test_over_aligned_allocs() {
    print_str("7:over_align");
    for &align in &[32usize, 64usize, 128usize] {
        let layout = Layout::from_size_align(64, align).unwrap();
        unsafe {
            let p = alloc(layout);
            let addr = p as usize;
            print_bool(addr != 0 && addr % align == 0);
            let words = p as *mut u32;
            for i in 0..16 {
                *words.add(i) = (align as u32) + (i as u32);
            }
            let p2 = realloc(p, layout, 128);
            let addr2 = p2 as usize;
            print_bool(addr2 != 0 && addr2 % align == 0);
            let words2 = p2 as *mut u32;
            let mut sum = 0u32;
            for i in 0..16 {
                sum += *words2.add(i);
            }
            *words2.add(31) = 9001;
            print_u32(sum + *words2.add(31));
            let new_layout = Layout::from_size_align(128, align).unwrap();
            dealloc(p2, new_layout);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. `ThinBox`-style header + payload single-block packing via `Layout::extend`
// ---------------------------------------------------------------------------
#[repr(C)]
struct ThinHeader {
    magic: u32,
    len: u32,
}

#[repr(C)]
struct ThinPayload {
    val: u64,
    extra: u32,
}

#[inline(never)]
fn test_thin_box_packing() {
    print_str("8:thin_box");
    // 8a. Header (8B) + trailing [u8; 11].
    unsafe {
        let (layout, payload_off) = Layout::new::<ThinHeader>()
            .extend(Layout::array::<u8>(11).unwrap())
            .unwrap();
        let layout = layout.pad_to_align();
        let raw = alloc(layout);
        let hdr = raw as *mut ThinHeader;
        hdr.write(ThinHeader {
            magic: 0xCAFE,
            len: 11,
        });
        let payload = raw.add(payload_off);
        let msg = b"hello-thin!";
        ptr::copy_nonoverlapping(msg.as_ptr(), payload, msg.len());
        print_u32((*hdr).magic);
        print_u32((*hdr).len);
        let bytes = slice::from_raw_parts(payload, (*hdr).len as usize);
        print_str(core::str::from_utf8(bytes).unwrap());
        dealloc(raw, layout);
    }

    // 8b. Header (8B) + aligned mixed-width struct payload (`u64` + `u32`, 16B).
    unsafe {
        let (layout, payload_off) = Layout::new::<ThinHeader>()
            .extend(Layout::new::<ThinPayload>())
            .unwrap();
        let layout = layout.pad_to_align();
        let raw = alloc(layout);
        (raw as *mut ThinHeader).write(ThinHeader { magic: 11, len: 22 });
        (raw.add(payload_off) as *mut ThinPayload).write(ThinPayload {
            val: 0x0123_4567_89AB_CDEF,
            extra: 99,
        });
        (*(raw as *mut ThinHeader)).magic = 4242;
        print_u32((*(raw as *const ThinHeader)).magic);
        print_u64((*(raw.add(payload_off) as *const ThinPayload)).val);
        print_u32((*(raw.add(payload_off) as *const ThinPayload)).extra);
        dealloc(raw, layout);
    }
}

// ---------------------------------------------------------------------------
// 9. `bumpalo`-style heterogeneous bump arena (upward & downward carving)
// ---------------------------------------------------------------------------
struct BumpSlab {
    base: *mut u8,
    cursor: usize,
    cap: usize,
    layout: Layout,
}

impl BumpSlab {
    fn new(cap: usize) -> Self {
        let layout = Layout::from_size_align(cap, 16).unwrap();
        let base = unsafe { alloc(layout) };
        Self {
            base,
            cursor: 0,
            cap,
            layout,
        }
    }

    fn alloc_val<T>(&mut self, val: T) -> *mut T {
        let align = mem::align_of::<T>();
        let size = mem::size_of::<T>();
        let aligned = (self.cursor + align - 1) & !(align - 1);
        assert!(aligned + size <= self.cap);
        self.cursor = aligned + size;
        unsafe {
            let p = self.base.add(aligned) as *mut T;
            p.write(val);
            p
        }
    }
}

impl Drop for BumpSlab {
    fn drop(&mut self) {
        unsafe { dealloc(self.base, self.layout) };
    }
}

struct DownwardBump {
    base: *mut u8,
    cursor: usize,
    layout: Layout,
}

impl DownwardBump {
    fn new(cap: usize) -> Self {
        let layout = Layout::from_size_align(cap, 16).unwrap();
        let base = unsafe { alloc(layout) };
        Self {
            base,
            cursor: cap,
            layout,
        }
    }

    fn alloc_val<T>(&mut self, val: T) -> *mut T {
        let align = mem::align_of::<T>();
        let size = mem::size_of::<T>();
        let next = (self.cursor - size) & !(align - 1);
        self.cursor = next;
        unsafe {
            let p = self.base.add(next) as *mut T;
            p.write(val);
            p
        }
    }
}

impl Drop for DownwardBump {
    fn drop(&mut self) {
        unsafe { dealloc(self.base, self.layout) };
    }
}

#[inline(never)]
fn test_bump_arena() {
    print_str("9:bump_arena");
    // 9a. Upward bump carving u8, u32, u64, [u32; 4], String.
    {
        let mut arena = BumpSlab::new(256);
        let p_u8 = arena.alloc_val(0xABu8);
        let p_u32 = arena.alloc_val(0x1122_3344u32);
        let p_u64 = arena.alloc_val(0x0102_0304_0506_0708u64);
        let p_arr = arena.alloc_val([10u32, 20, 30, 40]);
        let p_str = arena.alloc_val(String::from("arena-up"));
        unsafe {
            print_u32(*p_u8 as u32);
            print_u32(*p_u32);
            print_u64(*p_u64);
            print_u32((*p_arr)[0] + (*p_arr)[1] + (*p_arr)[2] + (*p_arr)[3]);
            print_str(&*p_str);
            ptr::drop_in_place(p_str);
        }
    }

    // 9b. Downward bump (real `bumpalo` growth direction).
    {
        let mut arena = DownwardBump::new(256);
        let p_u8 = arena.alloc_val(0xCDu8);
        let p_u32 = arena.alloc_val(777u32);
        let p_u64 = arena.alloc_val(999_888_777_666u64);
        let p_arr = arena.alloc_val([1u32, 2, 3, 4]);
        unsafe {
            print_u32(*p_u8 as u32);
            print_u32(*p_u32);
            print_u64(*p_u64);
            print_u32((*p_arr)[0] + (*p_arr)[3]);
        }
    }
}

// ---------------------------------------------------------------------------
// 10. `Rc<str>::from_raw` / `Arc<str>::from_raw` round-trip
// ---------------------------------------------------------------------------
#[inline(never)]
fn test_rc_arc_str_from_raw() {
    print_str("10:rc_arc_str");
    let r: Rc<str> = Rc::from(black_box("rc-raw-café"));
    let r_clone = Rc::clone(&r);
    let raw_r: *const str = Rc::into_raw(r);
    let r_back: Rc<str> = unsafe { Rc::from_raw(black_box(raw_r)) };
    print_str(&r_back);
    print_usize(Rc::strong_count(&r_back));
    drop(r_clone);
    print_usize(Rc::strong_count(&r_back));
    drop(r_back);

    let r_empty: Rc<str> = Rc::from(black_box(""));
    let raw_re = Rc::into_raw(r_empty);
    let re_back = unsafe { Rc::from_raw(black_box(raw_re)) };
    print_usize(re_back.len());
    drop(re_back);

    let a: Arc<str> = Arc::from(black_box("arc-raw-hello"));
    let a_clone = Arc::clone(&a);
    let raw_a: *const str = Arc::into_raw(a);
    let a_back: Arc<str> = unsafe { Arc::from_raw(black_box(raw_a)) };
    print_str(&a_back);
    print_usize(Arc::strong_count(&a_back));
    drop(a_clone);
    print_usize(Arc::strong_count(&a_back));
    drop(a_back);
}

// ---------------------------------------------------------------------------
// 11. `smallvec`-style inline-vs-heap union with spill and drop safety
// ---------------------------------------------------------------------------
union SmallData<T> {
    inline: ManuallyDrop<[MaybeUninit<T>; 4]>,
    heap: (*mut T, usize),
}

struct MiniSmallVec<T> {
    len: usize,
    cap: usize,
    data: SmallData<T>,
}

impl<T> MiniSmallVec<T> {
    fn new() -> Self {
        Self {
            len: 0,
            cap: 4,
            data: SmallData {
                inline: ManuallyDrop::new([const { MaybeUninit::uninit() }; 4]),
            },
        }
    }

    fn spilled(&self) -> bool {
        self.cap > 4
    }

    fn as_ptr(&self) -> *const T {
        unsafe {
            if self.spilled() {
                self.data.heap.0
            } else {
                (&*self.data.inline).as_ptr() as *const T
            }
        }
    }

    fn as_mut_ptr(&mut self) -> *mut T {
        unsafe {
            if self.spilled() {
                self.data.heap.0
            } else {
                (&mut *self.data.inline).as_mut_ptr() as *mut T
            }
        }
    }

    fn push(&mut self, val: T) {
        if self.len == self.cap {
            let new_cap = self.cap * 2;
            let new_layout = Layout::array::<T>(new_cap).unwrap();
            unsafe {
                let new_ptr = alloc(new_layout) as *mut T;
                ptr::copy_nonoverlapping(self.as_ptr(), new_ptr, self.len);
                if self.spilled() {
                    let old_layout = Layout::array::<T>(self.cap).unwrap();
                    dealloc(self.data.heap.0 as *mut u8, old_layout);
                }
                self.data.heap = (new_ptr, new_cap);
                self.cap = new_cap;
            }
        }
        unsafe {
            self.as_mut_ptr().add(self.len).write(val);
        }
        self.len += 1;
    }

    fn as_slice(&self) -> &[T] {
        unsafe { slice::from_raw_parts(self.as_ptr(), self.len) }
    }
}

impl<T> Drop for MiniSmallVec<T> {
    fn drop(&mut self) {
        unsafe {
            let ptr = self.as_mut_ptr();
            for i in 0..self.len {
                ptr::drop_in_place(ptr.add(i));
            }
            if self.spilled() {
                let layout = Layout::array::<T>(self.cap).unwrap();
                dealloc(self.data.heap.0 as *mut u8, layout);
            }
        }
    }
}

struct TrackedItem<'a> {
    label: String,
    _tok: DropToken<'a>,
}

#[inline(never)]
fn test_smallvec_union() {
    print_str("11:smallvec");
    let drops = Cell::new(0u32);
    {
        let mut sv: MiniSmallVec<TrackedItem<'_>> = MiniSmallVec::new();
        sv.push(TrackedItem {
            label: String::from("a"),
            _tok: DropToken { id: 1, log: &drops },
        });
        sv.push(TrackedItem {
            label: String::from("b"),
            _tok: DropToken { id: 2, log: &drops },
        });
        print_bool(!sv.spilled());
        print_str(&sv.as_slice()[0].label);
        print_str(&sv.as_slice()[1].label);
    }
    print_u32(drops.get());

    {
        let mut sv: MiniSmallVec<TrackedItem<'_>> = MiniSmallVec::new();
        for i in 0..9u32 {
            let mut s = String::from("item");
            s.push((b'0' + (i as u8)) as char);
            sv.push(TrackedItem {
                label: s,
                _tok: DropToken {
                    id: 10 + i,
                    log: &drops,
                },
            });
        }
        print_bool(sv.spilled());
        print_usize(sv.len);
        print_str(&sv.as_slice()[0].label);
        print_str(&sv.as_slice()[4].label);
        print_str(&sv.as_slice()[8].label);
    }
    // drops = (1+2) + sum(10..19) = 3 + 126 = 129
    print_u32(drops.get());
}

// ---------------------------------------------------------------------------
// 12. Unlocked World-2 / multi-region / container_of regressions
// ---------------------------------------------------------------------------
#[repr(C)]
struct PodPairU32 {
    head: u32,
    leaf: u32,
}

#[repr(C)]
struct NonPodSameHead {
    head: u32,
    label: &'static str,
    tail: u32,
}

#[repr(C, align(16))]
struct BumpFooter {
    prev: usize,
    data: usize,
    size: usize,
    tag: u64,
}

#[inline(never)]
fn test_world2_unlocked_regressions() {
    print_str("12:unlocked");
    unsafe {
        // 12a. Raw alloc u32 pair -> u64 scalar reinterpretation (initialized bytes).
        let l16 = Layout::from_size_align(16, 8).unwrap();
        let raw = alloc(l16);
        let w32 = raw as *mut u32;
        *w32.add(0) = 0x89AB_CDEF;
        *w32.add(1) = 0x0123_4567;
        let q64 = *(raw as *const u64);
        print_u64(q64);
        dealloc(raw, l16);

        // 12b. ThinBox u32 header + u64 payload in a single raw alloc block.
        let l_tb = Layout::from_size_align(16, 8).unwrap();
        let tb = alloc(l_tb);
        *(tb as *mut u32) = 123;
        *(tb.add(8) as *mut u64) = 0x0123_4567_89AB_CDEF;
        print_u32(*(tb as *const u32));
        print_u64(*(tb.add(8) as *const u64));
        dealloc(tb, l_tb);

        // 12c. Bumpalo-style ChunkFooter at aligned non-multiple offset (464 % 32 == 16).
        let l_bump = Layout::from_size_align(496, 16).unwrap();
        let slab = alloc(l_bump);
        let footer = slab.add(464) as *mut BumpFooter;
        footer.write(BumpFooter {
            prev: 7,
            data: 11,
            size: 496,
            tag: 999_001,
        });
        print_usize((*footer).size);
        print_u64((*footer).tag);
        dealloc(slab, l_bump);

        // 12d. container_of on PodPairU32 and NonPodSameHead where field 0 shares type u32.
        let pp = PodPairU32 { head: 41, leaf: 82 };
        let pp_leaf: *const u32 = &pp.leaf;
        let pp_rec =
            &*(black_box(pp_leaf).byte_sub(offset_of!(PodPairU32, leaf)) as *const PodPairU32);
        print_u32(pp_rec.head + pp_rec.leaf);

        let np = NonPodSameHead {
            head: 17,
            label: "same-head-u32",
            tail: 34,
        };
        let np_tail: *const u32 = &np.tail;
        let np_rec = &*(black_box(np_tail).byte_sub(offset_of!(NonPodSameHead, tail))
            as *const NonPodSameHead);
        print_u32(np_rec.head + np_rec.tail);
        print_str(np_rec.label);
    }
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    test_vec_buffer_takeover();
    test_word_float_reinterpret();
    test_emptied_storage_reuse();
    test_pointer_containing_byte_copy();
    test_container_of();
    test_ptr_tagging_and_mask();
    test_over_aligned_allocs();
    test_thin_box_packing();
    test_bump_arena();
    test_rc_arc_str_from_raw();
    test_smallvec_union();
    test_world2_unlocked_regressions();
    print_str("ALL_OK");
}
