use std::num::NonZeroU64;

use mires_jir_ssa::repr::{Func, FuncBuilder, OpKind, Proj, RCallee, RTerm, Root};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, CallSemantic, CastKind, DefinitionId, Signature, StandardOperation,
};
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, IntWidth, LayoutFacts, PointerForm, TypeId, TypeKind,
};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::HeapPlan;
use crate::opts::Profile;

use super::{assert_node_ok, lower_test_func, mk_desc, mk_item};

const O: OriginId = OriginId(0);

struct TierAFixture {
    interns: Interns,
    copy_sym: StrId,
    as_mut_ptr_sym: StrId,
    as_slice_sym: StrId,
    index_slice_sym: StrId,
    unit: TypeId,
    i32_ty: TypeId,
    usize_ty: TypeId,
    ptr_const_i32: TypeId,
    ptr_mut_i32: TypeId,
    ref_slice_i32: TypeId,
    raw_slice_i32: TypeId,
    ref_vec_i32: TypeId,
    ref_mut_vec_i32: TypeId,
    ref_slice_u32: TypeId,
    ref_holder: TypeId,
}

fn build_tier_a_fixture() -> TierAFixture {
    let mut interns = Interns::new();
    let copy_sym = interns.intern_str("copy_nonoverlapping");
    let as_mut_ptr_sym = interns.intern_str("mires_vec_as_mut_ptr");
    let as_slice_sym = interns.intern_str("mires_vec_as_slice");
    let index_slice_sym = interns.intern_str("slice_range_to_inclusive");
    let vec_name = interns.intern_str("Vec");
    let struct_name = interns.intern_str("Holder");

    let unit = TypeId(1);
    let i32_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let ptr_const_i32 = TypeId(4);
    let ptr_mut_i32 = TypeId(5);
    let slice_i32 = TypeId(6);
    let ref_slice_i32 = TypeId(7);
    let raw_slice_i32 = TypeId(8);
    let vec_i32 = TypeId(9);
    let ref_vec_i32 = TypeId(10);
    let ref_mut_vec_i32 = TypeId(11);
    let u32_ty = TypeId(12);
    let slice_u32 = TypeId(13);
    let ref_slice_u32 = TypeId(14);
    let holder_ty = TypeId(15);
    let ref_holder = TypeId(16);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
    ));
    let mk_slot_ptr = |id: u128, pointee: TypeId, mutable: bool| {
        let mut d = mk_desc(id, TypeKind::RawPointer { pointee, mutable }, 4);
        d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        d
    };
    interns.types.insert(mk_slot_ptr(4, i32_ty, false));
    interns.types.insert(mk_slot_ptr(5, i32_ty, true));

    let mut sl = mk_desc(6, TypeKind::Slice(i32_ty), 0);
    sl.js.is_indirect = true;
    sl.js.needs_clone = true;
    sl.layout = LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap());
    interns.types.insert(sl);

    let mut rsl = mk_desc(
        7,
        TypeKind::Reference {
            pointee: slice_i32,
            mutable: false,
        },
        8,
    );
    rsl.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(rsl);

    let mut raw_sl = mk_desc(
        8,
        TypeKind::RawPointer {
            pointee: slice_i32,
            mutable: false,
        },
        8,
    );
    raw_sl.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(raw_sl);

    let mut vdesc = mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 801,
            },
            args: vec![i32_ty],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: vec_name,
                fields: mires_object::index_vec::IndexVec::new(),
                meta: mires_object::jir::types::StructMeta {
                    candidate: mires_object::jir::types::StructCandidate::Vec(
                        mires_object::jir::types::HeapAllocator::Global,
                    ),
                    ..mires_object::jir::types::StructMeta::default()
                },
            },
        },
        12,
    );
    vdesc.js.is_indirect = true;
    vdesc.js.needs_clone = true;
    interns.types.insert(vdesc);

    for (id, mutable) in [(10, false), (11, true)] {
        let mut r = mk_desc(
            id,
            TypeKind::Reference {
                pointee: vec_i32,
                mutable,
            },
            4,
        );
        r.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(r);
    }

    interns.types.insert(mk_desc(
        12,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
    ));
    let mut sl_u32 = mk_desc(13, TypeKind::Slice(u32_ty), 0);
    sl_u32.js.is_indirect = true;
    sl_u32.js.needs_clone = true;
    sl_u32.layout = LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap());
    interns.types.insert(sl_u32);
    let mut rsl_u32 = mk_desc(
        14,
        TypeKind::Reference {
            pointee: slice_u32,
            mutable: false,
        },
        8,
    );
    rsl_u32.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(rsl_u32);

    let mut hdesc = mk_desc(
        15,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 802,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: struct_name,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: i32_ty,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        4,
    );
    hdesc.js.is_indirect = true;
    interns.types.insert(hdesc);
    let mut rh = mk_desc(
        16,
        TypeKind::Reference {
            pointee: holder_ty,
            mutable: false,
        },
        4,
    );
    rh.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(rh);

    TierAFixture {
        interns,
        copy_sym,
        as_mut_ptr_sym,
        as_slice_sym,
        index_slice_sym,
        unit,
        i32_ty,
        usize_ty,
        ptr_const_i32,
        ptr_mut_i32,
        ref_slice_i32,
        raw_slice_i32,
        ref_vec_i32,
        ref_mut_vec_i32,
        ref_slice_u32,
        ref_holder,
    }
}

fn build_vec_copy_func(
    fx: &TierAFixture,
    item_hash: u64,
    as_mut_hash: u64,
    src_param_ty: TypeId,
    make_src_ptr: impl FnOnce(
        &mut FuncBuilder,
        mires_jir_ssa::repr::ValueId,
        mires_jir_ssa::repr::ValueId,
    ) -> mires_jir_ssa::repr::ValueId,
) -> Func {
    let sig = Signature {
        arguments: vec![src_param_ty, fx.ref_mut_vec_i32, fx.usize_ty],
        result: fx.unit,
        abi: AbiSignature {
            parameters: 3,
            ..AbiSignature::default()
        },
    };
    let mut b = FuncBuilder::new(mk_item(item_hash, 1), sig);
    let e = FuncBuilder::ENTRY;
    let src_in = b.param(src_param_ty, O);
    let dst_vec = b.param(fx.ref_mut_vec_i32, O);
    let n = b.param(fx.usize_ty, O);
    let src_ptr = make_src_ptr(&mut b, src_in, n);
    let dst_ptr = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mk_item(as_mut_hash, 1),
                link_name: fx.as_mut_ptr_sym,
            },
            args: vec![dst_vec],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
        },
        fx.ptr_mut_i32,
        O,
    );
    b.effect(
        e,
        OpKind::Intrinsic {
            name: fx.copy_sym,
            types: vec![fx.i32_ty],
            fallback: None,
            args: vec![src_ptr, dst_ptr, n],
            track_caller: CallerLocation::None,
        },
        O,
    );
    b.terminate(e, RTerm::Return(None));
    b.finish()
}

fn build_subslice_to_vec_func(fx: &TierAFixture) -> Func {
    build_vec_copy_func(fx, 980, 983, fx.ref_vec_i32, |b, src_vec, n| {
        let e = FuncBuilder::ENTRY;
        let full_sl = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(981, 1),
                    link_name: fx.as_slice_sym,
                },
                args: vec![src_vec],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            fx.ref_slice_i32,
            O,
        );
        let sub_sl = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(982, 1),
                    link_name: fx.index_slice_sym,
                },
                args: vec![full_sl, n],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            fx.ref_slice_i32,
            O,
        );
        let raw_sl_v = b.op(
            e,
            OpKind::RawView {
                root: Root::Value(sub_sl),
                path: vec![Proj::Deref],
                mutable: false,
            },
            fx.raw_slice_i32,
            O,
        );
        b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_sl_v,
                from: fx.raw_slice_i32,
                to: fx.ptr_const_i32,
            },
            fx.ptr_const_i32,
            O,
        )
    })
}

fn assert_tier_a_negative_cases(fx: &TierAFixture, f_subslice: &Func, tier_a_heap: &HeapPlan) {
    let lower = |name: &str, func: &Func, heap: &HeapPlan, bv: ByteViewPlan| {
        lower_test_func(&fx.interns, name, func, bv, heap, Profile::ReleaseSpeed)
    };

    // 2. Negative: `raw_alloc_reachable == true` MUST keep `__rt.copy_nonoverlapping`.
    let raw_alloc_heap = tier_a_heap
        .clone()
        .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::RcSyncOnly);
    let js_raw_alloc = lower(
        "copy_raw_alloc",
        f_subslice,
        &raw_alloc_heap,
        ByteViewPlan::ProxyFreeElideScalar,
    );
    assert!(
        js_raw_alloc.contains("__rt.copy_nonoverlapping("),
        "raw_alloc_reachable == true must retain __rt.copy_nonoverlapping:\n{js_raw_alloc}"
    );

    // 3. Negative: `raw_byte_derefs() == true` MUST keep `__rt.copy_nonoverlapping`.
    let js_raw_bv = lower(
        "copy_raw_bv",
        f_subslice,
        tier_a_heap,
        ByteViewPlan::RawByteDerefs,
    );
    assert!(
        js_raw_bv.contains("__rt.copy_nonoverlapping("),
        "raw_byte_derefs() == true must retain __rt.copy_nonoverlapping:\n{js_raw_bv}"
    );

    // 4. Negative: unknown `*const i32` raw pointer parameter (both direct and via SliceView)
    //    MUST keep `__rt.copy_nonoverlapping`.
    let f_unknown_ptr = build_vec_copy_func(fx, 984, 985, fx.ptr_const_i32, |b, raw_src, n| {
        let e = FuncBuilder::ENTRY;
        let sv = b.op(
            e,
            OpKind::SliceView {
                ptr: raw_src,
                len: n,
            },
            fx.ref_slice_i32,
            O,
        );
        b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: sv,
                from: fx.ref_slice_i32,
                to: fx.ptr_const_i32,
            },
            fx.ptr_const_i32,
            O,
        )
    });
    let js_unknown = lower(
        "copy_unknown_ptr",
        &f_unknown_ptr,
        tier_a_heap,
        ByteViewPlan::ProxyFreeElideScalar,
    );
    assert!(
        js_unknown.contains("__rt.copy_nonoverlapping("),
        "unknown *const i32 param (even via SliceView) must retain __rt.copy_nonoverlapping:\n{js_unknown}"
    );

    // 5. Negative: cross-signed `&[u32] -> *const i32` and struct-field `&raw const holder.0`
    //    MUST keep `__rt.copy_nonoverlapping`.
    let f_cross_sign = build_vec_copy_func(fx, 986, 987, fx.ref_slice_u32, |b, src_u32, _| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: src_u32,
                from: fx.ref_slice_u32,
                to: fx.ptr_const_i32,
            },
            fx.ptr_const_i32,
            O,
        )
    });
    let js_cross_sign = lower(
        "copy_cross_sign",
        &f_cross_sign,
        tier_a_heap,
        ByteViewPlan::ProxyFreeElideScalar,
    );
    assert!(
        js_cross_sign.contains("__rt.copy_nonoverlapping("),
        "cross-signed &[u32] -> *const i32 copy must retain __rt.copy_nonoverlapping:\n{js_cross_sign}"
    );

    let f_struct_field = build_vec_copy_func(fx, 988, 989, fx.ref_holder, |b, holder, _| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Value(holder),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: fx.i32_ty,
                    },
                ],
                mutable: false,
            },
            fx.ptr_const_i32,
            O,
        )
    });
    let js_field = lower(
        "copy_struct_field",
        &f_struct_field,
        tier_a_heap,
        ByteViewPlan::ProxyFreeElideScalar,
    );
    assert!(
        js_field.contains("__rt.copy_nonoverlapping("),
        "struct field pointer copy must retain __rt.copy_nonoverlapping:\n{js_field}"
    );
}

#[test]
fn tier_a_native_vec_copy_elides_fallback_and_fails_closed() {
    let fx = build_tier_a_fixture();
    let tier_a_heap = HeapPlan::test_unregistered().with_native_string(false);
    let f_subslice_to_vec = build_subslice_to_vec_func(&fx);

    let js_speed = lower_test_func(
        &fx.interns,
        "copy_speed",
        &f_subslice_to_vec,
        ByteViewPlan::ProxyFreeElideScalar,
        &tier_a_heap,
        Profile::ReleaseSpeed,
    );
    assert!(
        !js_speed.contains("__rt.copy_nonoverlapping("),
        "Tier-A NativeVec<i32> copy must elide __rt.copy_nonoverlapping in ReleaseSpeed:\n{js_speed}"
    );
    assert!(
        !js_speed.contains(".$s"),
        "Tier-A NativeVec<i32> copy must not emit .$s scale guard:\n{js_speed}"
    );
    assert!(
        js_speed.contains(".subarray(") && js_speed.contains("while ("),
        "ReleaseSpeed elided copy must keep bulk .set + fallback while loop:\n{js_speed}"
    );

    let js_size = lower_test_func(
        &fx.interns,
        "copy_size",
        &f_subslice_to_vec,
        ByteViewPlan::ProxyFreeElideScalar,
        &tier_a_heap,
        Profile::ReleaseSize,
    );
    assert!(
        !js_size.contains("__rt.copy_nonoverlapping("),
        "Tier-A NativeVec<i32> copy must elide __rt.copy_nonoverlapping in ReleaseSize:\n{js_size}"
    );
    assert!(
        js_size.contains("while (") && !js_size.contains(".subarray("),
        "ReleaseSize elided copy must emit compact while loop only:\n{js_size}"
    );

    // Execute both ReleaseSpeed and ReleaseSize outputs in Node over TypedArray & JS Array.
    let script = format!(
        "{shim}\n\
         function slice_range_to_inclusive(sl, n) {{ return {{ $b: sl.$b, $o: sl.$o + 1, $l: n }}; }}\n\
         {js_speed}\n{js_size}\n\
         const taSrc = {{ buf: new Int32Array(80), len: 80 }};\n\
         for (let i = 0; i < 80; i++) taSrc.buf[i] = (i - 20) * 7;\n\
         const arrSrc = {{ buf: Array.from(taSrc.buf), len: 80 }};\n\
         for (const [fn, label] of [[copy_speed, 'speed'], [copy_size, 'size']]) {{\n\
           for (const [src, kind] of [[taSrc, 'ta'], [arrSrc, 'arr']]) {{\n\
             for (const n of [0, 1, 5, 32, 64]) {{\n\
               const dst = {{ buf: new Int32Array(80), len: 80 }};\n\
               fn(src, dst, n);\n\
               for (let i = 0; i < n; i++) {{\n\
                 if (dst.buf[i] !== src.buf[i + 1]) throw new Error(label + '/' + kind + '/' + n + '@' + i);\n\
               }}\n\
               if (dst.buf[n] !== 0) throw new Error('overwrite ' + label + '/' + kind + '/' + n);\n\
             }}\n\
           }}\n\
         }}\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    assert_node_ok(&script);

    assert_tier_a_negative_cases(&fx, &f_subslice_to_vec, &tier_a_heap);
}

#[test]
fn tier_a_same_buffer_bulk_copy_uses_copy_within_without_subarray() {
    let fx = build_tier_a_fixture();
    let tier_a_heap = HeapPlan::test_unregistered().with_native_string(false);
    let f_subslice_to_vec = build_subslice_to_vec_func(&fx);

    let js_speed = lower_test_func(
        &fx.interns,
        "copy_speed",
        &f_subslice_to_vec,
        ByteViewPlan::ProxyFreeElideScalar,
        &tier_a_heap,
        Profile::ReleaseSpeed,
    );
    assert!(
        js_speed.contains(".copyWithin(") && js_speed.contains(".subarray("),
        "ReleaseSpeed bulk TypedArray copy must dispatch same-buffer copies to copyWithin:\n{js_speed}"
    );

    // Execute same-buffer bulk copy (`src === dst`, `n = 64 > TA_COPY_LOOP_MAX`) in Node with
    // `subarray` poisoned to throw, proving zero `subarray` allocation and exact shift results.
    let script = format!(
        "{shim}\n\
         function slice_range_to_inclusive(sl, n) {{ return {{ $b: sl.$b, $o: sl.$o + 1, $l: n }}; }}\n\
         {js_speed}\n\
         const origSubarray = Int32Array.prototype.subarray;\n\
         Int32Array.prototype.subarray = function() {{ throw new Error('subarray must not run on same-buffer copy'); }};\n\
         const vec = {{ buf: new Int32Array(80), len: 80 }};\n\
         for (let i = 0; i < 80; i++) vec.buf[i] = i * 3 + 1;\n\
         copy_speed(vec, vec, 64);\n\
         Int32Array.prototype.subarray = origSubarray;\n\
         for (let i = 0; i < 64; i++) {{\n\
           const exp = (i + 1) * 3 + 1;\n\
           if (vec.buf[i] !== exp) throw new Error('mismatch @' + i + ': ' + vec.buf[i] + ' !== ' + exp);\n\
         }}\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    assert_node_ok(&script);
}
