use mires_jir_ssa::repr::{
    BlockTarget, Func, FuncBuilder, OpKind, RCallee, RTerm, Root, SwitchCase,
};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{AbiSignature, CallSemantic, CastKind, ConstTree, Signature};
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, IntWidth, PointerForm, TypeId, TypeKind,
};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::HeapPlan;
use crate::opts::Profile;

use super::{assert_node_ok, lower_test_func, mk_desc_flex, mk_item};

const O: OriginId = OriginId(0);

struct TransmuteBytesFixture {
    interns: Interns,
    copy_sym: StrId,
    bswap_sym: StrId,
    grow_sym: StrId,
    unit: TypeId,
    bool_ty: TypeId,
    u8_ty: TypeId,
    u16_ty: TypeId,
    u32_ty: TypeId,
    u64_ty: TypeId,
    usize_ty: TypeId,
    ptr_const_u8: TypeId,
    ptr_mut_u8: TypeId,
    ref_slice_u8: TypeId,
    arr2: TypeId,
    arr4: TypeId,
    arr8: TypeId,
    ref_arr2: TypeId,
    ref_arr4: TypeId,
    ref_arr8: TypeId,
}

fn build_transmute_bytes_fixture() -> TransmuteBytesFixture {
    let mut interns = Interns::new();
    let copy_sym = interns.intern_str("copy_nonoverlapping");
    let bswap_sym = interns.intern_str("bswap");
    let grow_sym = interns.intern_str("grow_buf");

    let mk_arr = |id: u128, elem: TypeId, len: u64| {
        let mut d = mk_desc_flex(
            id,
            TypeKind::Array {
                element: elem,
                length: len,
            },
            len,
        );
        d.js.is_indirect = true;
        d.js.needs_clone = true;
        d.js.shape = mires_object::jir::types::JsShape::PositionalFields(
            mires_object::index_vec::IndexVec::from(
                (0..len as u32)
                    .map(|i| FieldDescriptor {
                        key: FieldKey::Index(i),
                        ty: elem,
                        offset: u64::from(i),
                    })
                    .collect::<Vec<_>>(),
            ),
        );
        d
    };
    let mk_ref = |id: u128, pointee: TypeId, form: PointerForm, sz: u64| {
        let mut d = mk_desc_flex(
            id,
            TypeKind::Reference {
                pointee,
                mutable: false,
            },
            sz,
        );
        d.js.shape = mires_object::jir::types::JsShape::Pointer(form);
        d
    };
    let mk_ptr = |id: u128, pointee: TypeId, mutable: bool, form: PointerForm, sz: u64| {
        let mut d = mk_desc_flex(id, TypeKind::RawPointer { pointee, mutable }, sz);
        d.js.shape = mires_object::jir::types::JsShape::Pointer(form);
        d
    };

    let unit = TypeId(1);
    let bool_ty = TypeId(2);
    let u8_ty = TypeId(3);
    let u16_ty = TypeId(4);
    let u32_ty = TypeId(5);
    let u64_ty = TypeId(6);
    let usize_ty = TypeId(7);
    let ptr_const_u8 = TypeId(8);
    let ptr_mut_u8 = TypeId(9);
    let slice_u8 = TypeId(10);
    let ref_slice_u8 = TypeId(11);
    let arr2 = TypeId(12);
    let arr4 = TypeId(13);
    let arr8 = TypeId(14);
    let ref_arr2 = TypeId(15);
    let ref_arr4 = TypeId(16);
    let ref_arr8 = TypeId(17);

    interns
        .types
        .insert(mk_desc_flex(1, TypeKind::Tuple(Vec::new()), 0));
    interns.types.insert(mk_desc_flex(2, TypeKind::Bool, 1));
    let mut u8_d = mk_desc_flex(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    );
    u8_d.js.byte_element = true;
    interns.types.insert(u8_d);
    for (id, width, sz) in [
        (4, IntWidth::W16, 2),
        (5, IntWidth::W32, 4),
        (6, IntWidth::W64, 8),
        (7, IntWidth::W32, 4),
    ] {
        interns.types.insert(mk_desc_flex(
            id,
            TypeKind::Integer {
                signed: false,
                width,
            },
            sz,
        ));
    }
    interns
        .types
        .insert(mk_ptr(8, u8_ty, false, PointerForm::Slot, 4));
    interns
        .types
        .insert(mk_ptr(9, u8_ty, true, PointerForm::Slot, 4));
    let mut sl_d = mk_desc_flex(10, TypeKind::Slice(u8_ty), u64::MAX);
    sl_d.js.is_indirect = true;
    interns.types.insert(sl_d);
    interns
        .types
        .insert(mk_ref(11, slice_u8, PointerForm::FatSlice, 8));
    interns.types.insert(mk_arr(12, u8_ty, 2));
    interns.types.insert(mk_arr(13, u8_ty, 4));
    interns.types.insert(mk_arr(14, u8_ty, 8));
    interns.types.insert(mk_ref(15, arr2, PointerForm::Thin, 4));
    interns.types.insert(mk_ref(16, arr4, PointerForm::Thin, 4));
    interns.types.insert(mk_ref(17, arr8, PointerForm::Thin, 4));

    TransmuteBytesFixture {
        interns,
        copy_sym,
        bswap_sym,
        grow_sym,
        unit,
        bool_ty,
        u8_ty,
        u16_ty,
        u32_ty,
        u64_ty,
        usize_ty,
        ptr_const_u8,
        ptr_mut_u8,
        ref_slice_u8,
        arr2,
        arr4,
        arr8,
        ref_arr2,
        ref_arr4,
        ref_arr8,
    }
}

struct TransmuteBranchCase {
    item_hash: u64,
    grow_hash: u64,
    int_ty: TypeId,
    arr_ty: TypeId,
    ref_arr_ty: TypeId,
    byte_len: u128,
    bswap: bool,
}

fn build_transmute_branch_func(fx: &TransmuteBytesFixture, case: TransmuteBranchCase) -> Func {
    let TransmuteBranchCase {
        item_hash,
        grow_hash,
        int_ty,
        arr_ty,
        ref_arr_ty,
        byte_len,
        bswap,
    } = case;
    let sig = Signature {
        arguments: vec![fx.ptr_mut_u8, int_ty, fx.bool_ty],
        result: fx.unit,
        abi: AbiSignature {
            parameters: 3,
            ..AbiSignature::default()
        },
    };
    let mut b = FuncBuilder::new(mk_item(item_hash, 0), sig);
    let entry = FuncBuilder::ENTRY;
    let dst = b.param(fx.ptr_mut_u8, O);
    let n = b.param(int_ty, O);
    let has_cap = b.param(fx.bool_ty, O);
    let grow_bb = b.block();
    let copy_bb = b.block();

    let scalar = if bswap {
        b.op(
            entry,
            OpKind::Intrinsic {
                name: fx.bswap_sym,
                types: vec![int_ty],
                fallback: None,
                args: vec![n],
                track_caller: CallerLocation::None,
            },
            int_ty,
            O,
        )
    } else {
        n
    };
    let arr = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: scalar,
            from: int_ty,
            to: arr_ty,
        },
        arr_ty,
        O,
    );
    let arr_ref = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(arr),
            path: Vec::new(),
            mutable: false,
        },
        ref_arr_ty,
        O,
    );
    let sl = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: arr_ref,
            from: ref_arr_ty,
            to: fx.ref_slice_u8,
        },
        fx.ref_slice_u8,
        O,
    );
    let src_ptr = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: sl,
            from: fx.ref_slice_u8,
            to: fx.ptr_const_u8,
        },
        fx.ptr_const_u8,
        O,
    );
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: has_cap,
            scrut_ty: fx.bool_ty,
            cases: vec![SwitchCase::bare(0, grow_bb)],
            default: BlockTarget::bare(copy_bb),
        },
    );
    let _ = b.op(
        grow_bb,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mk_item(grow_hash, 0),
                link_name: fx.grow_sym,
            },
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        fx.unit,
        O,
    );
    b.terminate(grow_bb, RTerm::Goto(BlockTarget::bare(copy_bb)));

    let c_len = b.op(
        copy_bb,
        OpKind::Const(ConstTree::Scalar {
            bits: byte_len,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        fx.usize_ty,
        O,
    );
    b.effect(
        copy_bb,
        OpKind::Intrinsic {
            name: fx.copy_sym,
            types: vec![fx.u8_ty],
            fallback: None,
            args: vec![src_ptr, dst, c_len],
            track_caller: CallerLocation::None,
        },
        O,
    );
    b.terminate(copy_bb, RTerm::Return(None));
    b.finish()
}

fn build_u16_le_func(fx: &TransmuteBytesFixture) -> Func {
    let sig = Signature {
        arguments: vec![fx.ptr_mut_u8, fx.u16_ty],
        result: fx.unit,
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
    };
    let mut b = FuncBuilder::new(mk_item(973, 0), sig);
    let entry = FuncBuilder::ENTRY;
    let dst = b.param(fx.ptr_mut_u8, O);
    let n = b.param(fx.u16_ty, O);
    let arr = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: n,
            from: fx.u16_ty,
            to: fx.arr2,
        },
        fx.arr2,
        O,
    );
    let arr_ref = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(arr),
            path: Vec::new(),
            mutable: false,
        },
        fx.ref_arr2,
        O,
    );
    let sl = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: arr_ref,
            from: fx.ref_arr2,
            to: fx.ref_slice_u8,
        },
        fx.ref_slice_u8,
        O,
    );
    let src_ptr = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: sl,
            from: fx.ref_slice_u8,
            to: fx.ptr_const_u8,
        },
        fx.ptr_const_u8,
        O,
    );
    let c2 = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        fx.usize_ty,
        O,
    );
    b.effect(
        entry,
        OpKind::Intrinsic {
            name: fx.copy_sym,
            types: vec![fx.u8_ty],
            fallback: None,
            args: vec![src_ptr, dst, c2],
            track_caller: CallerLocation::None,
        },
        O,
    );
    b.terminate(entry, RTerm::Return(None));
    b.finish()
}

fn build_mutated_arr_func(fx: &TransmuteBytesFixture) -> Func {
    let sig = Signature {
        arguments: vec![fx.ptr_mut_u8, fx.u8_ty, fx.u8_ty, fx.u8_ty, fx.u8_ty],
        result: fx.unit,
        abi: AbiSignature {
            parameters: 5,
            ..AbiSignature::default()
        },
    };
    let mut b = FuncBuilder::new(mk_item(976, 0), sig);
    let entry = FuncBuilder::ENTRY;
    let dst = b.param(fx.ptr_mut_u8, O);
    let b0 = b.param(fx.u8_ty, O);
    let b1 = b.param(fx.u8_ty, O);
    let b2 = b.param(fx.u8_ty, O);
    let b3 = b.param(fx.u8_ty, O);
    let arr = b.op(
        entry,
        OpKind::Aggregate {
            ty: fx.arr4,
            variant: 0,
            active_field: None,
            fields: vec![b0, b1, b2, b3],
        },
        fx.arr4,
        O,
    );
    let zero = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W8,
        }),
        fx.u8_ty,
        O,
    );
    b.effect(
        entry,
        OpKind::SetField {
            base: arr,
            variant: None,
            field: 0,
            v: zero,
        },
        O,
    );
    let arr_ref = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(arr),
            path: Vec::new(),
            mutable: false,
        },
        fx.ref_arr4,
        O,
    );
    let sl = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: arr_ref,
            from: fx.ref_arr4,
            to: fx.ref_slice_u8,
        },
        fx.ref_slice_u8,
        O,
    );
    let src_ptr = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: sl,
            from: fx.ref_slice_u8,
            to: fx.ptr_const_u8,
        },
        fx.ptr_const_u8,
        O,
    );
    let c4 = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 4,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        fx.usize_ty,
        O,
    );
    b.effect(
        entry,
        OpKind::Intrinsic {
            name: fx.copy_sym,
            types: vec![fx.u8_ty],
            fallback: None,
            args: vec![src_ptr, dst, c4],
            track_caller: CallerLocation::None,
        },
        O,
    );
    b.terminate(entry, RTerm::Return(None));
    b.finish()
}

#[test]
fn transmute_and_cross_block_bytes_fuse_into_direct_stores_without_array_alloc() {
    let fx = build_transmute_bytes_fixture();
    let heap = HeapPlan::default();
    let lower_fn = |fn_name: &str, func: &Func| {
        lower_test_func(
            &fx.interns,
            fn_name,
            func,
            ByteViewPlan::RawByteDerefs,
            &heap,
            Profile::ReleaseSpeed,
        )
    };

    // 1. Positive: `u32::to_be_bytes` (`bswap` + `Cast(Transmute)`) in `bb0` BEFORE a reserve
    //    branch, with `copy_nonoverlapping` in post-merge `copy_bb` (cross-block fallback).
    let f_u32_be_branch = build_transmute_branch_func(
        &fx,
        TransmuteBranchCase {
            item_hash: 971,
            grow_hash: 972,
            int_ty: fx.u32_ty,
            arr_ty: fx.arr4,
            ref_arr_ty: fx.ref_arr4,
            byte_len: 4,
            bswap: true,
        },
    );
    let js_u32_be = lower_fn("put_u32_be_branch", &f_u32_be_branch);
    assert_eq!(
        js_u32_be.matches("__rt._blk_get(").count(),
        1,
        "cross-block u32::to_be_bytes must skip src _blk_get:\n{js_u32_be}"
    );
    assert!(
        !js_u32_be.contains("while ("),
        "cross-block u32::to_be_bytes must emit direct byte stores:\n{js_u32_be}"
    );

    // 2. Positive: `u16::to_le_bytes` (`Cast(Transmute)`) inlines with zero `(a => [...])` IIFE.
    let js_u16_le = lower_fn("put_u16_le", &build_u16_le_func(&fx));
    assert!(
        !js_u16_le.contains("=>"),
        "u16::to_le_bytes must eliminate int_to_array arrow IIFE:\n{js_u16_le}"
    );
    assert_eq!(
        js_u16_le.matches("__rt._blk_get(").count(),
        1,
        "u16::to_le_bytes must skip src _blk_get:\n{js_u16_le}"
    );
    assert!(
        !js_u16_le.contains("while ("),
        "u16::to_le_bytes must emit direct byte stores:\n{js_u16_le}"
    );

    // 3. Positive: `u64::to_le_bytes` (`i64_pair` `Cast(Transmute)`) across a reserve branch.
    let f_u64_le_branch = build_transmute_branch_func(
        &fx,
        TransmuteBranchCase {
            item_hash: 974,
            grow_hash: 975,
            int_ty: fx.u64_ty,
            arr_ty: fx.arr8,
            ref_arr_ty: fx.ref_arr8,
            byte_len: 8,
            bswap: false,
        },
    );
    let js_u64_le = lower_fn("put_u64_le_branch", &f_u64_le_branch);
    assert_eq!(
        js_u64_le.matches("__rt._blk_get(").count(),
        1,
        "cross-block u64::to_le_bytes must skip src _blk_get:\n{js_u64_le}"
    );
    assert!(
        !js_u64_le.contains("while ("),
        "cross-block u64::to_le_bytes must emit direct byte stores:\n{js_u64_le}"
    );

    // 4. Negative: mutated `[u8; 4]` (SetField) MUST fail closed and preserve mutated byte 0.
    let js_mut_arr = lower_fn("put_mutated_arr", &build_mutated_arr_func(&fx));

    let script = format!(
        "{shim}\nfunction grow_buf() {{}}\n\
         {js_u32_be}\n{js_u16_le}\n{js_u64_le}\n{js_mut_arr}\n\
         const dst = __rt.t_alloc_ta_blk(32, 0);\n\
         put_u32_be_branch({{ $b: dst.$b, $o: 0 }}, 0x12345678, true);\n\
         if (dst.$b[0] !== 0x12 || dst.$b[1] !== 0x34 || dst.$b[2] !== 0x56 || dst.$b[3] !== 0x78)\n\
           throw new Error('u32 be fast: ' + Array.from(dst.$b.slice(0, 4)));\n\
         put_u32_be_branch({{ $b: dst.$b, $o: 4 }}, 0xdeadbeef, false);\n\
         if (dst.$b[4] !== 0xde || dst.$b[5] !== 0xad || dst.$b[6] !== 0xbe || dst.$b[7] !== 0xef)\n\
           throw new Error('u32 be grow: ' + Array.from(dst.$b.slice(4, 8)));\n\
         put_u16_le({{ $b: dst.$b, $o: 8 }}, 0x1234);\n\
         if (dst.$b[8] !== 0x34 || dst.$b[9] !== 0x12)\n\
           throw new Error('u16 le: ' + Array.from(dst.$b.slice(8, 10)));\n\
         put_u64_le_branch({{ $b: dst.$b, $o: 10 }}, BigInt('0x0102030405060708'), true);\n\
         for (let i = 0; i < 8; i++) {{\n\
           if (dst.$b[10 + i] !== 8 - i) throw new Error('u64 le byte ' + i + ': ' + dst.$b[10 + i]);\n\
         }}\n\
         put_mutated_arr({{ $b: dst.$b, $o: 20 }}, 0xaa, 0xbb, 0xcc, 0xdd);\n\
         if (dst.$b[20] !== 0 || dst.$b[21] !== 0xbb || dst.$b[22] !== 0xcc || dst.$b[23] !== 0xdd)\n\
           throw new Error('mutated arr: ' + Array.from(dst.$b.slice(20, 24)));\n\
         __rt.dealloc(dst, 32, 1);\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    assert_node_ok(&script);
}
