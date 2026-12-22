use mires_jir_ssa::repr::{Func, Op, OpKind, RBlock, RTerm, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{AbiSignature, CastKind, ConstTree, Signature};
use mires_object::jir::types::{IntWidth, PointerForm, TypeId, TypeKind};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::HeapPlan;
use crate::opts::Profile;

use super::{assert_node_ok, lower_test_func, mk_desc, mk_item, vdef};

struct GuardedByteFixture {
    interns: Interns,
    copy_name: StrId,
    unit: TypeId,
    u8_ty: TypeId,
    usize_ty: TypeId,
    ptr_const_u8: TypeId,
    ptr_mut_u8: TypeId,
    arr_u8_4: TypeId,
    ref_arr_u8_4: TypeId,
}

fn build_guarded_byte_fixture() -> GuardedByteFixture {
    let mut interns = Interns::new();
    let copy_name = interns.intern_str("copy_nonoverlapping");

    let unit = TypeId(1);
    let u8_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let ptr_const_u8 = TypeId(4);
    let ptr_mut_u8 = TypeId(5);
    let arr_u8_4 = TypeId(6);
    let ref_arr_u8_4 = TypeId(7);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
    let mut u8_d = mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    );
    u8_d.js.byte_element = true;
    interns.types.insert(u8_d);
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
    ));
    let mk_ptr = |id: u128, pointee: TypeId, mutable: bool| {
        let mut d = mk_desc(id, TypeKind::RawPointer { pointee, mutable }, 4);
        d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        d
    };
    interns.types.insert(mk_ptr(4, u8_ty, false));
    interns.types.insert(mk_ptr(5, u8_ty, true));

    let mut arr_d = mk_desc(
        6,
        TypeKind::Array {
            element: u8_ty,
            length: 4,
        },
        4,
    );
    arr_d.js.is_indirect = true;
    arr_d.js.needs_clone = true;
    interns.types.insert(arr_d);

    let mut ref_arr_d = mk_desc(
        7,
        TypeKind::Reference {
            pointee: arr_u8_4,
            mutable: false,
        },
        4,
    );
    ref_arr_d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(ref_arr_d);

    GuardedByteFixture {
        interns,
        copy_name,
        unit,
        u8_ty,
        usize_ty,
        ptr_const_u8,
        ptr_mut_u8,
        arr_u8_4,
        ref_arr_u8_4,
    }
}

fn build_dyn_copy_func(fx: &GuardedByteFixture) -> Func {
    Func {
        item: mk_item(950, 1),
        sig: Signature {
            arguments: vec![fx.ptr_const_u8, fx.ptr_mut_u8, fx.usize_ty],
            result: fx.unit,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(fx.ptr_const_u8),
            vdef(fx.ptr_mut_u8),
            vdef(fx.usize_ty),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2)],
            plain_ops: vec![Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Intrinsic {
                    name: fx.copy_name,
                    types: vec![fx.u8_ty],
                    fallback: None,
                    args: vec![ValueId(0), ValueId(1), ValueId(2)],
                    track_caller: CallerLocation::None,
                },
            }],
            term: RTerm::Return(None),
        }]),
    }
}

fn build_fresh4_copy_func(fx: &GuardedByteFixture) -> Func {
    Func {
        item: mk_item(951, 1),
        sig: Signature {
            arguments: vec![fx.ptr_mut_u8, fx.u8_ty, fx.u8_ty, fx.u8_ty, fx.u8_ty],
            result: fx.unit,
            abi: AbiSignature {
                parameters: 5,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(fx.ptr_mut_u8),
            vdef(fx.u8_ty),
            vdef(fx.u8_ty),
            vdef(fx.u8_ty),
            vdef(fx.u8_ty),
            vdef(fx.arr_u8_4),
            vdef(fx.ref_arr_u8_4),
            vdef(fx.ptr_const_u8),
            vdef(fx.usize_ty),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3), ValueId(4)],
            plain_ops: vec![
                Op {
                    result: Some(ValueId(5)),
                    origin: OriginId(0),
                    kind: OpKind::Aggregate {
                        ty: fx.arr_u8_4,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(1), ValueId(2), ValueId(3), ValueId(4)],
                    },
                },
                Op {
                    result: Some(ValueId(6)),
                    origin: OriginId(0),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(5)),
                        path: Vec::new(),
                        mutable: false,
                    },
                },
                Op {
                    result: Some(ValueId(7)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(6),
                        from: fx.ref_arr_u8_4,
                        to: fx.ptr_const_u8,
                    },
                },
                Op {
                    result: Some(ValueId(8)),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: 4,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                },
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Intrinsic {
                        name: fx.copy_name,
                        types: vec![fx.u8_ty],
                        fallback: None,
                        args: vec![ValueId(7), ValueId(0), ValueId(8)],
                        track_caller: CallerLocation::None,
                    },
                },
            ],
            term: RTerm::Return(None),
        }]),
    }
}

#[test]
fn guarded_byte_copy_and_fresh_array_fusion_execute_soundly_in_node() {
    let fx = build_guarded_byte_fixture();
    let no_typed_heap = HeapPlan::default();
    let lower_with = |fn_name: &str, func: &Func, profile: Profile| {
        lower_test_func(
            &fx.interns,
            fn_name,
            func,
            ByteViewPlan::RawByteDerefs,
            &no_typed_heap,
            profile,
        )
    };

    // 1. Dynamic `copy_nonoverlapping::<u8>(src, dst, n)` under `raw_byte_derefs() == true`
    //    and `!has_typed_heap()`.
    let f_dyn = build_dyn_copy_func(&fx);
    let js_dyn = lower_with("copy_bytes_dyn", &f_dyn, Profile::ReleaseSpeed);
    assert!(
        js_dyn.contains("Uint8Array")
            && js_dyn.contains("__rt._view_sym")
            && js_dyn.contains("__rt._blk_get(")
            && js_dyn.contains(".subarray(")
            && js_dyn.contains("__rt.copy_nonoverlapping("),
        "expected guarded inline byte copy under raw_byte_derefs + !has_typed_heap:\n{js_dyn}"
    );

    let js_dyn_size = lower_with("copy_bytes_dyn_size", &f_dyn, Profile::ReleaseSize);
    assert!(
        js_dyn_size.contains("__rt.copy_nonoverlapping(")
            && !js_dyn_size.contains("ArrayBuffer.isView("),
        "ReleaseSize must skip guarded inline copy expansion:\n{js_dyn_size}"
    );

    // 2. Fresh `[u8; 4]` literal fused straight into `dst` stores (`put_u32` shape).
    let f_fresh4 = build_fresh4_copy_func(&fx);
    let js_fresh4 = lower_with("put_u8x4", &f_fresh4, Profile::ReleaseSpeed);
    assert!(
        js_fresh4.contains("Uint8Array") && !js_fresh4.contains("while ("),
        "expected unrolled fresh [u8; 4] direct stores:\n{js_fresh4}"
    );

    let script = format!(
        "{shim}\n{js_dyn}\n{js_fresh4}\n\
         // 1. Uint8Array -> Uint8Array (<=32 and >32)\n\
         const srcTa = new Uint8Array(64);\n\
         for (let i = 0; i < 64; i++) srcTa[i] = (i * 7 + 3) & 255;\n\
         const dstTa = __rt.t_alloc_ta_blk(64, 0);\n\
         copy_bytes_dyn({{ $b: srcTa, $o: 5 }}, {{ $b: dstTa.$b, $o: 2 }}, 10);\n\
         for (let i = 0; i < 10; i++) if (dstTa.$b[2 + i] !== srcTa[5 + i]) throw new Error('ta small');\n\
         copy_bytes_dyn({{ $b: srcTa, $o: 0 }}, {{ $b: dstTa.$b, $o: 0 }}, 64);\n\
         for (let i = 0; i < 64; i++) if (dstTa.$b[i] !== srcTa[i]) throw new Error('ta bulk');\n\
         // 2. Fresh [u8; 4] direct stores into Uint8Array & fresh alloc Array (clears fresh)\n\
         put_u8x4({{ $b: dstTa.$b, $o: 4 }}, 0xde, 0xad, 0xbe, 0xef);\n\
         if (dstTa.$b[4] !== 0xde || dstTa.$b[5] !== 0xad || dstTa.$b[6] !== 0xbe || dstTa.$b[7] !== 0xef) throw new Error('fresh4 ta');\n\
         const freshArr = __rt.alloc(16, 1);\n\
         if (!__rt._blk_get(freshArr.$b).fresh) throw new Error('expected fresh');\n\
         put_u8x4(freshArr, 1, 2, 3, 4);\n\
         if (__rt._blk_get(freshArr.$b).fresh) throw new Error('fresh must be cleared');\n\
         if (freshArr.$b[0] !== 1 || freshArr.$b[3] !== 4) throw new Error('fresh4 arr');\n\
         // 3. n === 0 with null/0 pointers is a safe no-op\n\
         copy_bytes_dyn(null, 0, 0);\n\
         // 4. _flatten_view Proxy falls back cleanly\n\
         const rows = [[0, 0], [0, 0]];\n\
         const flat = __rt.unwindow({{ $b: rows, $o: 0 }}, 2);\n\
         put_u8x4(flat, 10, 20, 30, 40);\n\
         if (rows[0][0] !== 10 || rows[1][1] !== 40) throw new Error('proxy fallback');\n\
         // 5. Freed Uint8Array MUST fall back and abort fail-closed\n\
         const dead = __rt.alloc_zeroed(8, 1);\n\
         __rt.dealloc(dead, 8, 1);\n\
         let threw = false;\n\
         try {{ put_u8x4(dead, 1, 2, 3, 4); }} catch (e) {{ threw = /freed/.test(String(e)); }}\n\
         if (!threw) throw new Error('freed must abort');\n\
         // 6. Retyped alloc_zeroed Uint8Array MUST fall back (scalar aliases live bytes; non-scalar aborts)\n\
         const z = __rt.alloc_zeroed(64, 1);\n\
         const u32 = __rt.unscale_scalar(z, 4, () => 0, 'u32');\n\
         put_u8x4(z, 0x78, 0x56, 0x34, 0x12);\n\
         if (u32.$b[0] !== 0x12345678) throw new Error('retyped alias: ' + u32.$b[0].toString(16));\n\
         const zNonScalar = __rt.alloc_zeroed(16, 1);\n\
         const objBlk = __rt.unscale(zNonScalar, 4, () => ({{ x: 0 }}));\n\
         let retypeAborted = false;\n\
         try {{ put_u8x4(zNonScalar, 1, 2, 3, 4); }} catch (e) {{ retypeAborted = /scale/.test(String(e)); }}\n\
         if (!retypeAborted) throw new Error('non-scalar retyped must abort');\n\
         // 7. Out-of-bounds length aborts fail-closed\n\
         let oob = false;\n\
         try {{ copy_bytes_dyn({{ $b: srcTa, $o: 0 }}, {{ $b: new Uint8Array(2), $o: 0 }}, 4); }} catch (e) {{ oob = true; }}\n\
         if (!oob) throw new Error('oob must abort');\n\
         __rt.dealloc(dstTa, 64, 1);\n\
         __rt.dealloc(freshArr, 16, 1);\n\
         __rt.dealloc(u32, 64, 4);\n\
         __rt.dealloc(objBlk, 16, 4);\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    assert_node_ok(&script);
}
