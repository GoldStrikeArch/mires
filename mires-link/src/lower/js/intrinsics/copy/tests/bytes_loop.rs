use mires_jir_ssa::repr::{CellDef, CellId, Func, Op, OpKind, RBlock, RTerm, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{AbiSignature, BinaryOp, CastKind, ConstTree, Signature};
use mires_object::jir::types::{IntWidth, PointerForm, TypeId, TypeKind};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::HeapPlan;
use crate::opts::Profile;

use super::{assert_node_ok, lower_test_func, mk_desc_flex, mk_item, vdef};

struct BytesLoopFixture {
    interns: Interns,
    copy_name: StrId,
    transmute_name: StrId,
    unit: TypeId,
    u8_ty: TypeId,
    usize_ty: TypeId,
    ptr_const_u8: TypeId,
    ptr_mut_u8: TypeId,
    arr_u8_4: TypeId,
    ref_arr_u8_4: TypeId,
    ref_slice_u8: TypeId,
    ptr_mut_slice_u8: TypeId,
    u32_ty: TypeId,
}

fn build_bytes_loop_fixture() -> BytesLoopFixture {
    let mut interns = Interns::new();
    let copy_name = interns.intern_str("copy_nonoverlapping");
    let transmute_name = interns.intern_str("transmute");

    let unit = TypeId(1);
    let u8_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let ptr_const_u8 = TypeId(4);
    let ptr_mut_u8 = TypeId(5);
    let arr_u8_4 = TypeId(6);
    let ref_arr_u8_4 = TypeId(7);
    let slice_u8 = TypeId(8);
    let ref_slice_u8 = TypeId(9);
    let ptr_mut_slice_u8 = TypeId(10);
    let u32_ty = TypeId(11);

    let mk_ptr = |id: u128, pointee: TypeId, mutable: bool, form: PointerForm, sz: u64| {
        let mut d = mk_desc_flex(id, TypeKind::RawPointer { pointee, mutable }, sz);
        d.js.shape = mires_object::jir::types::JsShape::Pointer(form);
        d
    };
    let mk_ref = |id: u128, pointee: TypeId, mutable: bool, form: PointerForm, sz: u64| {
        let mut d = mk_desc_flex(id, TypeKind::Reference { pointee, mutable }, sz);
        d.js.shape = mires_object::jir::types::JsShape::Pointer(form);
        d
    };

    interns
        .types
        .insert(mk_desc_flex(1, TypeKind::Tuple(Vec::new()), 0));
    let mut u8_d = mk_desc_flex(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    );
    u8_d.js.byte_element = true;
    interns.types.insert(u8_d);
    interns.types.insert(mk_desc_flex(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
    ));
    interns
        .types
        .insert(mk_ptr(4, u8_ty, false, PointerForm::Slot, 4));
    interns
        .types
        .insert(mk_ptr(5, u8_ty, true, PointerForm::Slot, 4));
    let mut arr_d = mk_desc_flex(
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
    interns
        .types
        .insert(mk_ref(7, arr_u8_4, false, PointerForm::Thin, 4));
    interns
        .types
        .insert(mk_desc_flex(8, TypeKind::Slice(u8_ty), u64::MAX));
    interns
        .types
        .insert(mk_ref(9, slice_u8, false, PointerForm::FatSlice, 8));
    interns
        .types
        .insert(mk_ptr(10, slice_u8, true, PointerForm::FatSlice, 8));
    interns.types.insert(mk_desc_flex(
        11,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
    ));

    BytesLoopFixture {
        interns,
        copy_name,
        transmute_name,
        unit,
        u8_ty,
        usize_ty,
        ptr_const_u8,
        ptr_mut_u8,
        arr_u8_4,
        ref_arr_u8_4,
        ref_slice_u8,
        ptr_mut_slice_u8,
        u32_ty,
    }
}

fn build_cell_unsize_func(fx: &BytesLoopFixture) -> Func {
    let op = |result, kind| Op {
        result,
        origin: OriginId(0),
        kind,
    };
    Func {
        item: mk_item(960, 0),
        sig: Signature {
            arguments: vec![fx.ptr_mut_u8, fx.u8_ty, fx.u8_ty, fx.u8_ty, fx.u8_ty],
            result: fx.unit,
            abi: AbiSignature {
                parameters: 5,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::from(vec![CellDef {
            ty: fx.arr_u8_4,
            boxed: false,
            preserve_identity: false,
            origin: OriginId(0),
        }]),
        values: IndexVec::from(vec![
            vdef(fx.ptr_mut_u8),
            vdef(fx.u8_ty),
            vdef(fx.u8_ty),
            vdef(fx.u8_ty),
            vdef(fx.u8_ty),
            vdef(fx.arr_u8_4),
            vdef(fx.ref_arr_u8_4),
            vdef(fx.ref_slice_u8),
            vdef(fx.ptr_const_u8),
            vdef(fx.usize_ty),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3), ValueId(4)],
            plain_ops: vec![
                op(None, OpKind::CellAlloc(CellId(0))),
                op(
                    Some(ValueId(5)),
                    OpKind::Aggregate {
                        ty: fx.arr_u8_4,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(1), ValueId(2), ValueId(3), ValueId(4)],
                    },
                ),
                op(
                    None,
                    OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(5),
                    },
                ),
                op(
                    Some(ValueId(6)),
                    OpKind::BorrowView {
                        root: Root::Cell(CellId(0)),
                        path: Vec::new(),
                        mutable: false,
                    },
                ),
                op(
                    Some(ValueId(7)),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(6),
                        from: fx.ref_arr_u8_4,
                        to: fx.ref_slice_u8,
                    },
                ),
                op(
                    Some(ValueId(8)),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(7),
                        from: fx.ref_slice_u8,
                        to: fx.ptr_const_u8,
                    },
                ),
                op(
                    Some(ValueId(9)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 4,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                op(
                    None,
                    OpKind::Intrinsic {
                        name: fx.copy_name,
                        types: vec![fx.u8_ty],
                        fallback: None,
                        args: vec![ValueId(8), ValueId(0), ValueId(9)],
                        track_caller: CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    }
}

fn build_transmute_ident_func(fx: &BytesLoopFixture) -> Func {
    let op = |result, kind| Op {
        result,
        origin: OriginId(0),
        kind,
    };
    Func {
        item: mk_item(961, 0),
        sig: Signature {
            arguments: vec![fx.ptr_mut_u8, fx.u32_ty],
            result: fx.unit,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(fx.ptr_mut_u8),
            vdef(fx.u32_ty),
            vdef(fx.arr_u8_4),
            vdef(fx.ref_arr_u8_4),
            vdef(fx.ref_slice_u8),
            vdef(fx.ptr_const_u8),
            vdef(fx.usize_ty),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                op(
                    Some(ValueId(2)),
                    OpKind::Intrinsic {
                        name: fx.transmute_name,
                        types: vec![fx.u32_ty, fx.arr_u8_4],
                        fallback: None,
                        args: vec![ValueId(1)],
                        track_caller: CallerLocation::None,
                    },
                ),
                op(
                    Some(ValueId(3)),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(2)),
                        path: Vec::new(),
                        mutable: false,
                    },
                ),
                op(
                    Some(ValueId(4)),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(3),
                        from: fx.ref_arr_u8_4,
                        to: fx.ref_slice_u8,
                    },
                ),
                op(
                    Some(ValueId(5)),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(4),
                        from: fx.ref_slice_u8,
                        to: fx.ptr_const_u8,
                    },
                ),
                op(
                    Some(ValueId(6)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 4,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                op(
                    None,
                    OpKind::Intrinsic {
                        name: fx.copy_name,
                        types: vec![fx.u8_ty],
                        fallback: None,
                        args: vec![ValueId(5), ValueId(0), ValueId(6)],
                        track_caller: CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    }
}

fn build_dst_slice_func(fx: &BytesLoopFixture, mismatch_len: bool) -> Func {
    let op = |result, kind| Op {
        result,
        origin: OriginId(0),
        kind,
    };
    if !mismatch_len {
        return Func {
            item: mk_item(962, 0),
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
                vdef(fx.ptr_mut_slice_u8),
                vdef(fx.ptr_mut_u8),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![
                    op(
                        Some(ValueId(3)),
                        OpKind::SliceView {
                            ptr: ValueId(1),
                            len: ValueId(2),
                        },
                    ),
                    op(
                        Some(ValueId(4)),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(3),
                            from: fx.ptr_mut_slice_u8,
                            to: fx.ptr_mut_u8,
                        },
                    ),
                    op(
                        None,
                        OpKind::Intrinsic {
                            name: fx.copy_name,
                            types: vec![fx.u8_ty],
                            fallback: None,
                            args: vec![ValueId(0), ValueId(4), ValueId(2)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }]),
        };
    }
    Func {
        item: mk_item(964, 0),
        sig: Signature {
            arguments: vec![fx.ptr_const_u8, fx.ptr_mut_u8, fx.usize_ty, fx.usize_ty],
            result: fx.unit,
            abi: AbiSignature {
                parameters: 4,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(fx.ptr_const_u8),
            vdef(fx.ptr_mut_u8),
            vdef(fx.usize_ty),
            vdef(fx.usize_ty),
            vdef(fx.ptr_mut_slice_u8),
            vdef(fx.ptr_mut_u8),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3)],
            plain_ops: vec![
                op(
                    Some(ValueId(4)),
                    OpKind::SliceView {
                        ptr: ValueId(1),
                        len: ValueId(3),
                    },
                ),
                op(
                    Some(ValueId(5)),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(4),
                        from: fx.ptr_mut_slice_u8,
                        to: fx.ptr_mut_u8,
                    },
                ),
                op(
                    None,
                    OpKind::Intrinsic {
                        name: fx.copy_name,
                        types: vec![fx.u8_ty],
                        fallback: None,
                        args: vec![ValueId(0), ValueId(5), ValueId(2)],
                        track_caller: CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    }
}

fn build_nonzero_off_func(fx: &BytesLoopFixture) -> Func {
    let op = |result, kind| Op {
        result,
        origin: OriginId(0),
        kind,
    };
    Func {
        item: mk_item(963, 0),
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
            vdef(fx.ptr_const_u8),
            vdef(fx.usize_ty),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3), ValueId(4)],
            plain_ops: vec![
                op(
                    Some(ValueId(5)),
                    OpKind::Aggregate {
                        ty: fx.arr_u8_4,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(1), ValueId(2), ValueId(3), ValueId(4)],
                    },
                ),
                op(
                    Some(ValueId(6)),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(5)),
                        path: Vec::new(),
                        mutable: false,
                    },
                ),
                op(
                    Some(ValueId(7)),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(6),
                        from: fx.ref_arr_u8_4,
                        to: fx.ptr_const_u8,
                    },
                ),
                op(
                    Some(ValueId(8)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                op(
                    Some(ValueId(9)),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(7),
                        r: ValueId(8),
                        ty: fx.ptr_const_u8,
                    },
                ),
                op(
                    Some(ValueId(10)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 3,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                op(
                    None,
                    OpKind::Intrinsic {
                        name: fx.copy_name,
                        types: vec![fx.u8_ty],
                        fallback: None,
                        args: vec![ValueId(9), ValueId(0), ValueId(10)],
                        track_caller: CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    }
}

#[test]
fn bytes_tight_loop_unsize_cell_fusion_ident_fresh_src_and_dst_slice_unwrap() {
    let fx = build_bytes_loop_fixture();
    let no_typed_heap = HeapPlan::default();
    let lower_fn = |fn_name: &str, func: &Func| {
        lower_test_func(
            &fx.interns,
            fn_name,
            func,
            ByteViewPlan::RawByteDerefs,
            &no_typed_heap,
            Profile::ReleaseSpeed,
        )
    };

    // 1. Positive: single-init Cell Aggregate([b0..b3]) -> unsize &[u8; 4] -> &[u8] -> *const u8
    //    fuses directly into element stores with only 1 `_blk_get` (dst only).
    let js_cell_unsize = lower_fn("put_cell_unsize", &build_cell_unsize_func(&fx));
    assert_eq!(
        js_cell_unsize.matches("__rt._blk_get(").count(),
        1,
        "single-init Cell Aggregate unsize must skip src _blk_get:\n{js_cell_unsize}"
    );
    assert!(
        !js_cell_unsize.contains("while ("),
        "single-init Cell Aggregate must emit unrolled direct stores:\n{js_cell_unsize}"
    );

    // 2. Positive: `transmute::<u32, [u8; 4]>` -> unsize `&[u8]` -> Ident `ssa_fresh_src`
    //    omits src guard & `_blk_get` (only 1 `_blk_get` for dst).
    let js_transmute = lower_fn("put_u32_transmute", &build_transmute_ident_func(&fx));
    assert_eq!(
        js_transmute.matches("__rt._blk_get(").count(),
        1,
        "transmute([u8; 4]) Ident src must skip src _blk_get:\n{js_transmute}"
    );

    // 3. Positive: `dst = SliceView(p, n)` under RawByteDerefs unwraps `p` onto the guarded
    //    fast path (with `$es === undefined`), deferring `slice_from_parts` to the cold fallback.
    let js_dst_slice = lower_fn("copy_dst_slice_unwrap", &build_dst_slice_func(&fx, false));
    assert!(
        js_dst_slice.contains(".$es === undefined"),
        "unwrapped dst SliceView must guard `$es === undefined` on hot path:\n{js_dst_slice}"
    );
    let sfp_pos = js_dst_slice
        .find("__rt.slice_from_parts(")
        .expect("cold fallback must retain slice_from_parts");
    let if_pos = js_dst_slice
        .find("if (")
        .expect("guarded copy must have fast-path if");
    assert!(
        sfp_pos > if_pos,
        "slice_from_parts must be deferred past the hot-path guard into fallback:\n{js_dst_slice}"
    );

    // 4. Negative: non-zero Offset(1) on fresh `[u8; 4]` MUST NOT drop src guard.
    let js_nonzero_off = lower_fn("copy_nonzero_off", &build_nonzero_off_func(&fx));
    assert_eq!(
        js_nonzero_off.matches("__rt._blk_get(").count(),
        2,
        "non-zero offset src must fail closed and keep both dst and src guards:\n{js_nonzero_off}"
    );

    // 5. Negative: dynamic copy where dst slice len != count MUST NOT hoist slice_from_parts
    //    into `if (n > 0)`.
    let js_mismatch = lower_fn("copy_dst_len_mismatch", &build_dst_slice_func(&fx, true));
    let sfp_pos_m = js_mismatch
        .find("__rt.slice_from_parts(")
        .expect("mismatch must call slice_from_parts");
    let if_pos_m = js_mismatch
        .find("if (")
        .expect("mismatch must have guard if");
    assert!(
        sfp_pos_m < if_pos_m,
        "mismatched dynamic slice len must keep slice_from_parts outside `if (n > 0)`:\n{js_mismatch}"
    );

    // Execute all positive + negative lowered functions in Node against the live shim!
    let script = format!(
        "{shim}\n{js_cell_unsize}\n{js_dst_slice}\n{js_nonzero_off}\n{js_mismatch}\n\
         const dst = __rt.t_alloc_ta_blk(16, 0);\n\
         put_cell_unsize({{ $b: dst.$b, $o: 2 }}, 0xaa, 0xbb, 0xcc, 0xdd);\n\
         if (dst.$b[2] !== 0xaa || dst.$b[5] !== 0xdd) throw new Error('cell unsize');\n\
         copy_nonzero_off({{ $b: dst.$b, $o: 8 }}, 10, 20, 30, 40);\n\
         if (dst.$b[8] !== 20 || dst.$b[9] !== 30 || dst.$b[10] !== 40) throw new Error('nonzero off');\n\
         const src = new Uint8Array([1, 2, 3, 4, 5, 6]);\n\
         copy_dst_slice_unwrap({{ $b: src, $o: 1 }}, {{ $b: dst.$b, $o: 0 }}, 4);\n\
         if (dst.$b[0] !== 2 || dst.$b[3] !== 5) throw new Error('dst slice fast');\n\
         // $es erased pointer must fall back cleanly to slice_from_parts + copy_nonoverlapping\n\
         const u32buf = new Uint32Array(2);\n\
         const erased = __rt.erase({{ $b: u32buf, $o: 0 }}, 4, 'u32');\n\
         copy_dst_slice_unwrap({{ $b: new Uint8Array([0x78, 0x56, 0x34, 0x12]), $o: 0 }}, erased, 4);\n\
         if (u32buf[0] !== 0x12345678) throw new Error('es fallback: ' + u32buf[0].toString(16));\n\
         // Mismatched slice len > 0 with count === 0 on scaled slot must STILL throw\n\
         let threw = false;\n\
         try {{ copy_dst_len_mismatch({{ $b: src, $o: 0 }}, {{ $b: u32buf, $o: 0, $s: 4 }}, 0, 4); }}\n\
         catch (e) {{ threw = true; }}\n\
         if (!threw) throw new Error('mismatch len > 0 on scaled slot must throw');\n\
         __rt.dealloc(dst, 16, 1);\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    assert_node_ok(&script);
}
