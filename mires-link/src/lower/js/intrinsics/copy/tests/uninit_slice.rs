use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlock, RTerm, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{AbiSignature, CastKind, ConstTree, DefinitionId, Signature};
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, IntWidth, PointerForm, TransparentField, TypeId, TypeKind,
};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::{HeapPlan, TypedHeapMode};
use crate::opts::Profile;

use super::{assert_node_ok, lower_test_func, mk_desc_flex, mk_item, vdef};

fn build_uninit_slice_fixture() -> (Interns, Func) {
    let mut interns = Interns::new();
    let copy_name = interns.intern_str("copy_nonoverlapping");
    let mu_name = interns.intern_str("MaybeUninit");
    let uninit_slice_name = interns.intern_str("UninitSlice");
    let val_field_name = interns.intern_str("value");
    let inner_field_name = interns.intern_str("0");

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

    let unit = TypeId(1);
    let u8_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let ptr_const_u8 = TypeId(4);
    let ptr_mut_u8 = TypeId(5);
    let mu_u8 = TypeId(6);
    let ptr_mut_mu_u8 = TypeId(7);
    let slice_mu_u8 = TypeId(8);
    let ref_mut_slice_mu_u8 = TypeId(9);
    let ptr_mut_slice_mu_u8 = TypeId(10);
    let uninit_slice = TypeId(11);
    let ref_mut_uninit_slice = TypeId(12);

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

    let mut mu_d = mk_desc_flex(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            args: vec![u8_ty],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Union {
                name: mu_name,
                fields: mires_object::index_vec::IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(inner_field_name),
                        ty: unit,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(val_field_name),
                        ty: u8_ty,
                        offset: 0,
                    },
                ]),
                opaque: false,
            },
        },
        1,
    );
    mu_d.js.transparent = Some(TransparentField {
        field: mires_object::jir::types::FieldIdx(1),
        ty: u8_ty,
    });
    mu_d.js.peeled = u8_ty;
    mu_d.js.crosses_transparent_union = true;
    mu_d.js.byte_element = true;
    interns.types.insert(mu_d);

    interns
        .types
        .insert(mk_ptr(7, mu_u8, true, PointerForm::Slot, 4));
    let mut sl_mu_d = mk_desc_flex(8, TypeKind::Slice(mu_u8), u64::MAX);
    sl_mu_d.js.is_indirect = true;
    interns.types.insert(sl_mu_d);
    interns
        .types
        .insert(mk_ref(9, slice_mu_u8, true, PointerForm::FatSlice, 8));
    interns
        .types
        .insert(mk_ptr(10, slice_mu_u8, true, PointerForm::FatSlice, 8));

    let mut us_d = mk_desc_flex(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: uninit_slice_name,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: slice_mu_u8,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        u64::MAX,
    );
    us_d.js.is_indirect = true;
    us_d.js.transparent = Some(TransparentField {
        field: mires_object::jir::types::FieldIdx(0),
        ty: slice_mu_u8,
    });
    us_d.js.peeled = slice_mu_u8;
    interns.types.insert(us_d);
    interns
        .types
        .insert(mk_ref(12, uninit_slice, true, PointerForm::FatSlice, 8));

    let op = |result, kind| Op {
        result,
        origin: OriginId(0),
        kind,
    };
    let func = Func {
        item: mk_item(970, 0),
        sig: Signature {
            arguments: vec![ptr_const_u8, ptr_mut_mu_u8, usize_ty],
            result: unit,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(ptr_const_u8),         // v0: src
            vdef(ptr_mut_mu_u8),        // v1: dst *mut MaybeUninit<u8>
            vdef(usize_ty),             // v2: cap_rem
            vdef(ref_mut_slice_mu_u8),  // v3: SliceView(&mut [MaybeUninit<u8>])
            vdef(ref_mut_uninit_slice), // v4: Cast(Transmute) -> &mut UninitSlice
            vdef(ref_mut_uninit_slice), // v5: BorrowView([Deref]) -> &mut UninitSlice
            vdef(ptr_mut_slice_mu_u8),  // v6: RawView([Deref, Field(0)]) -> *mut [MaybeUninit<u8>]
            vdef(ptr_mut_u8),           // v7: Cast(PtrToPtr) -> *mut u8
            vdef(usize_ty),             // v8: Const(4)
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
                        kind: CastKind::Transmute,
                        v: ValueId(3),
                        from: ref_mut_slice_mu_u8,
                        to: ref_mut_uninit_slice,
                    },
                ),
                op(
                    Some(ValueId(5)),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(4)),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                ),
                op(
                    Some(ValueId(6)),
                    OpKind::RawView {
                        root: Root::Value(ValueId(5)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: slice_mu_u8,
                            },
                        ],
                        mutable: true,
                    },
                ),
                op(
                    Some(ValueId(7)),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(6),
                        from: ptr_mut_slice_mu_u8,
                        to: ptr_mut_u8,
                    },
                ),
                op(
                    Some(ValueId(8)),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 4,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                op(
                    None,
                    OpKind::Intrinsic {
                        name: copy_name,
                        types: vec![u8_ty],
                        fallback: None,
                        args: vec![ValueId(0), ValueId(7), ValueId(8)],
                        track_caller: CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };
    (interns, func)
}

#[test]
fn uninit_slice_transparent_wrapper_chain_unwraps_into_cold_fallback_and_proxy_free() {
    let (interns, func) = build_uninit_slice_fixture();
    let lower_mode = |fn_name: &str, byte_views: ByteViewPlan, heap: &HeapPlan| {
        lower_test_func(
            &interns,
            fn_name,
            &func,
            byte_views,
            heap,
            Profile::ReleaseSpeed,
        )
    };

    // 1. RawByteDerefs: hot path guards `$es === undefined` and defers `slice_from_parts` +
    //    `byte_slice_ref` into the cold fallback past `if (`.
    let js_raw = lower_mode(
        "copy_uninit_raw",
        ByteViewPlan::RawByteDerefs,
        &HeapPlan::default(),
    );
    assert!(
        js_raw.contains(".$es === undefined"),
        "UninitSlice dst must guard `$es === undefined` on hot path:\n{js_raw}"
    );
    let if_pos = js_raw.find("if (").expect("must emit fast-path if");
    let sfp_pos = js_raw
        .find("__rt.slice_from_parts(")
        .expect("cold fallback must retain slice_from_parts");
    assert!(
        sfp_pos > if_pos,
        "UninitSlice slice_from_parts must be deferred past `if (`:\n{js_raw}"
    );
    if let Some(bsr_pos) = js_raw.find("__rt.byte_slice_ref(") {
        assert!(
            bsr_pos > if_pos,
            "UninitSlice byte_slice_ref must be deferred past `if (`:\n{js_raw}"
        );
    }

    // 2. ProxyFree + unregistered typed heap: `unwrap_copy_slice_view_arg` unwraps completely.
    let typed_heap = HeapPlan::default().with_typed_heap_mode(TypedHeapMode::Unregistered);
    let js_proxy_free = lower_mode(
        "copy_uninit_pf",
        ByteViewPlan::ProxyFreeElideScalar,
        &typed_heap,
    );
    assert!(
        !js_proxy_free.contains("__rt.sfp(") && !js_proxy_free.contains("__rt.slice_from_parts("),
        "ProxyFree UninitSlice must unwrap slice view completely:\n{js_proxy_free}"
    );

    // 3. Execute RawByteDerefs lowered code in Node (fast path + `$es` fallback).
    let script = format!(
        "{shim}\n{js_raw}\n\
         const dst = __rt.t_alloc_ta_blk(16, 0);\n\
         const src = new Uint8Array([0x11, 0x22, 0x33, 0x44]);\n\
         copy_uninit_raw({{ $b: src, $o: 0 }}, {{ $b: dst.$b, $o: 4 }}, 12);\n\
         if (dst.$b[4] !== 0x11 || dst.$b[5] !== 0x22 || dst.$b[6] !== 0x33 || dst.$b[7] !== 0x44)\n\
           throw new Error('uninit fast path mismatch');\n\
         const u32buf = new Uint32Array(2);\n\
         const erased = __rt.erase({{ $b: u32buf, $o: 0 }}, 4, 'u32');\n\
         copy_uninit_raw({{ $b: new Uint8Array([0x78, 0x56, 0x34, 0x12]), $o: 0 }}, erased, 8);\n\
         if (u32buf[0] !== 0x12345678) throw new Error('uninit es fallback: ' + u32buf[0].toString(16));\n\
         __rt.dealloc(dst, 16, 1);\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    assert_node_ok(&script);
}
