use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use mires_jir_ssa::repr::{Func, FuncBuilder, OpKind, RCallee, RTerm};
use mires_object::index_vec::IndexVec;
use mires_object::item::{
    AllocatorProvider, ItemKind, ItemMap, ItemSummary, JsName, Linkage, OptimizationInfo,
};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
use mires_object::jir::semantic::{
    AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId,
    FnBody, ItemId, Signature,
};
use mires_object::jir::types::{IntWidth, PointerForm, TypeId, TypeKind};

use crate::analysis::byte_views::{ByteViewMode, ByteViewPlan};
use crate::analysis::heap::{HeapPlan, World2Mode};
use crate::analysis::ptr_world::{analyze_ptr_world, PtrSkipContext, PtrWorldSolveConfig};
use crate::item::{LinkItem, LinkJir};
use crate::lower::js::{host, unsize};
use crate::lower::{LowerInput, StrWireRepr};
use crate::opts::{Opts, Profile};

use super::{assert_node_ok, mk_desc, mk_item};

const O: OriginId = OriginId(0);

struct BoolCopyFixture {
    interns: Interns,
    copy_sym: StrId,
    copy_nonoverlap_sym: StrId,
    vol_copy_sym: StrId,
    vol_copy_nonoverlap_sym: StrId,
    typed_swap_sym: StrId,
    write_bytes_sym: StrId,
    alloc_sym: StrId,
    mixed_copy_sym: StrId,
    unit: TypeId,
    u8_ty: TypeId,
    i8_ty: TypeId,
    bool_ty: TypeId,
    usize_ty: TypeId,
    ptr_const_u8: TypeId,
    ptr_mut_u8: TypeId,
    ptr_const_i8: TypeId,
    ptr_mut_i8: TypeId,
    ptr_const_bool: TypeId,
    ptr_mut_bool: TypeId,
}

fn build_bool_fixture() -> BoolCopyFixture {
    let mut interns = Interns::new();
    let copy_sym = interns.intern_str("copy");
    let copy_nonoverlap_sym = interns.intern_str("copy_nonoverlapping");
    let vol_copy_sym = interns.intern_str("volatile_copy_memory");
    let vol_copy_nonoverlap_sym = interns.intern_str("volatile_copy_nonoverlapping_memory");
    let typed_swap_sym = interns.intern_str("typed_swap_nonoverlapping");
    let write_bytes_sym = interns.intern_str("write_bytes");
    let alloc_sym = interns.intern_str("__rust_alloc");
    let mixed_copy_sym = interns.intern_str("mixed_copy");

    let unit = TypeId(1);
    let u8_ty = TypeId(2);
    let i8_ty = TypeId(3);
    let bool_ty = TypeId(4);
    let usize_ty = TypeId(5);
    let ptr_const_u8 = TypeId(6);
    let ptr_mut_u8 = TypeId(7);
    let ptr_const_i8 = TypeId(8);
    let ptr_mut_i8 = TypeId(9);
    let ptr_const_bool = TypeId(10);
    let ptr_mut_bool = TypeId(11);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W8,
        },
        1,
    ));
    interns.types.insert(mk_desc(4, TypeKind::Bool, 1));
    interns.types.insert(mk_desc(
        5,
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
    interns.types.insert(mk_ptr(6, u8_ty, false));
    interns.types.insert(mk_ptr(7, u8_ty, true));
    interns.types.insert(mk_ptr(8, i8_ty, false));
    interns.types.insert(mk_ptr(9, i8_ty, true));
    interns.types.insert(mk_ptr(10, bool_ty, false));
    interns.types.insert(mk_ptr(11, bool_ty, true));

    BoolCopyFixture {
        interns,
        copy_sym,
        copy_nonoverlap_sym,
        vol_copy_sym,
        vol_copy_nonoverlap_sym,
        typed_swap_sym,
        write_bytes_sym,
        alloc_sym,
        mixed_copy_sym,
        unit,
        u8_ty,
        i8_ty,
        bool_ty,
        usize_ty,
        ptr_const_u8,
        ptr_mut_u8,
        ptr_const_i8,
        ptr_mut_i8,
        ptr_const_bool,
        ptr_mut_bool,
    }
}

fn lower_with_opts(
    interns: &Interns,
    fn_name: &str,
    func: &Func,
    opts: &Opts,
    heap: &HeapPlan,
) -> String {
    let body = Body::Function(FnBody {
        item: func.item,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: func.sig.clone(),
    });
    let summary = ItemSummary::synthetic_available(JsName::from(fn_name), Some(func.item));
    let js_name = JsName::new(fn_name.to_owned());
    let items = host::ItemIndex::new();
    let vtables = unsize::VtableIndex::new();
    let plans = crate::lower::WholeProgramPlans {
        items: &items,
        drop_glue: host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views: ByteViewPlan::default(),
        heap,
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &js_name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns,
        table: &interns.types,
        opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: StrWireRepr::Bytes,
        origin_object: None,
        plans: &plans,
        ascii: None,
    };
    let verified = func
        .clone()
        .into_verified::<mires_jir_ssa::repr::PreAbi>(input.table)
        .expect("valid func");
    mires_jsast::jsast::stmt_to_string(
        &crate::lower::lower_func_probe(&input, &verified)
            .expect("lower")
            .decl,
    )
}

fn sig(args: Vec<TypeId>, result: TypeId) -> Signature {
    Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    }
}

fn build_ptr_swap_via_bool(
    f: &BoolCopyFixture,
    item: ItemId,
    x_ty: TypeId,
    y_ty: TypeId,
    volatile: bool,
) -> Func {
    let mut b = FuncBuilder::new(item, sig(vec![x_ty, y_ty, f.ptr_mut_bool], f.unit));
    let e = FuncBuilder::ENTRY;
    let x_raw = b.param(x_ty, O);
    let y_raw = b.param(y_ty, O);
    let tmp_mut = b.param(f.ptr_mut_bool, O);

    let x_bool = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: x_raw,
            from: x_ty,
            to: f.ptr_mut_bool,
        },
        f.ptr_mut_bool,
        O,
    );
    let y_bool = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: y_raw,
            from: y_ty,
            to: f.ptr_mut_bool,
        },
        f.ptr_mut_bool,
        O,
    );
    let x_const = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: x_bool,
            from: f.ptr_mut_bool,
            to: f.ptr_const_bool,
        },
        f.ptr_const_bool,
        O,
    );
    let y_const = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: y_bool,
            from: f.ptr_mut_bool,
            to: f.ptr_const_bool,
        },
        f.ptr_const_bool,
        O,
    );
    let tmp_const = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: tmp_mut,
            from: f.ptr_mut_bool,
            to: f.ptr_const_bool,
        },
        f.ptr_const_bool,
        O,
    );
    let one = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        f.usize_ty,
        O,
    );
    if volatile {
        b.effect(
            e,
            OpKind::Intrinsic {
                name: f.vol_copy_nonoverlap_sym,
                types: vec![f.bool_ty],
                fallback: None,
                args: vec![tmp_mut, x_const, one],
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.effect(
            e,
            OpKind::Intrinsic {
                name: f.vol_copy_sym,
                types: vec![f.bool_ty],
                fallback: None,
                args: vec![x_bool, y_const, one],
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.effect(
            e,
            OpKind::Intrinsic {
                name: f.vol_copy_nonoverlap_sym,
                types: vec![f.bool_ty],
                fallback: None,
                args: vec![y_bool, tmp_const, one],
                track_caller: CallerLocation::None,
            },
            O,
        );
    } else {
        b.effect(
            e,
            OpKind::Intrinsic {
                name: f.copy_nonoverlap_sym,
                types: vec![f.bool_ty],
                fallback: None,
                args: vec![x_const, tmp_mut, one],
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.effect(
            e,
            OpKind::Intrinsic {
                name: f.copy_sym,
                types: vec![f.bool_ty],
                fallback: None,
                args: vec![y_const, x_bool, one],
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.effect(
            e,
            OpKind::Intrinsic {
                name: f.copy_nonoverlap_sym,
                types: vec![f.bool_ty],
                fallback: None,
                args: vec![tmp_const, y_bool, one],
                track_caller: CallerLocation::None,
            },
            O,
        );
    }
    b.terminate(e, RTerm::Return(None));
    b.finish()
}

fn build_copy_n_u8_as_bool(f: &BoolCopyFixture, item: ItemId) -> Func {
    let mut b = FuncBuilder::new(
        item,
        sig(vec![f.ptr_const_u8, f.ptr_mut_u8, f.usize_ty], f.unit),
    );
    let e = FuncBuilder::ENTRY;
    let src_u8 = b.param(f.ptr_const_u8, O);
    let dst_u8 = b.param(f.ptr_mut_u8, O);
    let count = b.param(f.usize_ty, O);
    let src_b = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: src_u8,
            from: f.ptr_const_u8,
            to: f.ptr_const_bool,
        },
        f.ptr_const_bool,
        O,
    );
    let dst_b = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: dst_u8,
            from: f.ptr_mut_u8,
            to: f.ptr_mut_bool,
        },
        f.ptr_mut_bool,
        O,
    );
    b.effect(
        e,
        OpKind::Intrinsic {
            name: f.copy_sym,
            types: vec![f.bool_ty],
            fallback: None,
            args: vec![src_b, dst_b, count],
            track_caller: CallerLocation::None,
        },
        O,
    );
    b.terminate(e, RTerm::Return(None));
    b.finish()
}

fn build_copy_u8_to_bool_one(f: &BoolCopyFixture, item: ItemId) -> Func {
    let mut b = FuncBuilder::new(item, sig(vec![f.ptr_const_u8, f.ptr_mut_bool], f.unit));
    let e = FuncBuilder::ENTRY;
    let src_u8 = b.param(f.ptr_const_u8, O);
    let dst_b = b.param(f.ptr_mut_bool, O);
    let src_b = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: src_u8,
            from: f.ptr_const_u8,
            to: f.ptr_const_bool,
        },
        f.ptr_const_bool,
        O,
    );
    let one = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        f.usize_ty,
        O,
    );
    b.effect(
        e,
        OpKind::Intrinsic {
            name: f.copy_nonoverlap_sym,
            types: vec![f.bool_ty],
            fallback: None,
            args: vec![src_b, dst_b, one],
            track_caller: CallerLocation::None,
        },
        O,
    );
    b.terminate(e, RTerm::Return(None));
    b.finish()
}

fn build_roundtrip_bool_slot_via_bytes(
    f: &BoolCopyFixture,
    item: ItemId,
    byte_ty: TypeId,
    ptr_mut_byte: TypeId,
    ptr_const_byte: TypeId,
) -> Func {
    let mut b = FuncBuilder::new(item, sig(vec![f.ptr_mut_bool, byte_ty], byte_ty));
    let e = FuncBuilder::ENTRY;
    let slot = b.param(f.ptr_mut_bool, O);
    let val = b.param(byte_ty, O);
    let as_mut_byte = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: slot,
            from: f.ptr_mut_bool,
            to: ptr_mut_byte,
        },
        ptr_mut_byte,
        O,
    );
    b.effect(
        e,
        OpKind::StoreThrough {
            ptr: as_mut_byte,
            v: val,
        },
        O,
    );
    let as_const_byte = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: slot,
            from: f.ptr_mut_bool,
            to: ptr_const_byte,
        },
        ptr_const_byte,
        O,
    );
    let out = b.op(e, OpKind::Deref(as_const_byte), byte_ty, O);
    b.terminate(e, RTerm::Return(Some(out)));
    b.finish()
}

#[test]
fn ptr_swap_and_copy_through_mut_bool_preserve_raw_bytes_across_all_profiles() {
    let f = build_bool_fixture();
    let swap_u8 = build_ptr_swap_via_bool(&f, mk_item(1, 0), f.ptr_mut_u8, f.ptr_mut_u8, false);
    let swap_i8 = build_ptr_swap_via_bool(&f, mk_item(2, 0), f.ptr_mut_i8, f.ptr_mut_i8, false);
    let swap_mix = build_ptr_swap_via_bool(&f, mk_item(3, 0), f.ptr_mut_i8, f.ptr_mut_u8, false);
    let swap_vol = build_ptr_swap_via_bool(&f, mk_item(4, 0), f.ptr_mut_u8, f.ptr_mut_u8, true);
    let copy_n = build_copy_n_u8_as_bool(&f, mk_item(5, 0));
    let copy_to_bool = build_copy_u8_to_bool_one(&f, mk_item(6, 0));
    let rt_u8 = build_roundtrip_bool_slot_via_bytes(
        &f,
        mk_item(7, 0),
        f.u8_ty,
        f.ptr_mut_u8,
        f.ptr_const_u8,
    );
    let rt_i8 = build_roundtrip_bool_slot_via_bytes(
        &f,
        mk_item(8, 0),
        f.i8_ty,
        f.ptr_mut_i8,
        f.ptr_const_i8,
    );

    let heap = HeapPlan::default();
    let shim = mires_runtime::runtime_shim::SHIM;
    let profiles: &[(&str, Opts)] = &[
        ("dev", Opts::for_profile(Profile::Dev)),
        ("release-fast", Opts::for_profile(Profile::ReleaseFast)),
        ("release-speed", Opts::for_profile(Profile::ReleaseSpeed)),
        ("release-size", Opts::for_profile(Profile::ReleaseSize)),
    ];

    for (label, opts) in profiles {
        let js_swap_u8 = lower_with_opts(&f.interns, "swap_u8", &swap_u8, opts, &heap);
        let js_swap_i8 = lower_with_opts(&f.interns, "swap_i8", &swap_i8, opts, &heap);
        let js_swap_mix = lower_with_opts(&f.interns, "swap_mix", &swap_mix, opts, &heap);
        let js_swap_vol = lower_with_opts(&f.interns, "swap_vol", &swap_vol, opts, &heap);
        let js_copy_n = lower_with_opts(&f.interns, "copy_n", &copy_n, opts, &heap);
        let js_copy_to_bool =
            lower_with_opts(&f.interns, "copy_to_bool", &copy_to_bool, opts, &heap);
        let js_rt_u8 = lower_with_opts(&f.interns, "rt_u8", &rt_u8, opts, &heap);
        let js_rt_i8 = lower_with_opts(&f.interns, "rt_i8", &rt_i8, opts, &heap);

        let script = format!(
            "{shim}\n\
             {js_swap_u8}\n\
             {js_swap_i8}\n\
             {js_swap_mix}\n\
             {js_swap_vol}\n\
             {js_copy_n}\n\
             {js_copy_to_bool}\n\
             {js_rt_u8}\n\
             {js_rt_i8}\n\
             const eq = (a, b, msg) => {{ if (a !== b) throw new Error('[{label}] ' + msg + ': got ' + String(a) + ' (' + typeof a + '), want ' + String(b)); }};\n\
             const a = __rt.box(5), b = __rt.box(6);\n\
             swap_u8(a, b, __rt.box(undefined));\n\
             eq(a.$b[0], 6, 'boxed u8 a'); eq(b.$b[0], 5, 'boxed u8 b');\n\
             const z = __rt.box(0), o = __rt.box(1);\n\
             swap_u8(z, o, __rt.box(undefined));\n\
             eq(z.$b[0], 1, 'boxed u8 0->1'); eq(o.$b[0], 0, 'boxed u8 1->0');\n\
             const u8 = new Uint8Array([5, 6, 7, 8]);\n\
             swap_u8({{ $b: u8, $o: 0 }}, {{ $b: u8, $o: 1 }}, __rt.box(undefined));\n\
             eq(u8[0], 6, 'u8[0]'); eq(u8[1], 5, 'u8[1]');\n\
             swap_vol({{ $b: u8, $o: 0 }}, {{ $b: u8, $o: 1 }}, __rt.box(undefined));\n\
             eq(u8[0], 5, 'vol u8[0]'); eq(u8[1], 6, 'vol u8[1]');\n\
             copy_n({{ $b: u8, $o: 0 }}, {{ $b: u8, $o: 1 }}, 3);\n\
             eq(u8.join(','), '5,5,6,7', 'overlap u8 copy_n');\n\
             const st = {{ x: 5, y: 6 }};\n\
             swap_u8({{ $b: st, $o: 'x', $f: 1 }}, {{ $b: st, $o: 'y', $f: 1 }}, __rt.box(undefined));\n\
             eq(st.x, 6, 'field x'); eq(st.y, 5, 'field y');\n\
             const ia = __rt.box(-5), ib = __rt.box(127);\n\
             swap_i8(ia, ib, __rt.box(undefined));\n\
             eq(ia.$b[0], 127, 'boxed i8 a'); eq(ib.$b[0], -5, 'boxed i8 b');\n\
             const i8 = new Int8Array([-5, 127]);\n\
             swap_i8({{ $b: i8, $o: 0 }}, {{ $b: i8, $o: 1 }}, __rt.box(undefined));\n\
             eq(i8[0], 127, 'i8[0]'); eq(i8[1], -5, 'i8[1]');\n\
             const ms = __rt.box(-5), mu = __rt.box(250);\n\
             swap_mix(ms, mu, __rt.box(undefined));\n\
             eq(ms.$b[0], -6, 'mix i8'); eq(mu.$b[0], 251, 'mix u8');\n\
             const dstB1 = __rt.box(false), dstB0 = __rt.box(true);\n\
             copy_to_bool(__rt.box(1), dstB1);\n\
             copy_to_bool(__rt.box(0), dstB0);\n\
             eq(dstB1.$b[0], true, 'genuine true'); eq(dstB0.$b[0], false, 'genuine false');\n\
             const muSlot = __rt.box(undefined);\n\
             eq(rt_u8(muSlot, 5), 5, 'MaybeUninit<bool> via u8');\n\
             eq(rt_i8(muSlot, -5), -5, 'MaybeUninit<bool> via i8');\n\
             eq(rt_u8(muSlot, 1), 1, 'MaybeUninit<bool> 1 via u8');\n\
             eq(muSlot.$b[0], true, 'MaybeUninit<bool> 1 stored as strict true');\n\
             console.log('OK');\n"
        );
        assert_node_ok(&script);
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end JIR-to-Node fixture covering World-2 typed_swap, straddling W2/W1 copy, and write_bytes on bool"
)]
fn world2_typed_swap_straddling_copy_and_write_bytes_on_bool_preserve_raw_bytes() {
    let f = build_bool_fixture();

    // 1. World-2 linear `typed_swap_nonoverlapping::<bool>` (allocates in W2, stores 5 & 6,
    //    swaps as `*mut bool`, returns byte 0).
    let w2_swap_item = mk_item(20, 0);
    let w2_swap = {
        let mut b = FuncBuilder::new(w2_swap_item, sig(vec![], f.u8_ty));
        let e = FuncBuilder::ENTRY;
        let sz = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 8,
                width: IntWidth::W32,
            }),
            f.usize_ty,
            O,
        );
        let align = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            f.usize_ty,
            O,
        );
        let p = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 99,
                    },
                    symbol: f.alloc_sym,
                },
                args: vec![sz, align],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            f.ptr_mut_u8,
            O,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            f.usize_ty,
            O,
        );
        let p1 = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: p,
                r: one,
                ty: f.ptr_mut_u8,
            },
            f.ptr_mut_u8,
            O,
        );
        let five = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 5,
                width: IntWidth::W8,
            }),
            f.u8_ty,
            O,
        );
        let six = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 6,
                width: IntWidth::W8,
            }),
            f.u8_ty,
            O,
        );
        b.effect(e, OpKind::StoreThrough { ptr: p, v: five }, O);
        b.effect(e, OpKind::StoreThrough { ptr: p1, v: six }, O);
        let pb0 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p,
                from: f.ptr_mut_u8,
                to: f.ptr_mut_bool,
            },
            f.ptr_mut_bool,
            O,
        );
        let pb1 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p1,
                from: f.ptr_mut_u8,
                to: f.ptr_mut_bool,
            },
            f.ptr_mut_bool,
            O,
        );
        b.effect(
            e,
            OpKind::Intrinsic {
                name: f.typed_swap_sym,
                types: vec![f.bool_ty],
                fallback: None,
                args: vec![pb0, pb1],
                track_caller: CallerLocation::None,
            },
            O,
        );
        let out = b.op(e, OpKind::Deref(p), f.u8_ty, O);
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
    };

    // 2. MixedStraddling `copy_nonoverlapping::<bool>` (copies W2 alloc -> caller World-1 ptr).
    let mixed_copy_item = mk_item(21, 0);
    let mixed_copy = {
        let mut b = FuncBuilder::new(mixed_copy_item, sig(vec![f.ptr_mut_bool, f.u8_ty], f.unit));
        let e = FuncBuilder::ENTRY;
        let dst_w1 = b.param(f.ptr_mut_bool, O);
        let byte_in = b.param(f.u8_ty, O);
        let sz = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            f.usize_ty,
            O,
        );
        let align = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            f.usize_ty,
            O,
        );
        let p = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 99,
                    },
                    symbol: f.alloc_sym,
                },
                args: vec![sz, align],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            f.ptr_mut_u8,
            O,
        );
        b.effect(e, OpKind::StoreThrough { ptr: p, v: byte_in }, O);
        let p_bool = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p,
                from: f.ptr_mut_u8,
                to: f.ptr_const_bool,
            },
            f.ptr_const_bool,
            O,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            f.usize_ty,
            O,
        );
        b.effect(
            e,
            OpKind::Intrinsic {
                name: f.copy_nonoverlap_sym,
                types: vec![f.bool_ty],
                fallback: None,
                args: vec![p_bool, dst_w1, one],
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.terminate(e, RTerm::Return(None));
        b.finish()
    };

    // 3. `write_bytes::<bool>` with dynamic byte preserves 0->false, 1->true, 5->5.
    let wb_item = mk_item(22, 0);
    let wb_dyn = {
        let mut b = FuncBuilder::new(
            wb_item,
            sig(vec![f.ptr_mut_bool, f.u8_ty, f.usize_ty], f.unit),
        );
        let e = FuncBuilder::ENTRY;
        let dst = b.param(f.ptr_mut_bool, O);
        let byte = b.param(f.u8_ty, O);
        let n = b.param(f.usize_ty, O);
        b.effect(
            e,
            OpKind::Intrinsic {
                name: f.write_bytes_sym,
                types: vec![f.bool_ty],
                fallback: None,
                args: vec![dst, byte, n],
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.terminate(e, RTerm::Return(None));
        b.finish()
    };

    let interns_arc = Arc::new(f.interns);
    let mk_link_item = |name: &str, func: &Func| -> (JsName, LinkItem) {
        let fname = JsName::from(name);
        let fb = FnBody {
            item: func.item,
            signature: func.sig.clone(),
            semantic: BodySemantic::Ordinary,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
        };
        let summary = ItemSummary::synthetic_available(fname.clone(), Some(func.item));
        let item = LinkItem {
            name: fname.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: OptimizationInfo::default(),
            allocator_provider: AllocatorProvider::Default,
            synthesized: None,
            jir: LinkJir::from_decoded(
                summary,
                Body::Function(fb),
                OriginTable::empty(StrId(0)),
                Arc::clone(&interns_arc),
            ),
        };
        (fname, item)
    };

    let mut items = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    let (w2_k, w2_item) = mk_link_item("w2_swap", &w2_swap);
    items.insert(w2_k.clone(), w2_item);
    funcs.insert(w2_k, Ok(w2_swap.clone()));
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let ptr_plan = analyze_ptr_world(
        &items,
        &funcs,
        &reach,
        &BTreeSet::new(),
        &PtrSkipContext::baseline(),
        PtrWorldSolveConfig::from_modes(
            true,
            true,
            World2Mode::Active { all_raw: true },
            ByteViewMode::RawByteDerefs,
            true,
            false,
        ),
    );
    let mut heap = HeapPlan::default();
    heap.set_ptr_world(ptr_plan);

    // Separate plan with `all_raw: true` and a stack-local cell passed to `mixed_copy` so the
    // analyzer classifies `mixed_copy`'s `copy_nonoverlapping::<bool>` as `MixedStraddling`.
    let mixed_caller_item = mk_item(23, 0);
    let mixed_caller = {
        let mut b = FuncBuilder::new(mixed_caller_item, sig(vec![], f.unit));
        let e = FuncBuilder::ENTRY;
        let cell = b.cell(f.bool_ty, true, O);
        b.effect(e, OpKind::CellAlloc(cell), O);
        let local_ptr = b.op(
            e,
            OpKind::RawView {
                root: mires_jir_ssa::repr::Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            f.ptr_mut_bool,
            O,
        );
        let five = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 5,
                width: IntWidth::W8,
            }),
            f.u8_ty,
            O,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mixed_copy_item,
                    link_name: f.mixed_copy_sym,
                },
                args: vec![local_ptr, five],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.terminate(e, RTerm::Return(None));
        b.finish()
    };
    let mut mixed_items = BTreeMap::new();
    let mut mixed_funcs = BTreeMap::new();
    for (name, func) in [("mixed_copy", &mixed_copy), ("mixed_caller", &mixed_caller)] {
        let (k, item) = mk_link_item(name, func);
        mixed_items.insert(k.clone(), item);
        mixed_funcs.insert(k, Ok(func.clone()));
    }
    let mixed_reach: BTreeSet<JsName> = mixed_items.keys().cloned().collect();
    let mixed_ptr_plan = analyze_ptr_world(
        &mixed_items,
        &mixed_funcs,
        &mixed_reach,
        &BTreeSet::new(),
        &PtrSkipContext::baseline(),
        PtrWorldSolveConfig::from_modes(
            true,
            true,
            World2Mode::Active { all_raw: true },
            ByteViewMode::RawByteDerefs,
            true,
            false,
        ),
    );
    let mut mixed_heap = HeapPlan::default();
    mixed_heap.set_ptr_world(mixed_ptr_plan);

    let opts = Opts::for_profile(Profile::ReleaseSpeed);
    let js_w2_swap = lower_with_opts(&interns_arc, "w2_swap", &w2_swap, &opts, &heap);
    let js_mixed_copy =
        lower_with_opts(&interns_arc, "mixed_copy", &mixed_copy, &opts, &mixed_heap);
    let js_wb_dyn = lower_with_opts(&interns_arc, "wb_dyn", &wb_dyn, &opts, &HeapPlan::default());

    assert!(
        js_w2_swap.contains("__rt._w2_u8") && !js_w2_swap.contains("!== 0"),
        "World2Linear typed_swap::<bool> must swap raw bytes in _w2_u8:\n{js_w2_swap}"
    );
    assert!(
        js_mixed_copy.contains(", -1)"),
        "MixedStraddling copy_nonoverlapping::<bool> must pass -1 bool sentinel:\n{js_mixed_copy}"
    );

    let shim = mires_runtime::runtime_shim::SHIM;
    let script = format!(
        "{shim}\n\
         const __rust_alloc = (sz, align) => __rt.w2_alloc(sz, align);\n\
         {js_w2_swap}\n\
         {js_mixed_copy}\n\
         {js_wb_dyn}\n\
         const eq = (a, b, msg) => {{ if (a !== b) throw new Error(msg + ': got ' + String(a) + ' (' + typeof a + '), want ' + String(b)); }};\n\
         eq(w2_swap(), 6, 'w2_swap returned swapped raw byte 6');\n\
         const dstBool1 = __rt.box(false);\n\
         mixed_copy(dstBool1, 1);\n\
         eq(dstBool1.$b[0], true, 'mixed_copy 1 -> strict true');\n\
         const dstBool0 = __rt.box(true);\n\
         mixed_copy(dstBool0, 0);\n\
         eq(dstBool0.$b[0], false, 'mixed_copy 0 -> strict false');\n\
         const dstU8 = __rt.box(0);\n\
         const dstU8View = __rt.unscale_1_ind(dstU8, () => false, (v) => !!v, (v) => v ? 1 : 0, 1);\n\
         mixed_copy(dstU8View, 5);\n\
         eq(dstU8.$b[0], 5, 'mixed_copy 5 -> u8 5');\n\
         const u8 = new Uint8Array([0, 0, 0]);\n\
         const uv = __rt.unscale_1_ind({{ $b: u8, $o: 0 }}, () => false, (v) => !!v, (v) => v ? 1 : 0, 1);\n\
         wb_dyn(uv, 5, 3);\n\
         eq(u8.join(','), '5,5,5', 'write_bytes::<bool> 5');\n\
         const bools = [true, false];\n\
         wb_dyn({{ $b: bools, $o: 0 }}, 0, 1);\n\
         wb_dyn({{ $b: bools, $o: 1 }}, 1, 1);\n\
         eq(bools[0], false, 'write_bytes::<bool> 0');\n\
         eq(bools[1], true, 'write_bytes::<bool> 1');\n\
         console.log('OK');\n"
    );
    assert_node_ok(&script);
}
