use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use mires_object::index_vec::IndexVec;
use mires_object::item::{ItemKind, JsName};

use crate::item::{LinkItem, Linkage as ItemLinkage};
use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    BlockTarget, Carrier, CellDef, CellId, Func, Op, OpKind, RBlock, RBlockId, RCallee, RTerm,
    Root, ValueDef, ValueId,
};
use crate::jir::semantic::{
    AbiSignature, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId,
    DirectItemRef, FnBody, ItemId, Signature, StandardOperation,
};
use crate::jir::types::{
    AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey, IntFacts, IntWidth,
    JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, StructCandidate, StructMeta,
    TransparentField, TypeDescriptor, TypeId, TypeKind, VariantDescriptor, VariantIdx,
    WireEnumRepr,
};
use crate::lower::js::host::{ItemEntry, ItemIndex};

use super::super::analyze::analyze_universal;
use super::super::commit::commit_universal_native_string_sites;
use super::super::template::{ALIGN_UNKNOWN, DEFAULT_FILL, SIGN_AWARE_ZERO_PAD_FLAG, WIDTH_FLAG};
use super::super::view::{parse_stdlib_formatter_debug_path, InlinedFormatterSelf};
use super::super::ArgFormat;

struct InlinedFmtFixture {
    interns: Interns,
    item_fmt_i32: ItemId,
    item_fmt_hex_ref: ItemId,
    item_format_inner: ItemId,
    item_spec_write_fmt: ItemId,
    sym_format_inner: StrId,
    sym_spec_write_fmt: StrId,
    t_unit: TypeId,
    t_i32: TypeId,
    t_ref_i32: TypeId,
    t_ref_u8: TypeId,
    t_raw_ref_u8: TypeId,
    t_raw_unit: TypeId,
    t_fn_i32: TypeId,
    t_fn_hex: TypeId,
    t_arg_enum: TypeId,
    t_arg: TypeId,
    t_arg_arr: TypeId,
    t_raw_arg: TypeId,
    t_raw_u8: TypeId,
    t_arguments: TypeId,
    t_ref_arguments: TypeId,
    t_wrap_ref_args: TypeId,
    t_string: TypeId,
    t_mut_ref_string: TypeId,
    t_fmt_result: TypeId,
}

fn mk_item(h: u64) -> ItemId {
    ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: h,
        },
        instantiation: 0,
    }
}

fn mk_td(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
    let is_indirect = matches!(kind, TypeKind::Adt { .. } | TypeKind::Array { .. });
    let shape = match &kind {
        TypeKind::Integer { signed, width } => JsShape::Int(IntFacts {
            signed: *signed,
            width: *width,
        }),
        _ => JsShape::Plain,
    };
    let mut js = JsFacts::plain(id);
    js.is_indirect = is_indirect;
    js.needs_clone = is_indirect;
    js.shape = shape;
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap()),
        js,
    }
}

fn assert_stdlib_formatter_debug_paths() {
    // 1. Authenticated stdlib formatter `debug_path` parsing (positive + fail-closed negative).
    assert_eq!(
        parse_stdlib_formatter_debug_path(
            "fmt::num::imp::<impl fmt::Display for i32>::fmt",
            true,
            false
        ),
        Some((
            ArgFormat::Display,
            InlinedFormatterSelf::Integer {
                signed: true,
                bits: Some(32)
            }
        ))
    );
    assert_eq!(
        parse_stdlib_formatter_debug_path(
            "fmt::num::<impl fmt::LowerHex for u32>::fmt",
            true,
            false
        ),
        Some((
            ArgFormat::LowerHex,
            InlinedFormatterSelf::Integer {
                signed: false,
                bits: Some(32)
            }
        ))
    );
    assert_eq!(
        parse_stdlib_formatter_debug_path(
            "fmt::float::<impl fmt::Display for f64>::fmt",
            true,
            false
        ),
        Some((ArgFormat::Display, InlinedFormatterSelf::F64))
    );
    assert_eq!(
        parse_stdlib_formatter_debug_path("<&T as std::fmt::LowerHex>::fmt", true, false),
        Some((ArgFormat::LowerHex, InlinedFormatterSelf::BlanketRef))
    );
    assert_eq!(
        parse_stdlib_formatter_debug_path(
            "<string::String as core::fmt::Display>::fmt",
            false,
            true
        ),
        Some((ArgFormat::Display, InlinedFormatterSelf::String))
    );
    // Fail-closed rejections: spoofed non-core/non-alloc, Debug, Octal, custom user struct.
    assert_eq!(
        parse_stdlib_formatter_debug_path(
            "fmt::num::imp::<impl fmt::Display for i32>::fmt",
            false,
            false
        ),
        None
    );
    assert_eq!(
        parse_stdlib_formatter_debug_path(
            "<string::String as core::fmt::Display>::fmt",
            false,
            false
        ),
        None
    );
    assert_eq!(
        parse_stdlib_formatter_debug_path("<i32 as core::fmt::Debug>::fmt", true, false),
        None
    );
    assert_eq!(
        parse_stdlib_formatter_debug_path("<u32 as core::fmt::Octal>::fmt", true, false),
        None
    );
    assert_eq!(
        parse_stdlib_formatter_debug_path("<MyUserType as core::fmt::Display>::fmt", true, false),
        None
    );
}

fn build_inlined_fmt_fixture() -> InlinedFmtFixture {
    let mut interns = Interns::new();
    let sym_fmt_i32 = interns.intern_str("core$fmt$num$imp$i32_display$h0123456789abcdef");
    let sym_fmt_hex_ref = interns.intern_str("core$fmt$lowerhex_ref$h0123456789abcdef");
    let sym_format_inner = interns.intern_str("alloc$fmt$format$format_inner$h0123456789abcdef");
    let sym_spec_write_fmt =
        interns.intern_str("core$fmt$Write$write_fmt$SpecWriteFmt$h0123456789abcdef");

    let item_fmt_i32 = mk_item(10);
    let item_fmt_hex_ref = mk_item(11);
    let item_format_inner = mk_item(12);
    let item_spec_write_fmt = mk_item(13);

    let t_unit = TypeId(1);
    let t_u8 = TypeId(2);
    let t_i32 = TypeId(3);
    let t_ref_i32 = TypeId(4);
    let t_ref_u8 = TypeId(5);
    let t_raw_ref_u8 = TypeId(6);
    let t_raw_unit = TypeId(7);
    let t_fn_i32 = TypeId(8);
    let t_fn_hex = TypeId(9);
    let t_arg_enum = TypeId(10);
    let t_arg = TypeId(11);
    let t_arg_arr = TypeId(12);
    let t_raw_arg = TypeId(13);
    let t_raw_u8 = TypeId(14);
    let t_arguments = TypeId(15);
    let t_ref_arguments = TypeId(16);
    let t_wrap_ref_args = TypeId(17);
    let t_string = TypeId(18);
    let t_mut_ref_string = TypeId(19);
    let t_fmt_error = TypeId(20);
    let t_fmt_result = TypeId(21);

    let mut add_ty = |td: TypeDescriptor| {
        interns.types.insert(td);
    };
    add_ty(mk_td(t_unit, TypeKind::Tuple(vec![]), 0));
    add_ty(mk_td(
        t_u8,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    ));
    add_ty(mk_td(
        t_i32,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
    ));
    add_ty(mk_td(
        t_ref_i32,
        TypeKind::Reference {
            pointee: t_i32,
            mutable: false,
        },
        4,
    ));
    add_ty(mk_td(
        t_ref_u8,
        TypeKind::Reference {
            pointee: t_u8,
            mutable: false,
        },
        4,
    ));
    add_ty(mk_td(
        t_raw_ref_u8,
        TypeKind::RawPointer {
            pointee: t_ref_u8,
            mutable: false,
        },
        4,
    ));
    add_ty(mk_td(
        t_raw_unit,
        TypeKind::RawPointer {
            pointee: t_unit,
            mutable: false,
        },
        4,
    ));
    add_ty(mk_td(
        t_fn_i32,
        TypeKind::FnDef {
            def: item_fmt_i32.definition,
            sig: crate::jir::interns::SigId(0),
            instance: Some(DirectItemRef {
                item: item_fmt_i32,
                link_name: sym_fmt_i32,
            }),
        },
        0,
    ));
    add_ty(mk_td(
        t_fn_hex,
        TypeKind::FnDef {
            def: item_fmt_hex_ref.definition,
            sig: crate::jir::interns::SigId(1),
            instance: Some(DirectItemRef {
                item: item_fmt_hex_ref,
                link_name: sym_fmt_hex_ref,
            }),
        },
        0,
    ));
    add_ty(mk_td(
        t_arg_arr,
        TypeKind::Array {
            element: t_arg,
            length: 1,
        },
        8,
    ));
    add_ty(mk_td(
        t_raw_arg,
        TypeKind::RawPointer {
            pointee: t_arg,
            mutable: false,
        },
        4,
    ));
    add_ty(mk_td(
        t_raw_u8,
        TypeKind::RawPointer {
            pointee: t_u8,
            mutable: false,
        },
        4,
    ));
    add_ty(mk_td(
        t_ref_arguments,
        TypeKind::Reference {
            pointee: t_arguments,
            mutable: false,
        },
        4,
    ));
    add_ty(mk_td(
        t_mut_ref_string,
        TypeKind::Reference {
            pointee: t_string,
            mutable: true,
        },
        4,
    ));
    drop(add_ty);

    insert_inlined_fmt_adt_types(
        &mut interns,
        InlinedAdtIds {
            t_unit,
            t_raw_unit,
            t_fn_i32,
            t_arg_enum,
            t_arg,
            t_raw_u8,
            t_raw_arg,
            t_arguments,
            t_ref_arguments,
            t_wrap_ref_args,
            t_string,
            t_fmt_error,
            t_fmt_result,
        },
    );

    InlinedFmtFixture {
        interns,
        item_fmt_i32,
        item_fmt_hex_ref,
        item_format_inner,
        item_spec_write_fmt,
        sym_format_inner,
        sym_spec_write_fmt,
        t_unit,
        t_i32,
        t_ref_i32,
        t_ref_u8,
        t_raw_ref_u8,
        t_raw_unit,
        t_fn_i32,
        t_fn_hex,
        t_arg_enum,
        t_arg,
        t_arg_arr,
        t_raw_arg,
        t_raw_u8,
        t_arguments,
        t_ref_arguments,
        t_wrap_ref_args,
        t_string,
        t_mut_ref_string,
        t_fmt_result,
    }
}

struct InlinedAdtIds {
    t_unit: TypeId,
    t_raw_unit: TypeId,
    t_fn_i32: TypeId,
    t_arg_enum: TypeId,
    t_arg: TypeId,
    t_raw_u8: TypeId,
    t_raw_arg: TypeId,
    t_arguments: TypeId,
    t_ref_arguments: TypeId,
    t_wrap_ref_args: TypeId,
    t_string: TypeId,
    t_fmt_error: TypeId,
    t_fmt_result: TypeId,
}

fn insert_inlined_fmt_adt_types(interns: &mut Interns, ids: InlinedAdtIds) {
    let s_template = interns.intern_str("template");
    let s_args = interns.intern_str("args");
    let s_ty = interns.intern_str("ty");
    let s_value = interns.intern_str("value");
    let s_formatter = interns.intern_str("formatter");
    let s_placeholder = interns.intern_str("Placeholder");
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_arg_struct = interns.intern_str("Argument");
    let s_args_struct = interns.intern_str("Arguments");
    let s_wrap = interns.intern_str("Wrap");
    let s_string = interns.intern_str("String");
    let s_f0 = interns.intern_str("_0");

    let mut arg_enum_td = mk_td(
        ids.t_arg_enum,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 50,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![VariantDescriptor {
                    name: s_placeholder,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_value),
                            ty: ids.t_raw_unit,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_formatter),
                            ty: ids.t_fn_i32,
                            offset: 4,
                        },
                    ]),
                    logical_discr: 0,
                }]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        8,
    );
    arg_enum_td.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(arg_enum_td);
    let mut arg_td = mk_td(
        ids.t_arg,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 51,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_arg_struct,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_ty),
                    ty: ids.t_arg_enum,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        8,
    );
    // Simulate single-field transparent struct peeling to `t_arg_enum` (the exact rustc 1.99 trap!).
    arg_td.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: ids.t_arg_enum,
    });
    arg_td.js.peeled = ids.t_arg_enum;
    interns.types.insert(arg_td);
    interns.types.insert(mk_td(
        ids.t_arguments,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 52,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_args_struct,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_template),
                        ty: ids.t_raw_u8,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_args),
                        ty: ids.t_raw_arg,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        8,
    ));
    interns.types.insert(mk_td(
        ids.t_wrap_ref_args,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 53,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_wrap,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: ids.t_ref_arguments,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
    ));
    let mut string_td = mk_td(
        ids.t_string,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 54,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_string,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        12,
    );
    string_td.struct_meta_mut().unwrap().candidate = StructCandidate::String;
    interns.types.insert(string_td);
    interns.types.insert(mk_td(
        ids.t_fmt_error,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 56,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_err,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        0,
    ));
    let mut res_td = mk_td(
        ids.t_fmt_result,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 55,
            },
            args: vec![ids.t_unit, ids.t_fmt_error],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: ids.t_unit,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_err,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: ids.t_fmt_error,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: Some(VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        1,
    );
    res_td.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(res_td);
}

fn build_inlined_format_inner_func(fx: &InlinedFmtFixture) -> Func {
    let mut vals = Vec::new();
    let mut add = |ty: TypeId| {
        let id = ValueId(vals.len() as u32);
        vals.push(ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        id
    };
    let op = |result, kind| Op {
        result,
        origin: OriginId(0),
        kind,
    };
    let a_x = add(fx.t_i32);
    let a_ref_x = add(fx.t_ref_i32);
    let a_erased = add(fx.t_raw_unit);
    let a_fn = add(fx.t_fn_i32);
    let a_ph = add(fx.t_arg_enum);
    let a_arg = add(fx.t_arg);
    let a_arr = add(fx.t_arg_arr);
    let a_arr_ptr = add(fx.t_raw_arg);
    let a_tmpl = add(fx.t_raw_u8);
    let a_args = add(fx.t_arguments);
    let a_ref_args = add(fx.t_ref_arguments);
    let a_wrap = add(fx.t_wrap_ref_args);
    let a_bparam = add(fx.t_wrap_ref_args);
    let a_fld = add(fx.t_ref_arguments);
    let a_deref = add(fx.t_arguments);
    let a_copy = add(fx.t_arguments);
    let a_res = add(fx.t_string);

    Func {
        item: mk_item(200),
        sig: Signature {
            arguments: vec![fx.t_i32],
            result: fx.t_string,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::from(vec![CellDef {
            ty: fx.t_i32,
            origin: OriginId(0),
            boxed: false,
            preserve_identity: false,
        }]),
        values: IndexVec::from(vals),
        blocks: IndexVec::from(vec![
            RBlock {
                params: vec![a_x],
                plain_ops: vec![
                    op(None, OpKind::CellAlloc(CellId(0))),
                    op(
                        None,
                        OpKind::CellStore {
                            cell: CellId(0),
                            v: a_x,
                        },
                    ),
                    op(
                        Some(a_ref_x),
                        OpKind::BorrowView {
                            root: Root::Cell(CellId(0)),
                            path: vec![],
                            mutable: false,
                        },
                    ),
                    op(
                        Some(a_erased),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: a_ref_x,
                            from: fx.t_ref_i32,
                            to: fx.t_raw_unit,
                        },
                    ),
                    op(Some(a_fn), OpKind::Const(ConstTree::Unit)),
                    op(
                        Some(a_ph),
                        OpKind::Aggregate {
                            ty: fx.t_arg_enum,
                            variant: 0,
                            active_field: None,
                            fields: vec![a_erased, a_fn],
                        },
                    ),
                    op(
                        Some(a_arg),
                        OpKind::Aggregate {
                            ty: fx.t_arg,
                            variant: 0,
                            active_field: None,
                            fields: vec![a_ph],
                        },
                    ),
                    op(
                        Some(a_arr),
                        OpKind::Aggregate {
                            ty: fx.t_arg_arr,
                            variant: 0,
                            active_field: None,
                            fields: vec![a_arg],
                        },
                    ),
                    op(
                        Some(a_arr_ptr),
                        OpKind::RawView {
                            root: Root::Value(a_arr),
                            path: vec![],
                            mutable: false,
                        },
                    ),
                    op(
                        Some(a_tmpl),
                        OpKind::Const(ConstTree::Aggregate(
                            [2u128, b'n' as u128, b'=' as u128, 0xc0, 0]
                                .into_iter()
                                .map(|bits| ConstTree::Scalar {
                                    bits,
                                    width: IntWidth::W8,
                                })
                                .collect(),
                        )),
                    ),
                    op(
                        Some(a_args),
                        OpKind::Aggregate {
                            ty: fx.t_arguments,
                            variant: 0,
                            active_field: None,
                            fields: vec![a_tmpl, a_arr_ptr],
                        },
                    ),
                    op(
                        Some(a_ref_args),
                        OpKind::BorrowView {
                            root: Root::Value(a_args),
                            path: vec![],
                            mutable: false,
                        },
                    ),
                    op(
                        Some(a_wrap),
                        OpKind::Aggregate {
                            ty: fx.t_wrap_ref_args,
                            variant: 0,
                            active_field: None,
                            fields: vec![a_ref_args],
                        },
                    ),
                ],
                term: RTerm::Goto(BlockTarget::new(RBlockId(1), vec![a_wrap])),
            },
            RBlock {
                params: vec![a_bparam],
                plain_ops: vec![
                    op(
                        Some(a_fld),
                        OpKind::Field {
                            base: a_bparam,
                            variant: None,
                            field: 0,
                        },
                    ),
                    op(Some(a_deref), OpKind::Deref(a_fld)),
                    op(Some(a_copy), OpKind::Copy(a_deref)),
                    op(
                        Some(a_res),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: fx.item_format_inner,
                                link_name: fx.sym_format_inner,
                            },
                            args: vec![a_copy],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                ],
                term: RTerm::Return(Some(a_res)),
            },
        ]),
    }
}

fn build_inlined_spec_write_fmt_func(fx: &InlinedFmtFixture) -> Func {
    let mut vals = Vec::new();
    let mut add = |ty: TypeId| {
        let id = ValueId(vals.len() as u32);
        vals.push(ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        id
    };
    let op = |result, kind| Op {
        result,
        origin: OriginId(0),
        kind,
    };
    let b_out = add(fx.t_mut_ref_string);
    let b_raw_cell = add(fx.t_raw_ref_u8);
    let b_erased = add(fx.t_raw_unit);
    let b_fn = add(fx.t_fn_hex);
    let b_ph = add(fx.t_arg_enum);
    let b_arg = add(fx.t_arg);
    let b_arr = add(fx.t_arg_arr);
    let b_arr_ptr = add(fx.t_raw_arg);
    let b_tmpl = add(fx.t_raw_u8);
    let b_args = add(fx.t_arguments);
    let b_res = add(fx.t_fmt_result);
    let mut tmpl_hex = vec![0xc3u8];
    tmpl_hex.extend_from_slice(
        &(DEFAULT_FILL | ALIGN_UNKNOWN | SIGN_AWARE_ZERO_PAD_FLAG | WIDTH_FLAG).to_le_bytes(),
    );
    tmpl_hex.extend_from_slice(&2u16.to_le_bytes());
    tmpl_hex.push(0);

    Func {
        item: mk_item(201),
        sig: Signature {
            arguments: vec![fx.t_mut_ref_string],
            result: fx.t_fmt_result,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::from(vec![CellDef {
            ty: fx.t_ref_u8,
            origin: OriginId(0),
            boxed: false,
            preserve_identity: false,
        }]),
        values: IndexVec::from(vals),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![b_out],
            plain_ops: vec![
                op(None, OpKind::CellAlloc(CellId(0))),
                op(
                    Some(b_raw_cell),
                    OpKind::RawView {
                        root: Root::Cell(CellId(0)),
                        path: vec![],
                        mutable: false,
                    },
                ),
                op(
                    Some(b_erased),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: b_raw_cell,
                        from: fx.t_raw_ref_u8,
                        to: fx.t_raw_unit,
                    },
                ),
                op(Some(b_fn), OpKind::Const(ConstTree::Unit)),
                op(
                    Some(b_ph),
                    OpKind::Aggregate {
                        ty: fx.t_arg_enum,
                        variant: 0,
                        active_field: None,
                        fields: vec![b_erased, b_fn],
                    },
                ),
                op(
                    Some(b_arg),
                    OpKind::Aggregate {
                        ty: fx.t_arg,
                        variant: 0,
                        active_field: None,
                        fields: vec![b_ph],
                    },
                ),
                op(
                    Some(b_arr),
                    OpKind::Aggregate {
                        ty: fx.t_arg_arr,
                        variant: 0,
                        active_field: None,
                        fields: vec![b_arg],
                    },
                ),
                op(
                    Some(b_arr_ptr),
                    OpKind::RawView {
                        root: Root::Value(b_arr),
                        path: vec![],
                        mutable: false,
                    },
                ),
                op(
                    Some(b_tmpl),
                    OpKind::Const(ConstTree::Aggregate(
                        tmpl_hex
                            .into_iter()
                            .map(|b| ConstTree::Scalar {
                                bits: u128::from(b),
                                width: IntWidth::W8,
                            })
                            .collect(),
                    )),
                ),
                op(
                    Some(b_args),
                    OpKind::Aggregate {
                        ty: fx.t_arguments,
                        variant: 0,
                        active_field: None,
                        fields: vec![b_tmpl, b_arr_ptr],
                    },
                ),
                op(
                    Some(b_res),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: fx.item_spec_write_fmt,
                            link_name: fx.sym_spec_write_fmt,
                        },
                        args: vec![b_out, b_args],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            term: RTerm::Return(Some(b_res)),
        }]),
    }
}

fn build_inlined_fmt_tables(
    fx: &InlinedFmtFixture,
    name_a: &JsName,
    name_b: &JsName,
) -> (BTreeMap<JsName, LinkItem>, ItemIndex) {
    let mk_link_item = |sym: &str, debug_path: &str, item_id: ItemId, ins: Interns| {
        let body = Body::Function(FnBody {
            item: item_id,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![],
                result: fx.t_unit,
                abi: AbiSignature::default(),
            },
        });
        let jir = crate::item::LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(JsName::from(sym), Some(item_id)),
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            Arc::new(ins),
        );
        LinkItem {
            name: JsName::new(sym.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: ItemLinkage::internal(),
            debug_path: debug_path.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        }
    };

    let mut table = BTreeMap::new();
    table.insert(
        name_a.clone(),
        mk_link_item(
            "fn_format_inner",
            "fn_format_inner",
            mk_item(200),
            fx.interns.clone(),
        ),
    );
    table.insert(
        name_b.clone(),
        mk_link_item(
            "fn_write_hex",
            "fn_write_hex",
            mk_item(201),
            fx.interns.clone(),
        ),
    );
    for (sym, path, id) in [
        (
            "core$fmt$num$imp$i32_display$h0123456789abcdef",
            "fmt::num::imp::<impl fmt::Display for i32>::fmt",
            fx.item_fmt_i32,
        ),
        (
            "core$fmt$lowerhex_ref$h0123456789abcdef",
            "<&T as std::fmt::LowerHex>::fmt",
            fx.item_fmt_hex_ref,
        ),
        (
            "alloc$fmt$format$format_inner$h0123456789abcdef",
            "fmt::format::format_inner",
            fx.item_format_inner,
        ),
        (
            "core$fmt$Write$write_fmt$SpecWriteFmt$h0123456789abcdef",
            "<&mut W as std::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt",
            fx.item_spec_write_fmt,
        ),
    ] {
        table.insert(
            JsName::new(sym.to_owned()),
            mk_link_item(sym, path, id, Interns::new()),
        );
    }

    let mut items = ItemIndex::new();
    for (id, sym, arity, is_core) in [
        (
            fx.item_fmt_i32,
            "core$fmt$num$imp$i32_display$h0123456789abcdef",
            2,
            true,
        ),
        (
            fx.item_fmt_hex_ref,
            "core$fmt$lowerhex_ref$h0123456789abcdef",
            2,
            true,
        ),
        (
            fx.item_format_inner,
            "alloc$fmt$format$format_inner$h0123456789abcdef",
            1,
            false,
        ),
        (
            fx.item_spec_write_fmt,
            "core$fmt$Write$write_fmt$SpecWriteFmt$h0123456789abcdef",
            2,
            true,
        ),
    ] {
        items.insert(
            id,
            ItemEntry {
                name: sym.to_owned(),
                params: Some(arity),
                result: None,
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
    }
    (table, items)
}

#[test]
fn v7_track_7a_parse_stdlib_formatter_paths_and_inlined_format_inner_write_fmt() {
    assert_stdlib_formatter_debug_paths();

    // 2. End-to-end MIR-inlined `format_inner` (with BorrowView -> Aggregate -> Goto ->
    // block_param -> Field(0) -> Deref -> Copy) + MIR-inlined `SpecWriteFmt::spec_write_fmt`
    // (with `RawView(Root::Cell, [], mut: false)` + `<&T as std::fmt::LowerHex>::fmt`).
    let fx = build_inlined_fmt_fixture();
    let func_a = build_inlined_format_inner_func(&fx);
    let func_b = build_inlined_spec_write_fmt_func(&fx);
    let name_a = JsName::new("fn_format_inner".to_owned());
    let name_b = JsName::new("fn_write_hex".to_owned());
    let (table, items) = build_inlined_fmt_tables(&fx, &name_a, &name_b);

    let sites_a = analyze_universal(&func_a, &fx.interns, &table, &items);
    let sites_b = analyze_universal(&func_b, &fx.interns, &table, &items);
    assert_eq!(
        sites_a.len(),
        1,
        "func_a analyze_universal sites: {sites_a:?}"
    );
    assert_eq!(
        sites_b.len(),
        1,
        "func_b analyze_universal sites: {sites_b:?}"
    );
    let func_a = func_a
        .into_verified::<crate::jir::repr::PreAbi>(&fx.interns.types)
        .expect("func_a pre-commit verify");
    let func_b = func_b
        .into_verified::<crate::jir::repr::PreAbi>(&fx.interns.types)
        .expect("func_b pre-commit verify");
    let mut funcs = BTreeMap::new();
    funcs.insert(name_a.clone(), Ok(func_a));
    funcs.insert(name_b.clone(), Ok(func_b));
    let live: BTreeSet<JsName> = [name_a.clone(), name_b.clone()].into_iter().collect();
    let touched =
        commit_universal_native_string_sites(&table, &mut funcs, &live, &BTreeSet::new(), &items);

    assert!(
        touched.contains(&name_a),
        "MIR-inlined format_inner site must commit"
    );
    assert!(
        touched.contains(&name_b),
        "MIR-inlined SpecWriteFmt site must commit"
    );
    let fa = funcs[&name_a].as_ref().expect("fn_format_inner ok");
    assert!(
        fa.blocks[RBlockId(1)].params.is_empty(),
        "dead block param must be swept"
    );
    assert!(
        fa.blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .any(|op| matches!(
                op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::FormatArgsToString),
                    ..
                }
            )),
        "format_inner must be tagged FormatArgsToString"
    );
    let fb = funcs[&name_b].as_ref().expect("fn_write_hex ok");
    assert!(
        fb.blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .any(|op| matches!(
                op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::StringFmtWriteFmt),
                    ..
                }
            )),
        "SpecWriteFmt must be tagged StringFmtWriteFmt"
    );
}
