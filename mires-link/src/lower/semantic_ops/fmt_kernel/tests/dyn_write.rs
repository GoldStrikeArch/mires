use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::sync::Arc;

use mires_object::index_vec::IndexVec;

use crate::analysis::heap::HeapPlan;
use crate::item::{BodyRef, ItemKind, JsName, LinkItem, LinkJir, Linkage};
use crate::jir::decline::Decline;
use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::{CallerLocation, OriginId, OriginTable};
use crate::jir::repr::{
    Carrier, Func, Op, OpKind, PreAbi, RBlock, RCallee, RTerm, Root, ValueDef, ValueId,
    VerifiedFunc,
};
use crate::jir::semantic::{
    AbiSignature, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, DirectItemRef, FnBody,
    ItemId, Signature, StandardOperation, VtableBody, VtableMethod,
};
use crate::jir::summary::{ItemSummary, ThinFlags, ThinSummary, ThinSummaryKind, ThinVtableFact};
use crate::jir::types::{
    AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts,
    JsShape, LayoutFacts, NominalAbi, PinnedBoundary, StructCandidate, StructMeta, TypeDescriptor,
    TypeId, TypeKind, VariantDescriptor, VariantIdx, WireEnumRepr,
};
use crate::lower::js::host::{ItemEntry, ItemIndex};
use crate::lower::{lower_func_probe, LowerInput, StrWireRepr, WholeProgramPlans};
use crate::opts::Opts;

use super::super::commit::commit_universal_native_string_sites;
use super::super::dyn_write::analyze_fmt_write_cha;

const CORE_CRATE: u64 = 7;
const USER_CRATE: u64 = 99;

struct DynWriteFixture {
    interns: Interns,
    table: BTreeMap<JsName, LinkItem>,
    items: ItemIndex,
    trait_def: DefinitionId,
    t_u8: TypeId,
    t_ref_str: TypeId,
    t_raw_u8: TypeId,
    t_raw_arg: TypeId,
    t_arg: TypeId,
    t_arg_arr0: TypeId,
    t_ref_arg_arr0: TypeId,
    t_arg_arr1: TypeId,
    t_ref_arg_arr1: TypeId,
    t_arguments: TypeId,
    t_dyn_write: TypeId,
    t_mut_dyn_write: TypeId,
    t_custom: TypeId,
    t_mut_custom: TypeId,
    t_fmt_result: TypeId,
    sym_from_str: StrId,
    sym_args_new: StrId,
    sym_core_write: StrId,
    item_from_str: ItemId,
    item_args_new: ItemId,
    item_core_write: ItemId,
}

struct DynWriteTypeSet {
    interns: Interns,
    trait_def: DefinitionId,
    t_unit: TypeId,
    t_u8: TypeId,
    t_ref_str: TypeId,
    t_raw_u8: TypeId,
    t_arg: TypeId,
    t_raw_arg: TypeId,
    t_arg_arr0: TypeId,
    t_ref_arg_arr0: TypeId,
    t_arg_arr1: TypeId,
    t_ref_arg_arr1: TypeId,
    t_arguments: TypeId,
    t_string: TypeId,
    t_dyn_write: TypeId,
    t_mut_dyn_write: TypeId,
    t_fmt_result: TypeId,
    t_custom: TypeId,
    t_mut_custom: TypeId,
    sym_str_write_str: StrId,
    sym_str_write_char: StrId,
    sym_default_write_fmt: StrId,
    sym_ref_write_str: StrId,
    sym_ref_write_fmt: StrId,
    sym_from_str: StrId,
    sym_args_new: StrId,
    sym_core_write: StrId,
}

fn mk_id(crate_id: u64, local_hash: u64) -> ItemId {
    ItemId {
        definition: DefinitionId {
            crate_id,
            local_hash,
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
        layout: LayoutFacts::sized(size, NonZeroU64::new(size.clamp(1, 8)).unwrap()),
        js,
    }
}

fn mk_unsized_td(id: TypeId, kind: TypeKind) -> TypeDescriptor {
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::default(),
        js: JsFacts::plain(id),
    }
}

fn build_dyn_write_types() -> DynWriteTypeSet {
    let mut interns = Interns::new();
    let sym_str_write_str = interns.intern_str("alloc$string$String$write_str$h1");
    let sym_str_write_char = interns.intern_str("core$fmt$Write$write_char$h1");
    let sym_default_write_fmt = interns.intern_str("core$fmt$Write$write_fmt$h1");
    let sym_ref_write_str = interns.intern_str("core$fmt$mut_ref_write_str$h1");
    let sym_ref_write_fmt = interns.intern_str("core$fmt$mut_ref_write_fmt$h1");
    let sym_from_str = interns.intern_str("core$fmt$Arguments$from_str$h1");
    let sym_args_new = interns.intern_str("core$fmt$Arguments$new$h1");
    let sym_core_write = interns.intern_str("core$fmt$write$h1");

    let trait_def = DefinitionId {
        crate_id: CORE_CRATE,
        local_hash: 777,
    };
    let t_unit = TypeId(0);
    let t_u8 = TypeId(1);
    let t_str = TypeId(2);
    let t_ref_str = TypeId(3);
    let t_raw_u8 = TypeId(4);
    let t_arg = TypeId(5);
    let t_raw_arg = TypeId(6);
    let t_arg_arr0 = TypeId(7);
    let t_ref_arg_arr0 = TypeId(8);
    let t_arguments = TypeId(9);
    let t_string = TypeId(10);
    let t_dyn_write = TypeId(11);
    let t_mut_dyn_write = TypeId(12);
    let t_fmt_error = TypeId(13);
    let t_fmt_result = TypeId(14);
    let t_custom = TypeId(15);
    let t_mut_custom = TypeId(16);
    let t_arg_arr1 = TypeId(17);
    let t_ref_arg_arr1 = TypeId(18);

    let mut add = |td: TypeDescriptor| {
        interns.types.insert(td);
    };
    add(mk_td(t_unit, TypeKind::Tuple(vec![]), 0));
    add(mk_td(
        t_u8,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    ));
    add(mk_unsized_td(t_str, TypeKind::Str));
    add(mk_td(
        t_ref_str,
        TypeKind::Reference {
            pointee: t_str,
            mutable: false,
        },
        8,
    ));
    add(mk_td(
        t_raw_u8,
        TypeKind::RawPointer {
            pointee: t_u8,
            mutable: false,
        },
        4,
    ));
    add(mk_td(
        t_raw_arg,
        TypeKind::RawPointer {
            pointee: t_arg,
            mutable: false,
        },
        4,
    ));
    add(mk_td(
        t_arg_arr0,
        TypeKind::Array {
            element: t_arg,
            length: 0,
        },
        0,
    ));
    add(mk_td(
        t_ref_arg_arr0,
        TypeKind::Reference {
            pointee: t_arg_arr0,
            mutable: false,
        },
        4,
    ));
    add(mk_unsized_td(
        t_dyn_write,
        TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                trait_def,
            )),
            auto: Vec::new(),
        },
    ));
    add(mk_td(
        t_mut_dyn_write,
        TypeKind::Reference {
            pointee: t_dyn_write,
            mutable: true,
        },
        8,
    ));
    add(mk_td(
        t_mut_custom,
        TypeKind::Reference {
            pointee: t_custom,
            mutable: true,
        },
        4,
    ));
    add(mk_td(
        t_arg_arr1,
        TypeKind::Array {
            element: t_arg,
            length: 1,
        },
        8,
    ));
    add(mk_td(
        t_ref_arg_arr1,
        TypeKind::Reference {
            pointee: t_arg_arr1,
            mutable: false,
        },
        4,
    ));
    drop(add);

    insert_dyn_write_adt_types(
        &mut interns,
        DynWriteAdtIds {
            t_unit,
            t_raw_u8,
            t_arg,
            t_raw_arg,
            t_arguments,
            t_string,
            t_fmt_error,
            t_fmt_result,
            t_custom,
        },
    );

    DynWriteTypeSet {
        interns,
        trait_def,
        t_unit,
        t_u8,
        t_ref_str,
        t_raw_u8,
        t_arg,
        t_raw_arg,
        t_arg_arr0,
        t_ref_arg_arr0,
        t_arg_arr1,
        t_ref_arg_arr1,
        t_arguments,
        t_string,
        t_dyn_write,
        t_mut_dyn_write,
        t_fmt_result,
        t_custom,
        t_mut_custom,
        sym_str_write_str,
        sym_str_write_char,
        sym_default_write_fmt,
        sym_ref_write_str,
        sym_ref_write_fmt,
        sym_from_str,
        sym_args_new,
        sym_core_write,
    }
}

struct DynWriteAdtIds {
    t_unit: TypeId,
    t_raw_u8: TypeId,
    t_arg: TypeId,
    t_raw_arg: TypeId,
    t_arguments: TypeId,
    t_string: TypeId,
    t_fmt_error: TypeId,
    t_fmt_result: TypeId,
    t_custom: TypeId,
}

fn insert_dyn_write_adt_types(interns: &mut Interns, ids: DynWriteAdtIds) {
    let s_template = interns.intern_str("template");
    let s_args = interns.intern_str("args");
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_f0 = interns.intern_str("0");
    let s_args_struct = interns.intern_str("Arguments");
    let s_arg_struct = interns.intern_str("Argument");
    let s_string = interns.intern_str("String");
    let s_custom = interns.intern_str("CustomWriter");

    interns.types.insert(mk_td(
        ids.t_arg,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: CORE_CRATE,
                local_hash: 10,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_arg_struct,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        8,
    ));
    interns.types.insert(mk_td(
        ids.t_arguments,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: CORE_CRATE,
                local_hash: 11,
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
    let mut string_td = mk_td(
        ids.t_string,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: CORE_CRATE,
                local_hash: 12,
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
                crate_id: CORE_CRATE,
                local_hash: 13,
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
                crate_id: CORE_CRATE,
                local_hash: 14,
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
    interns.types.insert(mk_td(
        ids.t_custom,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: USER_CRATE,
                local_hash: 20,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_custom,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        4,
    ));
}

fn mk_link_item(
    name: &str,
    kind: ItemKind,
    debug_path: &str,
    crate_name: &str,
    jir: LinkJir,
) -> LinkItem {
    LinkItem {
        name: JsName::new(name.to_owned()),
        kind,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: debug_path.to_owned(),
        crate_name: crate_name.to_owned(),
        synthesized: None,
        map: Default::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir,
    }
}

fn mk_decoded_vtable_item(
    name: &str,
    debug_path: &str,
    crate_name: &str,
    body: VtableBody,
    interns: Arc<Interns>,
) -> LinkItem {
    let vt_id = body.item;
    mk_link_item(
        name,
        ItemKind::Vtable,
        debug_path,
        crate_name,
        LinkJir::from_decoded(
            ItemSummary::synthetic_available(JsName::from(name), Some(vt_id))
                .with_kind(ItemKind::Vtable),
            Body::Vtable(body),
            OriginTable::empty(StrId(0)),
            interns,
        ),
    )
}

fn build_dyn_write_fixture() -> DynWriteFixture {
    let ts = build_dyn_write_types();
    let item_str_write_str = mk_id(CORE_CRATE, 100);
    let item_str_write_char = mk_id(CORE_CRATE, 101);
    let item_default_write_fmt = mk_id(CORE_CRATE, 102);
    let item_ref_write_str = mk_id(CORE_CRATE, 103);
    let item_ref_write_fmt = mk_id(CORE_CRATE, 104);
    let item_custom_write_str = mk_id(USER_CRATE, 105);
    let item_from_str = mk_id(CORE_CRATE, 106);
    let item_args_new = mk_id(CORE_CRATE, 107);
    let item_core_write = mk_id(CORE_CRATE, 108);

    let shared_interns = Arc::new(ts.interns.clone());
    let mut table = BTreeMap::new();
    for (sym, path, krate, id) in [
        (
            "alloc$string$String$write_str$h1",
            "<alloc::string::String as core::fmt::Write>::write_str",
            "alloc",
            item_str_write_str,
        ),
        (
            "core$fmt$Write$write_char$h1",
            "core::fmt::Write::write_char",
            "core",
            item_str_write_char,
        ),
        (
            "core$fmt$Write$write_fmt$h1",
            "core::fmt::Write::write_fmt",
            "core",
            item_default_write_fmt,
        ),
        (
            "core$fmt$mut_ref_write_str$h1",
            "<&mut W as core::fmt::Write>::write_str",
            "core",
            item_ref_write_str,
        ),
        (
            "core$fmt$mut_ref_write_fmt$h1",
            "<&mut W as core::fmt::Write>::write_fmt",
            "core",
            item_ref_write_fmt,
        ),
        (
            "user$CustomWriter$write_str$h1",
            "<user::CustomWriter as core::fmt::Write>::write_str",
            "user",
            item_custom_write_str,
        ),
        (
            "core$fmt$Arguments$from_str$h1",
            "core::fmt::Arguments::from_str",
            "core",
            item_from_str,
        ),
        (
            "core$fmt$Arguments$new$h1",
            "core::fmt::Arguments::new",
            "core",
            item_args_new,
        ),
        (
            "core$fmt$write$h1",
            "core::fmt::write",
            "core",
            item_core_write,
        ),
    ] {
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![],
                result: ts.t_unit,
                abi: AbiSignature::default(),
            },
        });
        table.insert(
            JsName::new(sym.to_owned()),
            mk_link_item(
                sym,
                ItemKind::Fn,
                path,
                krate,
                LinkJir::from_decoded(
                    ItemSummary::synthetic_available(JsName::from(sym), Some(id)),
                    body,
                    OriginTable::empty(StrId(0)),
                    Arc::clone(&shared_interns),
                ),
            ),
        );
    }

    insert_dyn_write_vtables(
        &mut table,
        &ts,
        &shared_interns,
        [
            item_str_write_str,
            item_str_write_char,
            item_default_write_fmt,
            item_ref_write_str,
            item_ref_write_fmt,
        ],
    );

    let mut items = ItemIndex::new();
    for (id, sym, is_core, std_op) in [
        (
            item_str_write_str,
            "alloc$string$String$write_str$h1",
            false,
            Some(StandardOperation::StringFmtWriteStr),
        ),
        (
            item_default_write_fmt,
            "core$fmt$Write$write_fmt$h1",
            true,
            None,
        ),
        (
            item_ref_write_fmt,
            "core$fmt$mut_ref_write_fmt$h1",
            true,
            None,
        ),
        (item_from_str, "core$fmt$Arguments$from_str$h1", true, None),
        (
            item_args_new,
            "core$fmt$Arguments$new$h1",
            true,
            Some(StandardOperation::FormatArgsNew),
        ),
        (item_core_write, "core$fmt$write$h1", true, None),
    ] {
        items.insert(
            id,
            ItemEntry {
                name: sym.to_owned(),
                params: Some(2),
                result: None,
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core,
                is_zst_closure_receiver: false,
                standard: std_op,
            },
        );
    }

    DynWriteFixture {
        interns: ts.interns,
        table,
        items,
        trait_def: ts.trait_def,
        t_u8: ts.t_u8,
        t_ref_str: ts.t_ref_str,
        t_raw_u8: ts.t_raw_u8,
        t_raw_arg: ts.t_raw_arg,
        t_arg: ts.t_arg,
        t_arg_arr0: ts.t_arg_arr0,
        t_ref_arg_arr0: ts.t_ref_arg_arr0,
        t_arg_arr1: ts.t_arg_arr1,
        t_ref_arg_arr1: ts.t_ref_arg_arr1,
        t_arguments: ts.t_arguments,
        t_dyn_write: ts.t_dyn_write,
        t_mut_dyn_write: ts.t_mut_dyn_write,
        t_custom: ts.t_custom,
        t_mut_custom: ts.t_mut_custom,
        t_fmt_result: ts.t_fmt_result,
        sym_from_str: ts.sym_from_str,
        sym_args_new: ts.sym_args_new,
        sym_core_write: ts.sym_core_write,
        item_from_str,
        item_args_new,
        item_core_write,
    }
}

fn insert_dyn_write_vtables(
    table: &mut BTreeMap<JsName, LinkItem>,
    ts: &DynWriteTypeSet,
    shared_interns: &Arc<Interns>,
    ids: [ItemId; 5],
) {
    let [item_str_write_str, item_str_write_char, item_default_write_fmt, item_ref_write_str, item_ref_write_fmt] =
        ids;
    // Vtable 1: `String as core::fmt::Write` (decoded Body::Vtable).
    table.insert(
        JsName::new("vt_string".to_owned()),
        mk_decoded_vtable_item(
            "vt_string",
            "vtable<String as fmt::Write>",
            "user",
            VtableBody {
                item: mk_id(USER_CRATE, 200),
                concrete: ts.t_string,
                trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    ts.trait_def,
                )),
                drop_in_place: None,
                size: 12,
                align: NonZeroU64::new(4).unwrap(),
                methods: vec![
                    VtableMethod::Method(DirectItemRef {
                        item: item_str_write_str,
                        link_name: ts.sym_str_write_str,
                    }),
                    VtableMethod::Method(DirectItemRef {
                        item: item_str_write_char,
                        link_name: ts.sym_str_write_char,
                    }),
                    VtableMethod::Method(DirectItemRef {
                        item: item_default_write_fmt,
                        link_name: ts.sym_default_write_fmt,
                    }),
                ],
            },
            Arc::clone(shared_interns),
        ),
    );

    // Vtable 2: `&mut dyn fmt::Write as core::fmt::Write` (coinductively safe delegator).
    table.insert(
        JsName::new("vt_mut_dyn".to_owned()),
        mk_decoded_vtable_item(
            "vt_mut_dyn",
            "vtable<&mut dyn fmt::Write as fmt::Write>",
            "core",
            VtableBody {
                item: mk_id(CORE_CRATE, 201),
                concrete: ts.t_mut_dyn_write,
                trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    ts.trait_def,
                )),
                drop_in_place: None,
                size: 8,
                align: NonZeroU64::new(4).unwrap(),
                methods: vec![
                    VtableMethod::Method(DirectItemRef {
                        item: item_ref_write_str,
                        link_name: ts.sym_ref_write_str,
                    }),
                    VtableMethod::Method(DirectItemRef {
                        item: item_str_write_char,
                        link_name: ts.sym_str_write_char,
                    }),
                    VtableMethod::Method(DirectItemRef {
                        item: item_ref_write_fmt,
                        link_name: ts.sym_ref_write_fmt,
                    }),
                ],
            },
            Arc::clone(shared_interns),
        ),
    );

    // Vtable 3: `CustomWriter as core::fmt::Write` using ThinVtableFact (summary-only, default write_fmt).
    let vt_custom_id = mk_id(USER_CRATE, 202);
    let thin_vt = ThinSummary::new(
        ThinFlags::HAS_BOX_OR_UNSIZE,
        32,
        ThinSummaryKind::Vtable(ThinVtableFact {
            concrete: ts.t_custom,
            trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                ts.trait_def,
            )),
            methods: vec![
                Some(JsName::new("user$CustomWriter$write_str$h1".to_owned())),
                Some(JsName::new("core$fmt$Write$write_char$h1".to_owned())),
                Some(JsName::new("core$fmt$Write$write_fmt$h1".to_owned())),
            ],
        }),
    );
    table.insert(
        JsName::new("vt_custom_thin".to_owned()),
        mk_link_item(
            "vt_custom_thin",
            ItemKind::Vtable,
            "vtable<CustomWriter as fmt::Write>",
            "user",
            LinkJir::from_summary(
                ItemSummary::synthetic_available(
                    JsName::from("vt_custom_thin"),
                    Some(vt_custom_id),
                )
                .with_kind(ItemKind::Vtable)
                .with_thin(Some(thin_vt)),
            ),
        ),
    );
}

fn build_zero_placeholder_forms_func(
    fx: &DynWriteFixture,
    fn_item: ItemId,
) -> VerifiedFunc<PreAbi> {
    let o = OriginId(0);
    let op = |result: Option<ValueId>, kind: OpKind| Op {
        result,
        origin: o,
        kind,
    };
    let mut values = IndexVec::new();
    let mut push_val = |ty| {
        values.push(ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: o,
        })
    };
    let v_w = push_val(fx.t_mut_dyn_write);
    let v_s = push_val(fx.t_ref_str);
    // Form A: Arguments::from_str(s) -> Virtual(slot 5)
    let v_args_a = push_val(fx.t_arguments);
    let v_res_a = push_val(fx.t_fmt_result);
    // Form B1: const-folded 1-byte `Arguments::from_str(" ")` -> Virtual(slot 5)
    let v_args_b1 = push_val(fx.t_arguments);
    let v_res_b1 = push_val(fx.t_fmt_result);
    // Form B2: const-folded multi-byte ConstSlot `Arguments::from_str(": ")` -> Virtual(slot 5)
    let v_args_b2 = push_val(fx.t_arguments);
    let v_res_b2 = push_val(fx.t_fmt_result);
    // Form C: MIR-inlined Arguments aggregate (`\n`, odd len 1) -> Direct(core::fmt::write)
    let v_tpl_c = push_val(fx.t_raw_u8);
    let v_len_c = push_val(fx.t_raw_arg);
    let v_args_c = push_val(fx.t_arguments);
    let v_res_c = push_val(fx.t_fmt_result);
    // Form D: 0-placeholder `Arguments::new(b"\x01:\0", &[])` -> Virtual(slot 5)
    let v_tpl_d = push_val(fx.t_raw_u8);
    let v_arr0 = push_val(fx.t_arg_arr0);
    let v_ref_arr0 = push_val(fx.t_ref_arg_arr0);
    let v_args_d = push_val(fx.t_arguments);
    let v_res_d = push_val(fx.t_fmt_result);

    let vcall5 = |res, args_v| {
        op(
            Some(res),
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 5,
                    receiver: fx.t_dyn_write,
                },
                args: vec![v_w, args_v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        )
    };

    Func {
        item: fn_item,
        sig: Signature {
            arguments: vec![fx.t_mut_dyn_write, fx.t_ref_str],
            result: fx.t_fmt_result,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        },
        values,
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![v_w, v_s],
            plain_ops: vec![
                op(
                    Some(v_args_a),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: fx.item_from_str,
                            link_name: fx.sym_from_str,
                        },
                        args: vec![v_s],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                vcall5(v_res_a, v_args_a),
                op(
                    Some(v_args_b1),
                    OpKind::Const(ConstTree::Aggregate(vec![
                        ConstTree::Reference(Box::new(ConstTree::Scalar {
                            bits: u128::from(b' '),
                            width: IntWidth::W8,
                        })),
                        ConstTree::Address((1 << 1) | 1),
                    ])),
                ),
                vcall5(v_res_b1, v_args_b1),
                op(
                    Some(v_args_b2),
                    OpKind::Const(ConstTree::Aggregate(vec![
                        ConstTree::ConstSlot {
                            index: 0,
                            elements: vec![
                                ConstTree::Scalar {
                                    bits: u128::from(b':'),
                                    width: IntWidth::W8,
                                },
                                ConstTree::Scalar {
                                    bits: u128::from(b' '),
                                    width: IntWidth::W8,
                                },
                            ],
                        },
                        ConstTree::Address((2 << 1) | 1),
                    ])),
                ),
                vcall5(v_res_b2, v_args_b2),
                op(
                    Some(v_tpl_c),
                    OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Scalar {
                        bits: u128::from(b'\n'),
                        width: IntWidth::W8,
                    }))),
                ),
                op(
                    Some(v_len_c),
                    OpKind::Const(ConstTree::Address((1 << 1) | 1)),
                ),
                op(
                    Some(v_args_c),
                    OpKind::Aggregate {
                        ty: fx.t_arguments,
                        variant: 0,
                        active_field: None,
                        fields: vec![v_tpl_c, v_len_c],
                    },
                ),
                op(
                    Some(v_res_c),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: fx.item_core_write,
                            link_name: fx.sym_core_write,
                        },
                        args: vec![v_w, v_args_c],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                op(
                    Some(v_tpl_d),
                    OpKind::Const(ConstTree::Aggregate(vec![
                        ConstTree::Scalar {
                            bits: 1,
                            width: IntWidth::W8,
                        },
                        ConstTree::Scalar {
                            bits: u128::from(b':'),
                            width: IntWidth::W8,
                        },
                        ConstTree::Scalar {
                            bits: 0,
                            width: IntWidth::W8,
                        },
                    ])),
                ),
                op(
                    Some(v_arr0),
                    OpKind::Aggregate {
                        ty: fx.t_arg_arr0,
                        variant: 0,
                        active_field: None,
                        fields: vec![],
                    },
                ),
                op(
                    Some(v_ref_arr0),
                    OpKind::BorrowView {
                        root: Root::Value(v_arr0),
                        path: vec![],
                        mutable: false,
                    },
                ),
                op(
                    Some(v_args_d),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: fx.item_args_new,
                            link_name: fx.sym_args_new,
                        },
                        args: vec![v_tpl_d, v_ref_arr0],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                vcall5(v_res_d, v_args_d),
            ],
            term: RTerm::Return(Some(v_res_d)),
        }]),
    }
    .into_verified::<PreAbi>(&fx.interns.types)
    .expect("verify dyn write func")
}

#[test]
fn dyn_fmt_write_literal_bypass_rewrites_and_lowers_all_zero_placeholder_forms() {
    let mut fx = build_dyn_write_fixture();
    let fn_item = mk_id(USER_CRATE, 500);
    let fn_name = JsName::new("emit_yaml_delims".to_owned());
    let func = build_zero_placeholder_forms_func(&fx, fn_item);

    let fn_body = Body::Function(FnBody {
        item: fn_item,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![fx.t_mut_dyn_write, fx.t_ref_str],
            result: fx.t_fmt_result,
            abi: AbiSignature::default(),
        },
    });
    fx.table.insert(
        fn_name.clone(),
        mk_link_item(
            "emit_yaml_delims",
            ItemKind::Fn,
            "user::emit_yaml_delims",
            "user",
            LinkJir::from_decoded(
                ItemSummary::synthetic_available(fn_name.clone(), Some(fn_item)),
                fn_body,
                OriginTable::empty(StrId(0)),
                Arc::new(fx.interns.clone()),
            ),
        ),
    );

    let mut funcs = BTreeMap::new();
    funcs.insert(fn_name.clone(), Ok(func));
    let live: BTreeSet<JsName> = [fn_name.clone()].into_iter().collect();
    let touched = commit_universal_native_string_sites(
        &fx.table,
        &mut funcs,
        &live,
        &BTreeSet::new(),
        &fx.items,
    );
    assert!(touched.contains(&fn_name));

    let rewritten = funcs[&fn_name].as_ref().expect("verified after rewrite");
    let v_slot3_count = rewritten
        .blocks
        .iter()
        .flat_map(|b| b.all_ops())
        .filter(|op| {
            matches!(
                op.kind,
                OpKind::Call {
                    callee: RCallee::Virtual { slot: 3, .. },
                    ..
                }
            )
        })
        .count();
    assert_eq!(
        v_slot3_count, 5,
        "all 5 literal write_fmt/core::fmt::write calls must dispatch directly to write_str slot 3"
    );
    assert!(
        !rewritten.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
            matches!(
                op.kind,
                OpKind::Call {
                    callee: RCallee::Virtual { slot: 5, .. } | RCallee::Direct { .. },
                    ..
                }
            )
        }),
        "no slot-5 write_fmt, core::fmt::write, Arguments::from_str, or Arguments::new calls may remain"
    );

    // Lower to JS and verify direct `w.$m[3](w.$p, ...)` calls with literal strings.
    let heap = HeapPlan::default().with_native_string(true);
    let opts = Opts::default();
    let li = &fx.table[&fn_name];
    let li_interns = li.jir.interns().unwrap();
    let plans = WholeProgramPlans {
        items: &fx.items,
        heap: &heap,
        ..WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &fn_name,
        summary: li.jir.summary().unwrap(),
        body: BodyRef::Decoded(li.jir.body().unwrap()),
        origins: None,
        origin_object: None,
        interns: li_interns,
        table: &li_interns.types,
        opts: &opts,
        plans: &plans,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: StrWireRepr::Bytes,
        ascii: None,
    };
    let lowered = lower_func_probe(&input, rewritten).expect("lower rewritten dyn write_fmt");
    let js = crate::jsast::stmt_to_string(&lowered.decl);
    assert!(
        js.contains(".$m[3]("),
        "expected direct write_str slot 3 call:\n{js}"
    );
    assert!(
        !js.contains(".$m[5]"),
        "must not call write_fmt slot 5:\n{js}"
    );
    assert!(js.contains("\" \""), "expected literal space:\n{js}");
    assert!(js.contains("\": \""), "expected literal colon-space:\n{js}");
    assert!(js.contains("\"\\n\""), "expected literal newline:\n{js}");
    assert!(js.contains("\":\""), "expected literal colon:\n{js}");
    assert!(
        !js.contains("core$fmt$write"),
        "must bypass core::fmt::write:\n{js}"
    );
}

fn assert_cha_rejects_override_and_incomplete(
    empty_funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) {
    // 1. Baseline fixture passes CHA with (write_str = 3, write_fmt = 5).
    let base_fx = build_dyn_write_fixture();
    let cha = analyze_fmt_write_cha(&base_fx.table, empty_funcs, &base_fx.items)
        .expect("baseline CHA must succeed");
    assert_eq!((cha.write_str_slot, cha.write_fmt_slot), (3, 5));

    // 2. Fail closed if ANY live `fmt::Write` vtable overrides `write_fmt`.
    {
        let mut fx = build_dyn_write_fixture();
        let override_id = mk_id(USER_CRATE, 901);
        let override_sym = fx.interns.intern_str("user$CustomWriter$write_fmt$h1");
        let sym_write_str = fx.interns.intern_str("user$CustomWriter$write_str$h1");
        let sym_write_char = fx.interns.intern_str("core$fmt$Write$write_char$h1");
        fx.table.insert(
            JsName::new("user$CustomWriter$write_fmt$h1".to_owned()),
            mk_link_item(
                "user$CustomWriter$write_fmt$h1",
                ItemKind::Fn,
                "<user::CustomWriter as core::fmt::Write>::write_fmt",
                "user",
                LinkJir::from_summary(ItemSummary::synthetic_available(
                    JsName::from("user$CustomWriter$write_fmt$h1"),
                    Some(override_id),
                )),
            ),
        );
        fx.table.insert(
            JsName::new("vt_override".to_owned()),
            mk_decoded_vtable_item(
                "vt_override",
                "vtable<CustomWriter override>",
                "user",
                VtableBody {
                    item: mk_id(USER_CRATE, 902),
                    concrete: fx.t_custom,
                    trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        fx.trait_def,
                    )),
                    drop_in_place: None,
                    size: 4,
                    align: NonZeroU64::new(4).unwrap(),
                    methods: vec![
                        VtableMethod::Method(DirectItemRef {
                            item: override_id,
                            link_name: sym_write_str,
                        }),
                        VtableMethod::Method(DirectItemRef {
                            item: override_id,
                            link_name: sym_write_char,
                        }),
                        VtableMethod::Method(DirectItemRef {
                            item: override_id,
                            link_name: override_sym,
                        }),
                    ],
                },
                Arc::new(fx.interns.clone()),
            ),
        );
        assert!(
            analyze_fmt_write_cha(&fx.table, empty_funcs, &fx.items).is_none(),
            "CHA must fail closed when any fmt::Write impl overrides write_fmt"
        );
    }

    // 3. Fail closed when any vtable lacks both decoded VtableBody and ThinVtableFact.
    {
        let mut fx = build_dyn_write_fixture();
        fx.table.insert(
            JsName::new("vt_opaque".to_owned()),
            mk_link_item(
                "vt_opaque",
                ItemKind::Vtable,
                "opaque vtable",
                "user",
                LinkJir::Synthesized,
            ),
        );
        assert!(
            analyze_fmt_write_cha(&fx.table, empty_funcs, &fx.items).is_none(),
            "CHA must fail closed on incomplete/synthesized vtable"
        );
    }
}

fn assert_cha_rejects_mut_custom_and_js_export(
    empty_funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) {
    // 4. Fail closed on `&mut CustomWriter` vtable (might delegate to non-vtable custom write_fmt).
    {
        let mut fx = build_dyn_write_fixture();
        let sym_ref_ws = fx.interns.intern_str("core$fmt$mut_ref_write_str$h1");
        let sym_wc = fx.interns.intern_str("core$fmt$Write$write_char$h1");
        let sym_ref_wf = fx.interns.intern_str("core$fmt$mut_ref_write_fmt$h1");
        let vt_id = mk_id(USER_CRATE, 903);
        fx.table.insert(
            JsName::new("vt_mut_custom".to_owned()),
            mk_decoded_vtable_item(
                "vt_mut_custom",
                "vtable<&mut CustomWriter as fmt::Write>",
                "user",
                VtableBody {
                    item: vt_id,
                    concrete: fx.t_mut_custom,
                    trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        fx.trait_def,
                    )),
                    drop_in_place: None,
                    size: 4,
                    align: NonZeroU64::new(4).unwrap(),
                    methods: vec![
                        VtableMethod::Method(DirectItemRef {
                            item: vt_id,
                            link_name: sym_ref_ws,
                        }),
                        VtableMethod::Method(DirectItemRef {
                            item: vt_id,
                            link_name: sym_wc,
                        }),
                        VtableMethod::Method(DirectItemRef {
                            item: vt_id,
                            link_name: sym_ref_wf,
                        }),
                    ],
                },
                Arc::new(fx.interns.clone()),
            ),
        );
        assert!(
            analyze_fmt_write_cha(&fx.table, empty_funcs, &fx.items).is_none(),
            "CHA must fail closed for &mut CustomWriter vtable"
        );
    }

    // 5. Fail closed when a JsExport exposes `&mut dyn fmt::Write`.
    {
        let mut fx = build_dyn_write_fixture();
        let exp_id = mk_id(USER_CRATE, 904);
        fx.table.insert(
            JsName::new("js_export_dyn_write".to_owned()),
            mk_link_item(
                "js_export_dyn_write",
                ItemKind::Fn,
                "user::js_export_dyn_write",
                "user",
                LinkJir::from_decoded(
                    ItemSummary::synthetic_available(
                        JsName::from("js_export_dyn_write"),
                        Some(exp_id),
                    ),
                    Body::Function(FnBody {
                        item: exp_id,
                        locals: IndexVec::new(),
                        blocks: IndexVec::new(),
                        semantic: BodySemantic::JsExport,
                        signature: Signature {
                            arguments: vec![fx.t_mut_dyn_write],
                            result: fx.t_fmt_result,
                            abi: AbiSignature::default(),
                        },
                    }),
                    OriginTable::empty(StrId(0)),
                    Arc::new(fx.interns.clone()),
                ),
            ),
        );
        assert!(
            analyze_fmt_write_cha(&fx.table, empty_funcs, &fx.items).is_none(),
            "CHA must fail closed when a JsExport exposes dyn fmt::Write"
        );
    }
}

fn assert_rejects_non_single_literal_sites() {
    // 6. Fail closed on >=1 placeholders, empty b"\0" template, multi-chunk template, and
    //    non-canonical return type even when CHA succeeds.
    let mut fx = build_dyn_write_fixture();
    let fn_item = mk_id(USER_CRATE, 905);
    let fn_name = JsName::new("reject_non_single_lit".to_owned());
    let o = OriginId(0);
    let op = |result: Option<ValueId>, kind: OpKind| Op {
        result,
        origin: o,
        kind,
    };
    let mut values = IndexVec::new();
    let mut push_val = |ty| {
        values.push(ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: o,
        })
    };
    let v_w = push_val(fx.t_mut_dyn_write);
    let v_arg = push_val(fx.t_arg);
    // Case A: 1 placeholder (`b"\x01x\xc0\0"`)
    let v_tpl_ph = push_val(fx.t_raw_u8);
    let v_arr1 = push_val(fx.t_arg_arr1);
    let v_ref_arr1 = push_val(fx.t_ref_arg_arr1);
    let v_args_ph = push_val(fx.t_arguments);
    let v_res_ph = push_val(fx.t_fmt_result);
    // Case B: empty `b"\0"` template (0 write_str calls, not 1)
    let v_tpl_empty = push_val(fx.t_raw_u8);
    let v_arr0 = push_val(fx.t_arg_arr0);
    let v_ref_arr0 = push_val(fx.t_ref_arg_arr0);
    let v_args_empty = push_val(fx.t_arguments);
    let v_res_empty = push_val(fx.t_fmt_result);
    // Case C: multi-chunk `b"\x01a\x01b\0"` (2 write_str calls)
    let v_tpl_multi = push_val(fx.t_raw_u8);
    let v_args_multi = push_val(fx.t_arguments);
    let v_res_multi = push_val(fx.t_fmt_result);
    // Case D: valid literal, but wrong return type (`u8` instead of `Result<(), fmt::Error>`)
    let v_args_badret = push_val(fx.t_arguments);
    let v_res_badret = push_val(fx.t_u8);

    let vcall5 = |res, args_v| {
        op(
            Some(res),
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 5,
                    receiver: fx.t_dyn_write,
                },
                args: vec![v_w, args_v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        )
    };
    let args_new_call = |res, tpl, arr| {
        op(
            Some(res),
            OpKind::Call {
                callee: RCallee::Direct {
                    item: fx.item_args_new,
                    link_name: fx.sym_args_new,
                },
                args: vec![tpl, arr],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        )
    };

    let func = Func {
        item: fn_item,
        sig: Signature {
            arguments: vec![fx.t_mut_dyn_write, fx.t_arg],
            result: fx.t_u8,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        },
        values,
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![v_w, v_arg],
            plain_ops: vec![
                op(
                    Some(v_tpl_ph),
                    OpKind::Const(ConstTree::Aggregate(
                        [1u128, u128::from(b'x'), 0xc0, 0]
                            .into_iter()
                            .map(|bits| ConstTree::Scalar {
                                bits,
                                width: IntWidth::W8,
                            })
                            .collect(),
                    )),
                ),
                op(
                    Some(v_arr1),
                    OpKind::Aggregate {
                        ty: fx.t_arg_arr1,
                        variant: 0,
                        active_field: None,
                        fields: vec![v_arg],
                    },
                ),
                op(
                    Some(v_ref_arr1),
                    OpKind::BorrowView {
                        root: Root::Value(v_arr1),
                        path: vec![],
                        mutable: false,
                    },
                ),
                args_new_call(v_args_ph, v_tpl_ph, v_ref_arr1),
                vcall5(v_res_ph, v_args_ph),
                op(
                    Some(v_tpl_empty),
                    OpKind::Const(ConstTree::Aggregate(vec![ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W8,
                    }])),
                ),
                op(
                    Some(v_arr0),
                    OpKind::Aggregate {
                        ty: fx.t_arg_arr0,
                        variant: 0,
                        active_field: None,
                        fields: vec![],
                    },
                ),
                op(
                    Some(v_ref_arr0),
                    OpKind::BorrowView {
                        root: Root::Value(v_arr0),
                        path: vec![],
                        mutable: false,
                    },
                ),
                args_new_call(v_args_empty, v_tpl_empty, v_ref_arr0),
                vcall5(v_res_empty, v_args_empty),
                op(
                    Some(v_tpl_multi),
                    OpKind::Const(ConstTree::Aggregate(
                        [1u128, u128::from(b'a'), 1, u128::from(b'b'), 0]
                            .into_iter()
                            .map(|bits| ConstTree::Scalar {
                                bits,
                                width: IntWidth::W8,
                            })
                            .collect(),
                    )),
                ),
                args_new_call(v_args_multi, v_tpl_multi, v_ref_arr0),
                vcall5(v_res_multi, v_args_multi),
                op(
                    Some(v_args_badret),
                    OpKind::Const(ConstTree::Aggregate(vec![
                        ConstTree::Reference(Box::new(ConstTree::Scalar {
                            bits: u128::from(b' '),
                            width: IntWidth::W8,
                        })),
                        ConstTree::Address((1 << 1) | 1),
                    ])),
                ),
                vcall5(v_res_badret, v_args_badret),
            ],
            term: RTerm::Return(Some(v_res_badret)),
        }]),
    }
    .into_verified::<PreAbi>(&fx.interns.types)
    .expect("verify negative dyn write func");

    fx.table.insert(
        fn_name.clone(),
        mk_link_item(
            "reject_non_single_lit",
            ItemKind::Fn,
            "user::reject_non_single_lit",
            "user",
            LinkJir::from_decoded(
                ItemSummary::synthetic_available(fn_name.clone(), Some(fn_item)),
                Body::Function(FnBody {
                    item: fn_item,
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: vec![fx.t_mut_dyn_write, fx.t_arg],
                        result: fx.t_u8,
                        abi: AbiSignature::default(),
                    },
                }),
                OriginTable::empty(StrId(0)),
                Arc::new(fx.interns.clone()),
            ),
        ),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(fn_name.clone(), Ok(func));
    let live: BTreeSet<JsName> = [fn_name.clone()].into_iter().collect();
    let touched = commit_universal_native_string_sites(
        &fx.table,
        &mut funcs,
        &live,
        &BTreeSet::new(),
        &fx.items,
    );
    assert!(
        !touched.contains(&fn_name),
        "placeholder, empty template, multi-chunk template, and non-Result sites must all fail closed"
    );
}

#[test]
fn dyn_fmt_write_literal_bypass_fails_closed_on_overrides_incomplete_cha_and_placeholders() {
    let empty_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    assert_cha_rejects_override_and_incomplete(&empty_funcs);
    assert_cha_rejects_mut_custom_and_js_export(&empty_funcs);
    assert_rejects_non_single_literal_sites();
}
