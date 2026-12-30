#![allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-block JIR fixtures inline"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::semantic::{
    AbiSignature, BasicBlock, BlockId, Body, BodySemantic, BorrowKind, Call, CallSemantic, Callee,
    ConstTree, Constant, DefinitionId, DirectItemRef, DropGlueLoop, FnBody, HostPayload, ItemId,
    LocalId, Operand, OperandKind, Place, Rvalue, Signature, Statement, StatementKind, StaticBody,
    StaticPath, StaticRef, Terminator, TypeId, Unwind,
};
use mires_object::jir::types::{
    AdtKind, CoroutineDesc, DropKind, EnumBoundaryKind, EnumMeta, EnumRepr, EnumTagLayout,
    FieldDescriptor, FieldIdx, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
    NominalAbi, PinnedBoundary, PointerForm, SavedLocal, SavedLocalId, SpecializedEnumRepr,
    StructBoundaryKind, StructMeta, TransparentField, TypeDescriptor, TypeKind, VariantDescriptor,
    VariantIdx, WireEnumRepr,
};
use mires_object::object::ItemKind;

use crate::item::{ItemMap, JsName, LinkItem, LinkJir, Linkage};
use crate::opts::Profile;

use super::*;

fn base_facts(id: TypeId) -> JsFacts {
    JsFacts::plain(id)
}

fn unit_desc(id: TypeId) -> TypeDescriptor {
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: base_facts(id),
    }
}

fn u32_desc(id: TypeId) -> TypeDescriptor {
    let mut js = base_facts(id);
    js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W32,
    });
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js,
    }
}

fn option_desc(
    id: TypeId,
    payload_ty: TypeId,
    none_name: StrId,
    some_name: StrId,
    f0_name: StrId,
) -> TypeDescriptor {
    let mut js = base_facts(id);
    js.is_indirect = true;
    js.needs_clone = true;
    js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 100,
            },
            args: vec![payload_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: none_name,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: some_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: payload_ty,
                            offset: 4,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js,
    }
}

fn ref_desc(id: TypeId, pointee: TypeId, form: PointerForm) -> TypeDescriptor {
    let mut js = base_facts(id);
    js.shape = JsShape::Pointer(form);
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Reference {
            pointee,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js,
    }
}

fn dummy_item(name: &str, interns: Arc<Interns>, arg_ty: TypeId, exported: bool) -> LinkItem {
    let js_name = JsName::new(name.to_owned());
    let body = Body::Function(FnBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: if exported { 2 } else { 1 },
            },
            instantiation: 0,
        },
        locals: mires_object::index_vec::IndexVec::new(),
        blocks: mires_object::index_vec::IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![arg_ty],
            result: TypeId(1),
            abi: AbiSignature::default(),
        },
    });
    let linkage = if exported {
        Linkage::exported(js_name.clone())
    } else {
        Linkage::internal()
    };
    let summary = mires_object::jir::summary::ItemSummary::synthetic_available(
        js_name.clone(),
        Some(body.item()),
    )
    .with_linkage(linkage.clone());
    let jir = LinkJir::from_decoded(
        summary,
        body,
        mires_object::jir::origin::OriginTable::empty(StrId(0)),
        interns,
    );
    LinkItem {
        name: js_name,
        kind: ItemKind::Fn,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage,
        debug_path: name.to_owned(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir,
    }
}

#[test]
fn specializes_null_niche_int_tag_nested_option_and_protects_boundary() {
    let mut interns = Interns::default();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_opt_u32 = TypeId(3);
    let t_opt_opt_u32 = TypeId(4);
    let t_opt_unit = TypeId(5);
    let t_ref_opt_u32 = TypeId(6);
    let t_exported_opt = TypeId(7);

    let mut exported_opt = option_desc(t_exported_opt, t_u32, s_none, s_some, s_f0);
    exported_opt.id = t_exported_opt;
    exported_opt.js.peeled = t_exported_opt;

    for desc in [
        unit_desc(t_unit),
        u32_desc(t_u32),
        option_desc(t_opt_u32, t_u32, s_none, s_some, s_f0),
        option_desc(t_opt_opt_u32, t_opt_u32, s_none, s_some, s_f0),
        option_desc(t_opt_unit, t_unit, s_none, s_some, s_f0),
        ref_desc(t_ref_opt_u32, t_opt_u32, PointerForm::Thin),
        exported_opt,
    ] {
        interns.types.insert(desc);
    }
    let shared = Arc::new(interns);

    let f_int = JsName::new("internal_fn".to_owned());
    let f_exp = JsName::new("exported_fn".to_owned());
    let mut table = BTreeMap::new();
    table.insert(
        f_int.clone(),
        dummy_item("internal_fn", shared.clone(), t_opt_opt_u32, false),
    );
    table.insert(
        f_exp.clone(),
        dummy_item("exported_fn", shared, t_exported_opt, true),
    );
    let reachable = vec![f_int.clone(), f_exp];

    // OptimizerMode::Off makes zero decisions.
    let off_opts = crate::opts::Opts::default();
    let off_plan = specialize_table(
        &mut table.clone(),
        &reachable,
        &reachable,
        &BTreeSet::new(),
        &off_opts,
    );
    assert!(off_plan.is_empty());

    // ReleaseSize runs the same unified pipeline when optimizer == On.
    let size_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSize));
    let size_plan = specialize_table(
        &mut table.clone(),
        &reachable,
        &reachable,
        &BTreeSet::new(),
        &size_opts,
    );
    assert!(!size_plan.is_empty());

    // ReleaseSpeed specializes bottom-up and protects exported boundary enum.
    let spd_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = specialize_table(
        &mut table,
        &reachable,
        &reachable,
        &BTreeSet::new(),
        &spd_opts,
    );
    assert_eq!(
        plan.decisions.get(&t_opt_u32),
        Some(&SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1)
        })
    );
    assert_eq!(
        plan.decisions.get(&t_opt_opt_u32),
        Some(&SpecializedEnumRepr::SentinelNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(0),
        })
    );
    assert_eq!(plan.sentinel_none.as_ref().map(JsName::as_str), Some("$sn"));
    assert_eq!(plan.sentinel_items().len(), 1);
    assert_eq!(
        plan.decisions.get(&t_opt_unit),
        Some(&SpecializedEnumRepr::IntTag { fieldless: true })
    );
    assert!(
        !plan.decisions.contains_key(&t_exported_opt),
        "exported enum must keep baseline EnumRepr::Tag"
    );

    let updated = &table[&f_int].jir.interns().unwrap().types;
    assert!(!updated.is_indirect(t_opt_u32));
    assert!(!updated.is_indirect(t_opt_unit));
    assert!(updated.is_primitive_enum(t_opt_unit));
    assert_eq!(
        updated.get(t_ref_opt_u32).unwrap().js.pointer_form(),
        Some(PointerForm::Slot),
        "&Option<u32> must cascade Thin -> Slot when Option<u32> becomes NullNiche"
    );
    assert_eq!(
        updated.enum_repr(t_exported_opt),
        Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }))
    );
}

fn payload_enum_desc(
    id: TypeId,
    def_hash: u64,
    v0_name: StrId,
    v0_ty: TypeId,
    v1_name: StrId,
    v1_ty: TypeId,
    f0_name: StrId,
) -> TypeDescriptor {
    let mut js = base_facts(id);
    js.is_indirect = true;
    js.needs_clone = true;
    js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: def_hash,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: v0_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: v0_ty,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: v1_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: v1_ty,
                            offset: 4,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js,
    }
}

fn js_value_desc(id: TypeId) -> TypeDescriptor {
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 900,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::Host,
            kind: mires_object::jir::types::AdtKind::Opaque,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(id),
    }
}

fn custom_item(
    name: &str,
    item_id: ItemId,
    semantic: BodySemantic,
    interns: Arc<Interns>,
    arguments: Vec<TypeId>,
    result: TypeId,
    blocks: Vec<BasicBlock>,
) -> LinkItem {
    let body = Body::Function(FnBody {
        item: item_id,
        locals: mires_object::index_vec::IndexVec::new(),
        blocks: mires_object::index_vec::IndexVec::from(blocks),
        semantic,
        signature: Signature {
            arguments,
            result,
            abi: AbiSignature::default(),
        },
    });
    let summary = mires_object::jir::summary::ItemSummary::synthetic_available(
        JsName::from(name),
        Some(item_id),
    );
    let jir = LinkJir::from_decoded(
        summary,
        body,
        mires_object::jir::origin::OriginTable::empty(StrId(0)),
        interns,
    );
    LinkItem {
        name: JsName::new(name.to_owned()),
        kind: ItemKind::Fn,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: name.to_owned(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir,
    }
}

fn dummy_place(ty: TypeId) -> Place {
    Place {
        local: LocalId(0),
        projection: Vec::new(),
        ty,
    }
}

fn dummy_operand(ty: TypeId) -> Operand {
    Operand {
        ty,
        kind: OperandKind::Copy(dummy_place(ty)),
    }
}

#[test]
fn opaque_runtime_allowlist_covers_audited_helpers_and_rejects_boundary_helpers() {
    let mut interns = Interns::default();
    for sym in [
        "write_bytes",
        "compare_bytes",
        "t_alloc_arr",
        "t_alloc_z",
        "t_realloc_arr",
        "t_realloc_arr_checked",
        "t_realloc_ta",
        "t_realloc_ta_checked",
        "t_dealloc_maybe",
        "t_box_new_tracked",
        "_put_tracked",
        "nstr_into_vec",
        "nstr_ascii_lower",
        "bstr_in",
        "bstr_out",
        "bstr_bytes",
        "bstr_of",
        "bstr_sub",
        "bstr_sub_from",
        "bstr_sub_to",
        "bstr_cmp_range",
        "bstr_char",
        "bstr_find_char",
        "bstr_rfind_char",
        "bstr_find_str",
        "bstr_rfind_str",
        "bstr_trim",
        "bstr_trim_start",
        "bstr_trim_end",
        "js_abort",
        "abort_error",
        "nv_grow_u8",
        "nv_grow_i8",
        "nv_grow_u16",
        "nv_grow_i16",
        "nv_grow_u32",
        "nv_grow_i32",
        "nv_grow_f32",
        "nv_grow_f64",
        "nv_with_cap_u8",
        "nv_with_cap_i8",
        "nv_with_cap_u16",
        "nv_with_cap_i16",
        "nv_with_cap_u32",
        "nv_with_cap_i32",
        "nv_with_cap_f32",
        "nv_with_cap_f64",
        "nv_zeroed_u8",
        "nv_zeroed_i8",
        "nv_zeroed_u16",
        "nv_zeroed_i16",
        "nv_zeroed_u32",
        "nv_zeroed_i32",
        "nv_zeroed_f32",
        "nv_zeroed_f64",
    ] {
        let id = interns.intern_str(sym);
        assert!(
            is_representation_opaque_runtime(
                &Callee::Runtime {
                    member: id,
                    sysroot: true,
                },
                &interns,
            ),
            "sysroot helper `{sym}` must be representation-opaque"
        );
        assert!(
            !is_representation_opaque_runtime(
                &Callee::Runtime {
                    member: id,
                    sysroot: false,
                },
                &interns,
            ),
            "non-sysroot helper `{sym}` must never be treated as opaque"
        );
    }
    for boundary in [
        "host_try",
        "host_spawn",
        "host_future_promise",
        "host_str_to_lowercase",
        "bstr_boundary",
        "bstr_ref",
        "bstr_ref_in",
        "bstr_str_in",
        "bstr_utf8_bytes",
        "map_new",
        "map_get",
        "map_set",
    ] {
        let id = interns.intern_str(boundary);
        assert!(
            !is_representation_opaque_runtime(
                &Callee::Runtime {
                    member: id,
                    sysroot: true,
                },
                &interns,
            ),
            "boundary helper `{boundary}` must NOT be in is_representation_opaque_runtime"
        );
    }
}

#[test]
fn opaque_runtime_host_try_async_foreign_and_dead_branch_specialize_internal_enums() {
    use mires_object::jir::semantic::{Call, DirectItemRef};

    let mut interns = Interns::default();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_leaf = interns.intern_str("Leaf");
    let s_edge = interns.intern_str("Edge");
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_pending = interns.intern_str("Pending");
    let s_ready = interns.intern_str("Ready");
    let s_f0 = interns.intern_str("_0");
    let _s_empty = interns.intern_str("");
    let s_t_alloc_arr = interns.intern_str("t_alloc_arr");
    let s_write_bytes = interns.intern_str("write_bytes");
    let s_nv_grow_u8 = interns.intern_str("nv_grow_u8");
    let s_bstr_boundary = interns.intern_str("bstr_boundary");
    let s_host_try = interns.intern_str("mires.host.try");
    let s_host_fp = interns.intern_str("mires.host.futurepromise");
    let s_poll_result_key = interns.intern_str("poll_result");
    let s_poll_result_name = interns.intern_str("poll_result_fn");
    let s_panic_sym = interns.intern_str("rust_begin_unwind");
    let s_ext_sym = interns.intern_str("external_c_fn");
    let s_v1_name = interns.intern_str("v1_only_fn");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_js = TypeId(3);
    let t_entry = TypeId(4);
    let t_opt_u32 = TypeId(5);
    let t_try_res = TypeId(6);
    let t_poll_res = TypeId(7);
    let t_boundary_enum = TypeId(8);
    let t_foreign_enum = TypeId(9);
    let t_closure = TypeId(10);
    let t_coro = TypeId(11);
    let t_ref_coro = TypeId(12);

    let closure_def = DefinitionId {
        crate_id: 1,
        local_hash: 500,
    };
    let closure_item_id = ItemId {
        definition: closure_def,
        instantiation: t_closure.0,
    };
    let poll_item_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 501,
        },
        instantiation: 0,
    };
    let v1_item_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 502,
        },
        instantiation: 0,
    };

    let mut closure_desc = TypeDescriptor {
        id: t_closure,
        name: None,
        kind: TypeKind::Closure {
            def: closure_def,
            upvars: vec![t_entry, t_opt_u32],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(mires_object::jir::types::DropKind::Structural),
        js: base_facts(t_closure),
    };
    closure_desc.js.is_indirect = true;

    let mut coro_desc = TypeDescriptor {
        id: t_coro,
        name: None,
        kind: TypeKind::Coroutine(CoroutineDesc {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 503,
            },
            upvars: vec![t_opt_u32],
            saved_locals: mires_object::index_vec::IndexVec::from(vec![SavedLocal {
                key: s_f0,
                ty: t_entry,
            }]),
            states: vec![vec![], vec![SavedLocalId(0)]],
        }),
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_coro),
    };
    coro_desc.js.is_indirect = true;

    for desc in [
        unit_desc(t_unit),
        u32_desc(t_u32),
        js_value_desc(t_js),
        payload_enum_desc(t_entry, 200, s_leaf, t_u32, s_edge, t_u32, s_f0),
        option_desc(t_opt_u32, t_u32, s_none, s_some, s_f0),
        payload_enum_desc(t_try_res, 201, s_ok, t_u32, s_err, t_js, s_f0),
        option_desc(t_poll_res, t_try_res, s_pending, s_ready, s_f0),
        payload_enum_desc(t_boundary_enum, 202, s_leaf, t_u32, s_edge, t_u32, s_f0),
        payload_enum_desc(t_foreign_enum, 203, s_leaf, t_u32, s_edge, t_u32, s_f0),
        closure_desc,
        coro_desc,
        ref_desc(t_ref_coro, t_coro, PointerForm::Thin),
    ] {
        interns.types.insert(desc);
    }
    let shared = Arc::new(interns);

    let mk_call = |callee: Callee,
                   semantic: CallSemantic,
                   arguments: Vec<Operand>,
                   dest_ty: TypeId,
                   next: BlockId| BasicBlock {
        cleanup: false,
        statements: Vec::new(),
        terminator: Terminator::Call(Call {
            callee,
            semantic,
            arguments,
            destination: dummy_place(dest_ty),
            target: Some(next),
            unwind: Unwind::Continue,
            track_caller: crate::jir::origin::CallerLocation::None,
        }),
    };

    // Main offered function exercises:
    // bb0: RuntimeCheck(false) switch -> dead bb1 (calls non-offered v1_only_fn(Entry)), live bb2
    // bb2: opaque sysroot Runtime `t_alloc_arr(Entry)`
    // bb3: opaque sysroot Runtime `write_bytes(Option<u32>)`
    // bb4: opaque sysroot Runtime `nv_grow_u8(Entry)`
    // bb5: `mires.host.try(closure_capturing_Entry_and_Option)` -> Result<u32, JsValue>
    // bb6: `mires.host.futurepromise(coro_saving_Entry)` with `poll_result` -> JsValue
    // bb7: internal offered `Callee::Foreign(rust_begin_unwind)` with `Option<u32>`
    // bb8: non-opaque sysroot `bstr_boundary(BoundaryEnum)` -> MUST protect BoundaryEnum
    // bb9: unresolved `Callee::Foreign(external_c_fn)` with `ForeignEnum` -> MUST protect ForeignEnum
    // bb10: Return
    let blocks = vec![
        BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Switch {
                discriminant: Operand {
                    ty: t_u32,
                    kind: OperandKind::RuntimeCheck(false),
                },
                targets: vec![(1, BlockId(1))],
                otherwise: BlockId(2),
            },
        },
        mk_call(
            Callee::Direct(DirectItemRef {
                item: v1_item_id,
                link_name: s_v1_name,
            }),
            CallSemantic::Ordinary,
            vec![dummy_operand(t_entry)],
            t_unit,
            BlockId(10),
        ),
        mk_call(
            Callee::Runtime {
                member: s_t_alloc_arr,
                sysroot: true,
            },
            CallSemantic::Ordinary,
            vec![dummy_operand(t_entry)],
            t_entry,
            BlockId(3),
        ),
        mk_call(
            Callee::Runtime {
                member: s_write_bytes,
                sysroot: true,
            },
            CallSemantic::Ordinary,
            vec![dummy_operand(t_opt_u32)],
            t_unit,
            BlockId(4),
        ),
        mk_call(
            Callee::Runtime {
                member: s_nv_grow_u8,
                sysroot: true,
            },
            CallSemantic::Ordinary,
            vec![dummy_operand(t_entry)],
            t_unit,
            BlockId(5),
        ),
        mk_call(
            Callee::Direct(DirectItemRef {
                item: closure_item_id,
                link_name: s_host_try,
            }),
            CallSemantic::Host(HostPayload::Marker {
                section: s_host_try,
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                helpers: Vec::new(),
            }),
            vec![dummy_operand(t_closure)],
            t_try_res,
            BlockId(6),
        ),
        mk_call(
            Callee::Direct(DirectItemRef {
                item: poll_item_id,
                link_name: s_host_fp,
            }),
            CallSemantic::Host(HostPayload::Marker {
                section: s_host_fp,
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                helpers: vec![(
                    s_poll_result_key,
                    DirectItemRef {
                        item: poll_item_id,
                        link_name: s_poll_result_name,
                    },
                )],
            }),
            vec![dummy_operand(t_coro)],
            t_js,
            BlockId(7),
        ),
        mk_call(
            Callee::Foreign {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 99,
                },
                symbol: s_panic_sym,
            },
            CallSemantic::Ordinary,
            vec![dummy_operand(t_opt_u32)],
            t_unit,
            BlockId(8),
        ),
        mk_call(
            Callee::Runtime {
                member: s_bstr_boundary,
                sysroot: true,
            },
            CallSemantic::Ordinary,
            vec![dummy_operand(t_boundary_enum)],
            t_unit,
            BlockId(9),
        ),
        mk_call(
            Callee::Foreign {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 100,
                },
                symbol: s_ext_sym,
            },
            CallSemantic::Ordinary,
            vec![dummy_operand(t_foreign_enum)],
            t_unit,
            BlockId(10),
        ),
        BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Return,
        },
    ];

    let ret_block = vec![BasicBlock {
        cleanup: false,
        statements: Vec::new(),
        terminator: Terminator::Return,
    }];

    let f_main = JsName::new("main_fn".to_owned());
    let f_closure = JsName::new("closure_body".to_owned());
    let f_closure_drop = JsName::new("closure_drop".to_owned());
    let f_poll = JsName::new("poll_result_fn".to_owned());
    let f_panic = JsName::new("rust_begin_unwind".to_owned());

    let mut table = BTreeMap::new();
    table.insert(
        f_main.clone(),
        custom_item(
            "main_fn",
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            BodySemantic::Ordinary,
            shared.clone(),
            Vec::new(),
            t_unit,
            blocks,
        ),
    );
    table.insert(
        f_closure.clone(),
        custom_item(
            "closure_body",
            closure_item_id,
            BodySemantic::Ordinary,
            shared.clone(),
            vec![t_closure],
            t_u32,
            ret_block.clone(),
        ),
    );
    table.insert(
        f_closure_drop.clone(),
        custom_item(
            "closure_drop",
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 504,
                },
                instantiation: 0,
            },
            BodySemantic::DropGlue {
                ty: t_closure,
                loop_bound: DropGlueLoop::General,
            },
            shared.clone(),
            vec![t_closure],
            t_unit,
            ret_block.clone(),
        ),
    );
    table.insert(
        f_poll.clone(),
        custom_item(
            "poll_result_fn",
            poll_item_id,
            BodySemantic::Ordinary,
            shared.clone(),
            vec![t_ref_coro, t_js],
            t_poll_res,
            ret_block.clone(),
        ),
    );
    table.insert(
        f_panic.clone(),
        custom_item(
            "rust_begin_unwind",
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 505,
                },
                instantiation: 0,
            },
            BodySemantic::Ordinary,
            shared,
            vec![t_opt_u32],
            t_unit,
            ret_block,
        ),
    );

    let reachable = vec![
        f_main.clone(),
        f_closure,
        f_closure_drop.clone(),
        f_poll.clone(),
        f_panic.clone(),
    ];
    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let mut table_unspec = table.clone();
    let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);

    assert!(
        matches!(
            plan.decisions.get(&t_entry),
            Some(SpecializedEnumRepr::TaggedInt(_))
        ),
        "internal payload enum behind opaque runtime/host_try/futurepromise/dead-branch must specialize to TaggedInt, got {:?}",
        plan.decisions.get(&t_entry)
    );
    assert_eq!(
        plan.decisions.get(&t_opt_u32),
        Some(&SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1)
        }),
        "internal Option<u32> must get NullNiche"
    );
    assert!(
        !plan.decisions.contains_key(&t_try_res),
        "Result<u32, JsValue> returned by host_try must keep EnumRepr::Tag"
    );
    assert!(
        !plan.decisions.contains_key(&t_poll_res),
        "Poll<Result<u32, JsValue>> returned by poll_result must keep EnumRepr::Tag"
    );
    assert!(
        !plan.decisions.contains_key(&t_boundary_enum),
        "enum crossing bstr_boundary must keep EnumRepr::Tag"
    );
    assert!(
        !plan.decisions.contains_key(&t_foreign_enum),
        "enum crossing unresolved Callee::Foreign must keep EnumRepr::Tag"
    );

    // Negative check: if the closure body is NOT offered (fallback), `mires.host.try`
    // must conservatively exclude the closure's captured enums (`Entry` and `Option<u32>`).
    let offered_without_closure = vec![f_main, f_closure_drop, f_poll, f_panic];
    let fallback_plan = specialize_table(
        &mut table_unspec,
        &reachable,
        &offered_without_closure,
        &BTreeSet::new(),
        &opts,
    );
    assert!(
        !fallback_plan.decisions.contains_key(&t_entry),
        "non-offered closure body in host_try must conservatively protect captured Entry"
    );
    assert!(
        !fallback_plan.decisions.contains_key(&t_opt_u32),
        "non-offered closure body in host_try must conservatively protect captured Option<u32>"
    );
}

#[test]
fn sentinel_niche_covers_option_jsvalue_nested_options_triple_fallback_and_chunks() {
    let mut interns = Interns::default();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_f1 = interns.intern_str("_1");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_js = TypeId(3);
    let t_opt_js = TypeId(4);
    let t_opt_opt_js = TypeId(5);
    let t_opt_u32 = TypeId(6);
    let t_opt_opt_u32 = TypeId(7);
    let t_opt_opt_opt_u32 = TypeId(8);
    let t_ref_opt_js = TypeId(9);
    let t_exported_opt_js = TypeId(10);
    let t_zst_prefix_opt = TypeId(11);

    let mut zst_prefix_opt = option_desc(t_zst_prefix_opt, t_u32, s_none, s_some, s_f1);
    if let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &mut zst_prefix_opt.kind
    {
        variants[VariantIdx(1)].fields = IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: t_unit,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_f1),
                ty: t_u32,
                offset: 4,
            },
        ]);
    }

    for desc in [
        unit_desc(t_unit),
        u32_desc(t_u32),
        js_value_desc(t_js),
        option_desc(t_opt_js, t_js, s_none, s_some, s_f0),
        option_desc(t_opt_opt_js, t_opt_js, s_none, s_some, s_f0),
        option_desc(t_opt_u32, t_u32, s_none, s_some, s_f0),
        option_desc(t_opt_opt_u32, t_opt_u32, s_none, s_some, s_f0),
        option_desc(t_opt_opt_opt_u32, t_opt_opt_u32, s_none, s_some, s_f0),
        ref_desc(t_ref_opt_js, t_opt_js, PointerForm::Thin),
        option_desc(t_exported_opt_js, t_js, s_none, s_some, s_f0),
        zst_prefix_opt,
    ] {
        interns.types.insert(desc);
    }
    let shared = Arc::new(interns);

    let f_int = JsName::new("internal_fn".to_owned());
    let f_exp = JsName::new("exported_fn".to_owned());
    let f_clash = JsName::new("$sn".to_owned());
    let mut table = BTreeMap::new();
    table.insert(
        f_int.clone(),
        dummy_item("internal_fn", shared.clone(), t_opt_opt_opt_u32, false),
    );
    table.insert(
        f_exp.clone(),
        dummy_item("exported_fn", shared.clone(), t_exported_opt_js, true),
    );
    let reachable = vec![f_int.clone(), f_exp.clone()];

    let spd_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let mut t1 = table.clone();
    let plan = specialize_table(&mut t1, &reachable, &reachable, &BTreeSet::new(), &spd_opts);

    assert_eq!(
        plan.decisions.get(&t_opt_js),
        Some(&SpecializedEnumRepr::SentinelNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(0),
        }),
        "Option<JsValue> must use SentinelNiche (host JsValue cannot equal private $sn)"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_opt_js),
        Some(&SpecializedEnumRepr::IntTag { fieldless: false }),
        "Option<Option<JsValue>> must fall back to IntTag (inner already inhabits $sn)"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_u32),
        Some(&SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        })
    );
    assert_eq!(
        plan.decisions.get(&t_opt_opt_u32),
        Some(&SpecializedEnumRepr::SentinelNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(0),
        }),
        "Option<Option<u32>> must use SentinelNiche (inner NullNiche inhabits null, not $sn)"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_opt_opt_u32),
        Some(&SpecializedEnumRepr::IntTag { fieldless: false }),
        "Option<Option<Option<u32>>> must fall back to IntTag (inner inhabits both null and $sn)"
    );
    assert_eq!(
        plan.decisions.get(&t_zst_prefix_opt),
        Some(&SpecializedEnumRepr::SentinelNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(1),
        }),
        "2-variant enum with leading ZST field must use SentinelNiche at some_field=1"
    );
    assert!(
        !plan.decisions.contains_key(&t_exported_opt_js),
        "exported Option<JsValue> must stay baseline Tag"
    );
    assert_eq!(plan.sentinel_none.as_ref().map(JsName::as_str), Some("$sn"));
    let sent_items = plan.sentinel_items();
    assert_eq!(sent_items.len(), 1);
    assert_eq!(sent_items[0].name.as_str(), "$sn");
    assert!(sent_items[0].js.contains("const $sn = {};"));

    let updated = &t1[&f_int].jir.interns().unwrap().types;
    assert_eq!(updated.sentinel_none(), Some("$sn"));
    assert!(!updated.is_indirect(t_opt_js));
    assert!(!updated.needs_clone(t_opt_js));
    assert_eq!(
        updated.get(t_ref_opt_js).unwrap().js.pointer_form(),
        Some(PointerForm::Slot),
        "&Option<JsValue> must cascade Thin -> Slot"
    );
    assert_eq!(
        updated
            .field(t_zst_prefix_opt, Some(VariantIdx(1)), FieldIdx(1))
            .unwrap()
            .key,
        FieldKey::Transparent,
        "SentinelNiche some_field projection must be FieldKey::Transparent"
    );

    // Collision avoidance when `$sn` is already taken in the program.
    let mut t_clash = table.clone();
    t_clash.insert(f_clash.clone(), dummy_item("$sn", shared, t_unit, false));
    let plan_clash = specialize_table(
        &mut t_clash,
        &[f_int.clone(), f_exp, f_clash],
        &reachable,
        &BTreeSet::new(),
        &spd_opts,
    );
    assert_eq!(
        plan_clash.sentinel_none.as_ref().map(JsName::as_str),
        Some("$sn$1")
    );

    // Chunked mode must disable SentinelNiche cleanly (falls back to IntTag, no sentinel item).
    let chunked_opts = spd_opts.clone().with_module(
        crate::opts::EsmConfig::default()
            .try_with_chunks(vec![(
                crate::opts::ChunkName::parse("extra").unwrap(),
                "exported_fn".to_owned(),
            )])
            .unwrap(),
    );
    let mut t_chunked = table.clone();
    let plan_chunked = specialize_table(
        &mut t_chunked,
        &reachable,
        &reachable,
        &BTreeSet::new(),
        &chunked_opts,
    );
    assert_eq!(
        plan_chunked.decisions.get(&t_opt_js),
        Some(&SpecializedEnumRepr::IntTag { fieldless: false })
    );
    assert_eq!(
        plan_chunked.decisions.get(&t_opt_opt_u32),
        Some(&SpecializedEnumRepr::IntTag { fieldless: false })
    );
    assert!(plan_chunked.sentinel_none.is_none());
    assert!(plan_chunked.sentinel_items().is_empty());

    // Attribute-discovered chunks in ESM mode must also disable SentinelNiche.
    let discovered_opts = spd_opts.with_module(crate::opts::EsmConfig::default());
    let mut t_discovered = table;
    t_discovered
        .get_mut(&JsName::new("exported_fn".to_owned()))
        .unwrap()
        .linkage =
        crate::item::Linkage::exported("exported_fn".into()).with_chunk("island".to_owned());
    let plan_discovered = specialize_table(
        &mut t_discovered,
        &reachable,
        &reachable,
        &BTreeSet::new(),
        &discovered_opts,
    );
    assert_eq!(
        plan_discovered.decisions.get(&t_opt_js),
        Some(&SpecializedEnumRepr::IntTag { fieldless: false })
    );
    assert!(plan_discovered.sentinel_none.is_none());
    assert!(plan_discovered.sentinel_items().is_empty());
}

#[test]
fn exported_host_hashmap_excludes_map_entry_option_across_cgus_but_internal_does_not() {
    let mk_struct = |id: TypeId, def_hash: u64, name: StrId, fields: Vec<FieldDescriptor>| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name,
                    fields: IndexVec::from(fields),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };
    let mk_host_hm = |id: TypeId,
                      def_hash: u64,
                      key_ty: TypeId,
                      val_ty: TypeId,
                      raw_ty: TypeId,
                      hm_name: StrId,
                      raw_field: StrId| {
        let field = FieldDescriptor {
            key: FieldKey::Name(raw_field),
            ty: raw_ty,
            offset: 0,
        };
        let mut js = base_facts(id);
        js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: raw_ty,
        });
        js.peeled = raw_ty;
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: def_hash,
                },
                args: vec![key_ty, val_ty],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: hm_name,
                    fields: IndexVec::from(vec![field]),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostHashMap,
                        ..Default::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_raw = TypeId(3);
    let t_exp_val = TypeId(10);
    let t_nested_val = TypeId(11);
    let t_int_val = TypeId(12);
    let t_exp_hm = TypeId(20);
    let t_nested_hm = TypeId(21);
    let t_exp_zst_hm = TypeId(22);
    let t_int_hm = TypeId(23);
    let t_config = TypeId(24);
    let t_opt_exp_val = TypeId(30);
    let t_cell_exp_val = TypeId(31);
    let t_entry_exp_val = TypeId(32);
    let t_opt_nested_val = TypeId(33);
    let t_opt_zst = TypeId(34);
    let t_opt_int_val = TypeId(35);
    let t_cell_int_val = TypeId(36);
    let t_entry_int_val = TypeId(37);

    // CGU 1 (exported items): has `HostHashMap<u32, ExportedVal>`, `Config { map: HostHashMap<u32, NestedVal> }`,
    // and `HostHashMap<u32, ()>`, with NO `MapEntry` or `Option` descriptors locally.
    let mut cgu1 = Interns::default();
    let c1_hm = cgu1.intern_str("HashMap");
    let c1_raw = cgu1.intern_str("raw");
    let c1_x = cgu1.intern_str("x");
    let c1_ev = cgu1.intern_str("ExportedVal");
    let c1_nv = cgu1.intern_str("NestedVal");
    let c1_cfg = cgu1.intern_str("Config");
    let c1_map = cgu1.intern_str("map");
    for desc in [
        unit_desc(t_unit),
        u32_desc(t_u32),
        js_value_desc(t_raw),
        mk_struct(
            t_exp_val,
            701,
            c1_ev,
            vec![FieldDescriptor {
                key: FieldKey::Name(c1_x),
                ty: t_u32,
                offset: 0,
            }],
        ),
        mk_struct(
            t_nested_val,
            702,
            c1_nv,
            vec![FieldDescriptor {
                key: FieldKey::Name(c1_x),
                ty: t_u32,
                offset: 0,
            }],
        ),
        mk_host_hm(t_exp_hm, 710, t_u32, t_exp_val, t_raw, c1_hm, c1_raw),
        mk_host_hm(t_nested_hm, 711, t_u32, t_nested_val, t_raw, c1_hm, c1_raw),
        mk_host_hm(t_exp_zst_hm, 712, t_u32, t_unit, t_raw, c1_hm, c1_raw),
        mk_struct(
            t_config,
            720,
            c1_cfg,
            vec![FieldDescriptor {
                key: FieldKey::Name(c1_map),
                ty: t_nested_hm,
                offset: 0,
            }],
        ),
    ] {
        cgu1.types.insert(desc);
    }

    // CGU 2 (internal map operations): different StrId layout, holds `MapEntry<ExportedVal>`,
    // `Option<NestedVal>`, `Option<()>`, and an internal-only `HostHashMap<u32, InternalVal>`
    // with its `MapEntry<InternalVal>` / `Option<InternalVal>`.
    let mut cgu2 = Interns::default();
    let _pad1 = cgu2.intern_str("decoy_str_0");
    let _pad2 = cgu2.intern_str("decoy_str_1");
    let c2_none = cgu2.intern_str("None");
    let c2_some = cgu2.intern_str("Some");
    let c2_f0 = cgu2.intern_str("_0");
    let c2_hm = cgu2.intern_str("HashMap");
    let c2_raw = cgu2.intern_str("raw");
    let c2_entry = cgu2.intern_str("MapEntry");
    let c2_value = cgu2.intern_str("value");
    let c2_cell = cgu2.intern_str("Cell");
    let c2_iv = cgu2.intern_str("InternalVal");
    let c2_x = cgu2.intern_str("x");

    let mk_cell = |id: TypeId, def_hash: u64, inner: TypeId| {
        let field = FieldDescriptor {
            key: FieldKey::Transparent,
            ty: inner,
            offset: 0,
        };
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: inner,
        });
        js.peeled = inner;
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: def_hash,
                },
                args: vec![inner],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: c2_cell,
                    fields: IndexVec::from(vec![field]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };
    let mk_map_entry = |id: TypeId, def_hash: u64, val_ty: TypeId, cell_ty: TypeId| {
        let field = FieldDescriptor {
            key: FieldKey::Name(c2_value),
            ty: cell_ty,
            offset: 0,
        };
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: def_hash,
                },
                args: vec![val_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: c2_entry,
                    fields: IndexVec::from(vec![field]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };

    // `t_opt_exp_val` omits `BoundaryKind::Option` to verify `MapEntry` field peeling alone excludes it.
    let opt_exp = option_desc(t_opt_exp_val, t_exp_val, c2_none, c2_some, c2_f0);
    // `t_opt_nested_val` has `EnumBoundaryKind::Option` with no `MapEntry` descriptor.
    let mut opt_nested = option_desc(t_opt_nested_val, t_nested_val, c2_none, c2_some, c2_f0);
    opt_nested.enum_meta_mut().unwrap().boundary_kind = EnumBoundaryKind::Option;
    // `t_opt_zst` would become `IntTag { fieldless: true }` if not excluded.
    let mut opt_zst = option_desc(t_opt_zst, t_unit, c2_none, c2_some, c2_f0);
    opt_zst.enum_meta_mut().unwrap().boundary_kind = EnumBoundaryKind::Option;
    // `t_opt_int_val` belongs only to an internal non-exported `HostHashMap`.
    let mut opt_int = option_desc(t_opt_int_val, t_int_val, c2_none, c2_some, c2_f0);
    opt_int.enum_meta_mut().unwrap().boundary_kind = EnumBoundaryKind::Option;

    for desc in [
        unit_desc(t_unit),
        u32_desc(t_u32),
        js_value_desc(t_raw),
        mk_struct(
            t_int_val,
            703,
            c2_iv,
            vec![FieldDescriptor {
                key: FieldKey::Name(c2_x),
                ty: t_u32,
                offset: 0,
            }],
        ),
        mk_host_hm(t_int_hm, 713, t_u32, t_int_val, t_raw, c2_hm, c2_raw),
        opt_exp,
        mk_cell(t_cell_exp_val, 730, t_opt_exp_val),
        mk_map_entry(t_entry_exp_val, 731, t_exp_val, t_cell_exp_val),
        opt_nested,
        opt_zst,
        opt_int,
        mk_cell(t_cell_int_val, 732, t_opt_int_val),
        mk_map_entry(t_entry_int_val, 733, t_int_val, t_cell_int_val),
    ] {
        cgu2.types.insert(desc);
    }

    let shared_cgu1 = Arc::new(cgu1);
    let shared_cgu2 = Arc::new(cgu2);

    let f_exp_direct = JsName::new("exported_direct".to_owned());
    let f_exp_nested = JsName::new("exported_nested".to_owned());
    let f_internal = JsName::new("internal_map_fn".to_owned());

    let mut exp_nested_item = dummy_item("exported_nested", shared_cgu1.clone(), t_config, true);
    exp_nested_item
        .jir
        .body_mut()
        .unwrap()
        .as_fn_mut()
        .unwrap()
        .signature
        .result = t_exp_zst_hm;

    let mut table = BTreeMap::new();
    table.insert(
        f_exp_direct.clone(),
        dummy_item("exported_direct", shared_cgu1, t_exp_hm, true),
    );
    table.insert(f_exp_nested.clone(), exp_nested_item);
    table.insert(
        f_internal.clone(),
        dummy_item("internal_map_fn", shared_cgu2, t_int_hm, false),
    );
    let reachable = vec![f_exp_direct, f_exp_nested, f_internal.clone()];
    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);

    assert!(
        !plan.decisions.contains_key(&t_opt_exp_val),
        "exported HostHashMap must exclude MapEntry<ExportedVal>'s Option<ExportedVal> across CGUs"
    );
    assert!(
        !plan.decisions.contains_key(&t_opt_nested_val),
        "HostHashMap nested in an exported struct must exclude Option<NestedVal>"
    );
    assert!(
        !plan.decisions.contains_key(&t_opt_zst),
        "exported HostHashMap<K, ()> must exclude Option<()> from IntTag specialization"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_int_val),
        Some(&SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        }),
        "internal non-exported HostHashMap must keep full NullNiche optimization on Option<InternalVal>"
    );
    let updated_cgu2 = &table[&f_internal].jir.interns().unwrap().types;
    assert_eq!(
        updated_cgu2.enum_repr(t_opt_exp_val),
        Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }))
    );
    assert_eq!(
        updated_cgu2.enum_repr(t_opt_zst),
        Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }))
    );
}

#[test]
fn unified_closure_markers_preserve_internal_enum_specialization_and_protect_unoffered_drop() {
    let mut interns = Interns::default();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_cb_once = interns.intern_str("mires.host.callbackonce");
    let s_cb_mut = interns.intern_str("mires.host.callbackmut");
    let s_cb_disp = interns.intern_str("mires.host.callbackdisposable");
    let s_cb_scoped = interns.intern_str("mires.host.callbackscopedmut");

    let t_u32 = TypeId(10);
    let t_js = TypeId(11);
    let t_opt_once = TypeId(20);
    let t_opt_mut = TypeId(21);
    let t_opt_disp = TypeId(22);
    let t_opt_scoped_cap = TypeId(23);
    let t_opt_scoped_out = TypeId(24);
    let t_cl_once = TypeId(30);
    let t_cl_mut = TypeId(31);
    let t_cl_disp = TypeId(32);
    let t_cl_scoped_f = TypeId(33);
    let t_cl_scoped_s = TypeId(34);

    let mk_closure = |id: TypeId, def_hash: u64, upvars: Vec<TypeId>, needs_drop: bool| {
        let mut desc = TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                upvars,
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()).with_drop(
                if needs_drop {
                    DropKind::Structural
                } else {
                    DropKind::None
                },
            ),
            js: base_facts(id),
        };
        desc.js.is_indirect = true;
        desc
    };

    for desc in [
        u32_desc(t_u32),
        js_value_desc(t_js),
        option_desc(t_opt_once, t_u32, s_none, s_some, s_f0),
        option_desc(t_opt_mut, t_u32, s_none, s_some, s_f0),
        option_desc(t_opt_disp, t_u32, s_none, s_some, s_f0),
        option_desc(t_opt_scoped_cap, t_u32, s_none, s_some, s_f0),
        option_desc(t_opt_scoped_out, t_u32, s_none, s_some, s_f0),
        mk_closure(t_cl_once, 30, vec![t_opt_once], true),
        mk_closure(t_cl_mut, 31, vec![t_opt_mut], false),
        mk_closure(t_cl_disp, 32, vec![t_opt_disp], true),
        mk_closure(t_cl_scoped_f, 33, vec![t_opt_scoped_cap], false),
        mk_closure(t_cl_scoped_s, 34, Vec::new(), false),
    ] {
        interns.types.insert(desc);
    }
    let shared = Arc::new(interns);

    let mk_fn = |name: &str, def_hash: u64, inst: u128, args: Vec<TypeId>, result: TypeId| {
        let mut item = dummy_item(name, shared.clone(), result, false);
        let id = ItemId {
            definition: mires_object::jir::semantic::DefinitionId {
                crate_id: 1,
                local_hash: def_hash,
            },
            instantiation: inst,
        };
        if let Some(summary) = item.jir.summary_mut() {
            summary.key.item = Some(id);
        }
        let body = item.jir.body_mut().unwrap().as_fn_mut().unwrap();
        body.item = id;
        body.signature.arguments = args;
        body.signature.result = result;
        item
    };
    let mk_glue = |name: &str, def_hash: u64, ty: TypeId| {
        let mut item = mk_fn(name, def_hash, ty.0, vec![ty], t_u32);
        item.jir.body_mut().unwrap().as_fn_mut().unwrap().semantic = BodySemantic::DropGlue {
            ty,
            loop_bound: DropGlueLoop::General,
        };
        item
    };
    let mk_marker_call =
        |id: u32, section: mires_object::jir::interns::StrId, args: Vec<TypeId>, dest: TypeId| {
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: ItemId {
                            definition: mires_object::jir::semantic::DefinitionId {
                                crate_id: 1,
                                local_hash: 900 + u64::from(id),
                            },
                            instantiation: u128::from(id),
                        },
                        link_name: section,
                    }),
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section,
                        def: mires_object::jir::semantic::DefinitionId {
                            crate_id: 1,
                            local_hash: 900 + u64::from(id),
                        },
                        helpers: Vec::new(),
                    }),
                    arguments: args.into_iter().map(dummy_operand).collect(),
                    destination: dummy_place(dest),
                    target: Some(BlockId(id + 1)),
                    unwind: Unwind::Continue,
                    track_caller: crate::jir::origin::CallerLocation::None,
                }),
            }
        };

    let mut main = mk_fn("main_closures", 1, 1, Vec::new(), t_u32);
    {
        let fn_body = main.jir.body_mut().unwrap().as_fn_mut().unwrap();
        fn_body.locals = Vec::new().into();
        fn_body.blocks = vec![
            mk_marker_call(0, s_cb_once, vec![t_cl_once], t_js),
            mk_marker_call(1, s_cb_mut, vec![t_cl_mut], t_js),
            mk_marker_call(2, s_cb_disp, vec![t_cl_disp], t_js),
            mk_marker_call(
                3,
                s_cb_scoped,
                vec![t_cl_scoped_f, t_cl_scoped_s],
                t_opt_scoped_out,
            ),
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ]
        .into();
    }

    let items = [
        ("main_closures", main),
        (
            "cl_once_drop",
            mk_fn("cl_once_drop", 30, t_cl_once.0, vec![t_cl_once, t_js], t_js),
        ),
        ("drop_cl_once", mk_glue("drop_cl_once", 40, t_cl_once)),
        (
            "cl_mut",
            mk_fn("cl_mut", 31, t_cl_mut.0, vec![t_cl_mut, t_js], t_js),
        ),
        (
            "cl_disp",
            mk_fn("cl_disp", 32, t_cl_disp.0, vec![t_cl_disp, t_js], t_js),
        ),
        ("drop_cl_disp", mk_glue("drop_cl_disp", 42, t_cl_disp)),
        (
            "cl_scoped_f",
            mk_fn(
                "cl_scoped_f",
                33,
                t_cl_scoped_f.0,
                vec![t_cl_scoped_f, t_js],
                t_js,
            ),
        ),
        (
            "cl_scoped_s",
            mk_fn(
                "cl_scoped_s",
                34,
                t_cl_scoped_s.0,
                vec![t_cl_scoped_s, t_js],
                t_opt_scoped_out,
            ),
        ),
    ];

    let mut table = BTreeMap::new();
    let mut reachable = Vec::new();
    for (name, item) in items {
        let js_name = JsName::new(name.to_owned());
        reachable.push(js_name.clone());
        table.insert(js_name, item);
    }
    // Offer everything except `drop_cl_disp` to verify both positive specialization and
    // conservative protection when a drop-glue item is not offered to JIR lowering.
    let offered: Vec<JsName> = reachable
        .iter()
        .filter(|n| n.as_str() != "drop_cl_disp")
        .cloned()
        .collect();
    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
    let null_niche = Some(&SpecializedEnumRepr::NullNiche {
        none_variant: VariantIdx(0),
        some_variant: VariantIdx(1),
    });
    assert_eq!(
        plan.decisions.get(&t_opt_once),
        null_niche,
        "offered callbackonce closure + drop glue must keep NullNiche on captured enum"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_mut),
        null_niche,
        "offered callbackmut closure must keep NullNiche on captured enum"
    );
    assert!(
        !plan.decisions.contains_key(&t_opt_disp),
        "callbackdisposable with non-offered drop glue must conservatively protect captured enum"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_scoped_cap),
        null_niche,
        "offered callbackscopedmut closures must keep NullNiche on captured enum"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_scoped_out),
        null_niche,
        "offered callbackscopedmut must keep NullNiche on opaque Out return enum"
    );
}

fn make_zst_callable_desc(
    id: TypeId,
    def_hash: u64,
    fn_def_link: Option<mires_object::jir::interns::StrId>,
) -> TypeDescriptor {
    let def = DefinitionId {
        crate_id: 1,
        local_hash: def_hash,
    };
    let kind = match fn_def_link {
        Some(link_name) => TypeKind::FnDef {
            def,
            sig: mires_object::jir::interns::SigId(0),
            instance: Some(mires_object::jir::semantic::DirectItemRef {
                item: ItemId {
                    definition: def,
                    instantiation: id.0,
                },
                link_name,
            }),
        },
        None => TypeKind::Closure {
            def,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
    };
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::zst(),
        js: base_facts(id),
    }
}

#[test]
fn module_ops_markers_preserve_internal_enums_and_protect_unoffered_inits() {
    let mut interns = Interns::default();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_init = interns.intern_str("mires.host.init");
    let s_once = interns.intern_str("mires.host.once");
    let s_import_chunk = interns.intern_str("mires.host.importchunk");
    let s_fn_link = interns.intern_str("fn_once_offered");

    let (t_u32, t_js, t_str, t_ref_str) = (TypeId(10), TypeId(11), TypeId(12), TypeId(13));
    let (t_opt_init, t_opt_once_fn, t_opt_unoffered) = (TypeId(20), TypeId(21), TypeId(22));
    let (t_cl_init, t_fn_once, t_cl_unoffered) = (TypeId(30), TypeId(31), TypeId(32));

    let str_desc = TypeDescriptor {
        id: t_str,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::default(),
        js: base_facts(t_str),
    };
    let ref_str_desc = TypeDescriptor {
        id: t_ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_str,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_ref_str),
    };

    for desc in [
        u32_desc(t_u32),
        js_value_desc(t_js),
        str_desc,
        ref_str_desc,
        option_desc(t_opt_init, t_u32, s_none, s_some, s_f0),
        option_desc(t_opt_once_fn, t_u32, s_none, s_some, s_f0),
        option_desc(t_opt_unoffered, t_u32, s_none, s_some, s_f0),
        make_zst_callable_desc(t_cl_init, 30, None),
        make_zst_callable_desc(t_fn_once, 31, Some(s_fn_link)),
        make_zst_callable_desc(t_cl_unoffered, 32, None),
    ] {
        interns.types.insert(desc);
    }
    let shared = Arc::new(interns);

    let mk_fn = |name: &str, def_hash: u64, inst: u128, args: Vec<TypeId>, result: TypeId| {
        let mut item = dummy_item(name, shared.clone(), result, false);
        let id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: def_hash,
            },
            instantiation: inst,
        };
        if let Some(summary) = item.jir.summary_mut() {
            summary.key.item = Some(id);
        }
        let body = item.jir.body_mut().unwrap().as_fn_mut().unwrap();
        body.item = id;
        body.signature.arguments = args;
        body.signature.result = result;
        item
    };
    let mk_call = |id: u32,
                   section: mires_object::jir::interns::StrId,
                   arg: TypeId,
                   dest: TypeId| BasicBlock {
        cleanup: false,
        statements: Vec::new(),
        terminator: Terminator::Call(Call {
            callee: Callee::Direct(DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 950 + u64::from(id),
                    },
                    instantiation: u128::from(id),
                },
                link_name: section,
            }),
            semantic: CallSemantic::Host(HostPayload::Marker {
                section,
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 950 + u64::from(id),
                },
                helpers: Vec::new(),
            }),
            arguments: vec![dummy_operand(arg)],
            destination: dummy_place(dest),
            target: Some(BlockId(id + 1)),
            unwind: Unwind::Continue,
            track_caller: crate::jir::origin::CallerLocation::None,
        }),
    };

    let mut main = mk_fn("main_module_ops", 1, 1, Vec::new(), t_u32);
    {
        let fn_body = main.jir.body_mut().unwrap().as_fn_mut().unwrap();
        fn_body.locals = Vec::new().into();
        fn_body.blocks = vec![
            mk_call(0, s_init, t_cl_init, t_opt_init),
            mk_call(1, s_once, t_fn_once, t_opt_once_fn),
            mk_call(2, s_once, t_cl_unoffered, t_opt_unoffered),
            mk_call(3, s_import_chunk, t_ref_str, t_js),
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ]
        .into();
    }

    let items = [
        ("main_module_ops", main),
        (
            "cl_init_offered",
            mk_fn(
                "cl_init_offered",
                30,
                t_cl_init.0,
                vec![t_cl_init],
                t_opt_init,
            ),
        ),
        (
            "fn_once_offered",
            mk_fn(
                "fn_once_offered",
                31,
                t_fn_once.0,
                Vec::new(),
                t_opt_once_fn,
            ),
        ),
        (
            "cl_once_unoffered",
            mk_fn(
                "cl_once_unoffered",
                32,
                t_cl_unoffered.0,
                vec![t_cl_unoffered],
                t_opt_unoffered,
            ),
        ),
    ];

    let mut table = BTreeMap::new();
    let mut reachable = Vec::new();
    for (name, item) in items {
        let js_name = JsName::new(name.to_owned());
        reachable.push(js_name.clone());
        table.insert(js_name, item);
    }
    let offered: Vec<JsName> = reachable
        .iter()
        .filter(|n| n.as_str() != "cl_once_unoffered")
        .cloned()
        .collect();
    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
    let null_niche = Some(&SpecializedEnumRepr::NullNiche {
        none_variant: VariantIdx(0),
        some_variant: VariantIdx(1),
    });
    assert_eq!(
        plan.decisions.get(&t_opt_init),
        null_niche,
        "offered init closure must keep NullNiche on internal return enum"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_once_fn),
        null_niche,
        "offered once FnDef must keep NullNiche on internal return enum"
    );
    assert!(
        !plan.decisions.contains_key(&t_opt_unoffered),
        "unoffered once closure must conservatively protect its return enum"
    );
}

#[test]
fn erases_single_non_zst_newtypes_preserves_niches_and_protects_boundaries() {
    let mut interns = Interns::default();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_ptr = interns.intern_str("ptr");
    let s_phantom = interns.intern_str("phantom");
    let s_alloc = interns.intern_str("alloc");
    let s_rc = interns.intern_str("Rc");
    let s_wrap = interns.intern_str("WrapOpt");
    let s_range_from = interns.intern_str("RangeFrom");
    let s_start = interns.intern_str("start");
    let s_c_wrap = interns.intern_str("CWrap");
    let s_const_wrap = interns.intern_str("ConstWrap");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_raw_ptr = TypeId(3);
    let t_rc = TypeId(4);
    let t_ref_rc = TypeId(5);
    let t_opt_u32 = TypeId(6);
    let t_wrap_opt = TypeId(7);
    let t_opt_wrap_opt = TypeId(8);
    let t_range_from = TypeId(9);
    let t_c_wrap = TypeId(10);
    let t_const_wrap = TypeId(11);

    interns.intern_type(unit_desc(t_unit));
    interns.intern_type(u32_desc(t_u32));
    let mut raw_ptr_js = base_facts(t_raw_ptr);
    raw_ptr_js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.intern_type(TypeDescriptor {
        id: t_raw_ptr,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: raw_ptr_js,
    });

    // `Rc`-shaped struct: `{ ptr: *const u32, phantom: (), alloc: () }` (size 4, offset 0).
    let mk_struct = |id: TypeId,
                     def_hash: u64,
                     vname: StrId,
                     fields: Vec<FieldDescriptor>,
                     size: u64,
                     abi: NominalAbi| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        TypeDescriptor {
            id,
            name: Some(vname),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: vname,
                    fields: IndexVec::from(fields),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };

    interns.intern_type(mk_struct(
        t_rc,
        100,
        s_rc,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_ptr),
                ty: t_raw_ptr,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_phantom),
                ty: t_unit,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_alloc),
                ty: t_unit,
                offset: 4,
            },
        ],
        4,
        NominalAbi::Rust,
    ));
    interns.intern_type(ref_desc(t_ref_rc, t_rc, PointerForm::Thin));
    interns.intern_type(option_desc(t_opt_u32, t_u32, s_none, s_some, s_f0));
    interns.intern_type(mk_struct(
        t_wrap_opt,
        102,
        s_wrap,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: t_opt_u32,
            offset: 0,
        }],
        8,
        NominalAbi::Rust,
    ));
    interns.intern_type(option_desc(
        t_opt_wrap_opt,
        t_wrap_opt,
        s_none,
        s_some,
        s_f0,
    ));
    interns.intern_type(mk_struct(
        t_range_from,
        104,
        s_range_from,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_start),
            ty: t_u32,
            offset: 0,
        }],
        4,
        NominalAbi::Rust,
    ));
    interns.intern_type(mk_struct(
        t_c_wrap,
        105,
        s_c_wrap,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: t_u32,
            offset: 0,
        }],
        4,
        NominalAbi::C,
    ));
    interns.intern_type(mk_struct(
        t_const_wrap,
        106,
        s_const_wrap,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: t_u32,
            offset: 0,
        }],
        4,
        NominalAbi::Rust,
    ));

    let shared = Arc::new(interns);
    let const_use_body = Body::Function(FnBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 200,
            },
            instantiation: 0,
        },
        locals: mires_object::index_vec::IndexVec::from(vec![
            crate::jir::semantic::Local {
                ty: t_unit,
                role: crate::jir::semantic::LocalRole::Return,
            },
            crate::jir::semantic::Local {
                ty: t_const_wrap,
                role: crate::jir::semantic::LocalRole::Temporary,
            },
        ]),
        blocks: mires_object::index_vec::IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(1),
                        projection: Vec::new(),
                        ty: t_const_wrap,
                    },
                    value: Rvalue::Use(Operand {
                        kind: OperandKind::Constant(Constant::Memory(ConstTree::Aggregate(vec![
                            ConstTree::Scalar {
                                bits: 7,
                                width: IntWidth::W32,
                            },
                        ]))),
                        ty: t_const_wrap,
                    }),
                },
            }],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: Vec::new(),
            result: t_unit,
            abi: AbiSignature::default(),
        },
    });
    let mut table = BTreeMap::new();
    let fn_name = JsName::new("internal_fn".to_owned());
    let jir = LinkJir::from_decoded(
        mires_object::jir::summary::ItemSummary::synthetic_available(
            fn_name.clone(),
            Some(const_use_body.item()),
        ),
        const_use_body,
        mires_object::jir::origin::OriginTable::empty(StrId(0)),
        shared,
    );
    table.insert(
        fn_name.clone(),
        LinkItem {
            js: String::new(),
            name: fn_name.clone(),
            kind: ItemKind::Fn,
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        },
    );
    let reachable = vec![fn_name.clone()];
    let offered = vec![fn_name.clone()];
    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
    // 1. `Rc` is erased to `*const u32`, and `&Rc` cascades `Thin -> Slot`.
    assert_eq!(
        plan.newtype_erasures.get(&t_rc),
        Some(&TransparentField {
            field: FieldIdx(0),
            ty: t_raw_ptr
        })
    );
    let updated = &table[&fn_name].jir.interns().unwrap().types;
    assert_eq!(updated.peeled(t_rc), t_raw_ptr);
    assert!(!updated.is_indirect(t_rc));
    assert!(!updated.needs_clone(t_rc));
    assert_eq!(updated.pointer_form(t_ref_rc), Some(PointerForm::Slot));
    assert_eq!(
        updated.field(t_rc, None, FieldIdx(0)).map(|f| f.key),
        Some(FieldKey::Transparent)
    );

    // 2. `WrapOpt(Option<u32>)` is erased, `Option<u32>` gets `NullNiche`, and outer
    //    `Option<WrapOpt>` sees the peeled `NullNiche` and safely picks `SentinelNiche`!
    assert!(plan.newtype_erasures.contains_key(&t_wrap_opt));
    assert!(matches!(
        plan.decisions.get(&t_opt_u32),
        Some(SpecializedEnumRepr::NullNiche { .. })
    ));
    assert!(matches!(
        plan.decisions.get(&t_opt_wrap_opt),
        Some(SpecializedEnumRepr::SentinelNiche { .. })
    ));

    // 3. `RangeFrom` and `#[repr(C)]` structs are NOT erased, while a valid 1-field
    //    `ConstTree::Aggregate` newtype IS erased and its constant tree is unwrapped.
    assert!(!plan.newtype_erasures.contains_key(&t_range_from));
    assert!(!plan.newtype_erasures.contains_key(&t_c_wrap));
    assert_eq!(
        plan.newtype_erasures.get(&t_const_wrap),
        Some(&TransparentField {
            field: FieldIdx(0),
            ty: t_u32
        })
    );
    let rewritten_body = table[&fn_name].jir.body().unwrap();
    let blocks = &rewritten_body.as_fn().unwrap().blocks;
    let StatementKind::Assign {
        value: Rvalue::Use(op),
        ..
    } = &blocks[BlockId(0)].statements[0].kind
    else {
        panic!("expected constant assign");
    };
    assert_eq!(
        op.kind,
        OperandKind::Constant(Constant::Memory(ConstTree::Scalar {
            bits: 7,
            width: IntWidth::W32,
        }))
    );
}

#[test]
fn marks_deeply_immutable_gt4_int_tag_enum_no_clone_and_rejects_mutated_one() {
    let mut interns = Interns::default();
    let s_f0 = interns.intern_str("_0");
    let s_f1 = interns.intern_str("_1");
    let v_names: Vec<StrId> = (0..5)
        .map(|i| interns.intern_str(&format!("V{i}")))
        .collect();
    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_immut_enum = TypeId(3);
    let t_mut_enum = TypeId(4);
    let t_ref_mut_enum = TypeId(5);

    interns.intern_type(unit_desc(t_unit));
    interns.intern_type(u32_desc(t_u32));

    let mk_5_enum = |id: TypeId, def_hash: u64| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        let variants = IndexVec::from(vec![
            VariantDescriptor {
                name: v_names[0],
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_u32,
                        offset: 4,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_f1),
                        ty: t_u32,
                        offset: 8,
                    },
                ]),
                logical_discr: 0,
            },
            VariantDescriptor {
                name: v_names[1],
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: t_u32,
                    offset: 4,
                }]),
                logical_discr: 1,
            },
            VariantDescriptor {
                name: v_names[2],
                fields: IndexVec::new(),
                logical_discr: 2,
            },
            VariantDescriptor {
                name: v_names[3],
                fields: IndexVec::new(),
                logical_discr: 3,
            },
            VariantDescriptor {
                name: v_names[4],
                fields: IndexVec::new(),
                logical_discr: 4,
            },
        ]);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants,
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };
    interns.intern_type(mk_5_enum(t_immut_enum, 300));
    interns.intern_type(mk_5_enum(t_mut_enum, 301));
    let mut ref_mut_d = ref_desc(t_ref_mut_enum, t_mut_enum, PointerForm::Thin);
    ref_mut_d.kind = TypeKind::Reference {
        pointee: t_mut_enum,
        mutable: true,
    };
    interns.intern_type(ref_mut_d);

    let shared = Arc::new(interns);
    let body = Body::Function(FnBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 302,
            },
            instantiation: 0,
        },
        locals: mires_object::index_vec::IndexVec::from(vec![
            crate::jir::semantic::Local {
                ty: t_unit,
                role: crate::jir::semantic::LocalRole::Return,
            },
            crate::jir::semantic::Local {
                ty: t_mut_enum,
                role: crate::jir::semantic::LocalRole::Temporary,
            },
            crate::jir::semantic::Local {
                ty: t_ref_mut_enum,
                role: crate::jir::semantic::LocalRole::Temporary,
            },
        ]),
        blocks: mires_object::index_vec::IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(2),
                        projection: Vec::new(),
                        ty: t_ref_mut_enum,
                    },
                    value: Rvalue::Reference {
                        place: Place {
                            local: LocalId(1),
                            projection: Vec::new(),
                            ty: t_mut_enum,
                        },
                        kind: BorrowKind::Mutable,
                    },
                },
            }],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: Vec::new(),
            result: t_unit,
            abi: AbiSignature::default(),
        },
    });
    let mut table = BTreeMap::new();
    let fn_name = JsName::new("enum_user".to_owned());
    let jir = LinkJir::from_decoded(
        mires_object::jir::summary::ItemSummary::synthetic_available(
            fn_name.clone(),
            Some(body.item()),
        ),
        body,
        mires_object::jir::origin::OriginTable::empty(StrId(0)),
        shared,
    );
    table.insert(
        fn_name.clone(),
        LinkItem {
            js: String::new(),
            name: fn_name.clone(),
            kind: ItemKind::Fn,
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        },
    );
    let reachable = vec![fn_name.clone()];
    let offered = vec![fn_name.clone()];
    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
    assert!(plan.immutable_int_tag_enums.contains(&t_immut_enum));
    assert!(!plan.immutable_int_tag_enums.contains(&t_mut_enum));
    let updated = &table[&fn_name].jir.interns().unwrap().types;
    assert!(!updated.needs_clone(t_immut_enum));
    assert!(updated.is_indirect(t_immut_enum));
    assert!(updated.needs_clone(t_mut_enum));
}

#[test]
fn option_wrapping_newtype_allows_erasure_and_single_inhabited_variant_unboxes() {
    let mut interns = Interns::default();
    let s_ptr = interns.intern_str("ptr");
    let s_zst = interns.intern_str("phantom");
    let s_some = interns.intern_str("Some");
    let s_none = interns.intern_str("None");
    let s_cont = interns.intern_str("Continue");
    let s_brk = interns.intern_str("Break");
    let s_v0 = interns.intern_str("A");
    let s_v1 = interns.intern_str("B");
    let s_f0 = interns.intern_str("v");
    let s_f1 = interns.intern_str("w");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_never = TypeId(3);
    let t_rc = TypeId(4);
    let t_opt_rc = TypeId(5);
    let t_cf = TypeId(6);
    let t_small_immut = TypeId(7);
    let t_small_mut = TypeId(8);
    let t_ref_mut_small = TypeId(9);

    interns.intern_type(unit_desc(t_unit));
    interns.intern_type(u32_desc(t_u32));
    interns.intern_type(TypeDescriptor {
        id: t_never,
        name: None,
        kind: TypeKind::Never,
        layout: LayoutFacts::zst(),
        js: base_facts(t_never),
    });

    // Single-non-ZST-field struct `RcLike { ptr: u32, phantom: () }` wrapped inside
    // `BoundaryKind::Option` — the Option boundary must NOT poison `RcLike` newtype erasure.
    let mut rc_js = base_facts(t_rc);
    rc_js.is_indirect = true;
    rc_js.needs_clone = true;
    interns.intern_type(TypeDescriptor {
        id: t_rc,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 400,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_ptr,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_ptr),
                        ty: t_u32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_zst),
                        ty: t_unit,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: rc_js,
    });

    let mut opt_js = base_facts(t_opt_rc);
    opt_js.is_indirect = true;
    opt_js.needs_clone = true;
    opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: t_opt_rc,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 401,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_some,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: t_rc,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::Option,
                    ..Default::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: opt_js,
    });

    // 2-variant `ControlFlow<u32, !>` with 1 uninhabited variant + 1 single-field variant:
    // must upgrade from `EnumRepr::Tag` to `NullNiche`/`SentinelNiche`.
    let mut cf_js = base_facts(t_cf);
    cf_js.is_indirect = true;
    cf_js.needs_clone = true;
    cf_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: t_cf,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 402,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_cont,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: t_never,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_brk,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: t_u32,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: cf_js,
    });

    // 2-variant `IntTag` enums: immutable gets `needs_clone = false`, mutated keeps `true`.
    let mk_2_enum = |id: TypeId, def_hash: u64| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_v0,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: t_u32,
                                    offset: 4,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_f1),
                                    ty: t_u32,
                                    offset: 8,
                                },
                            ]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_v1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_u32,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };
    interns.intern_type(mk_2_enum(t_small_immut, 403));
    interns.intern_type(mk_2_enum(t_small_mut, 404));
    let mut ref_mut = ref_desc(t_ref_mut_small, t_small_mut, PointerForm::Thin);
    ref_mut.kind = TypeKind::Reference {
        pointee: t_small_mut,
        mutable: true,
    };
    interns.intern_type(ref_mut);

    let shared = Arc::new(interns);
    let body = Body::Function(FnBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 405,
            },
            instantiation: 0,
        },
        locals: mires_object::index_vec::IndexVec::from(vec![
            crate::jir::semantic::Local {
                ty: t_unit,
                role: crate::jir::semantic::LocalRole::Return,
            },
            crate::jir::semantic::Local {
                ty: t_small_mut,
                role: crate::jir::semantic::LocalRole::Temporary,
            },
            crate::jir::semantic::Local {
                ty: t_ref_mut_small,
                role: crate::jir::semantic::LocalRole::Temporary,
            },
        ]),
        blocks: mires_object::index_vec::IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(2),
                        projection: Vec::new(),
                        ty: t_ref_mut_small,
                    },
                    value: Rvalue::Reference {
                        place: Place {
                            local: LocalId(1),
                            projection: Vec::new(),
                            ty: t_small_mut,
                        },
                        kind: BorrowKind::Mutable,
                    },
                },
            }],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: Vec::new(),
            result: t_unit,
            abi: AbiSignature::default(),
        },
    });
    let mut table = BTreeMap::new();
    let fn_name = JsName::new("v7_enum_repr_test".to_owned());
    let jir = LinkJir::from_decoded(
        mires_object::jir::summary::ItemSummary::synthetic_available(
            fn_name.clone(),
            Some(body.item()),
        ),
        body,
        mires_object::jir::origin::OriginTable::empty(StrId(0)),
        shared,
    );
    table.insert(
        fn_name.clone(),
        LinkItem {
            js: String::new(),
            name: fn_name.clone(),
            kind: ItemKind::Fn,
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        },
    );
    let reachable = vec![fn_name.clone()];
    let offered = vec![fn_name.clone()];
    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
    let updated = &table[&fn_name].jir.interns().unwrap().types;

    // A1: `RcLike` wrapped in `Option` is erased to transparent `u32`.
    assert!(
        plan.newtype_erasures.contains_key(&t_rc),
        "BoundaryKind::Option must not poison inner newtype erasure"
    );
    assert_eq!(updated.peeled(t_rc), t_u32);

    // A2: 2-variant enum with 1 uninhabited + 1 single-field variant unboxes via niche.
    assert!(
        matches!(
            updated.enum_repr(t_cf),
            Some(EnumRepr::Specialized(
                SpecializedEnumRepr::NullNiche { .. } | SpecializedEnumRepr::SentinelNiche { .. }
            ))
        ),
        "single-inhabited-variant enum must unbox to niche repr, got {:?}",
        updated.enum_repr(t_cf)
    );

    // A3: Deeply immutable 2-variant IntTag enum skips clone; mutated keeps needs_clone.
    assert!(plan.immutable_int_tag_enums.contains(&t_small_immut));
    assert!(!plan.immutable_int_tag_enums.contains(&t_small_mut));
    assert!(!updated.needs_clone(t_small_immut));
    assert!(updated.needs_clone(t_small_mut));
}

#[test]
fn large_enum_clone_helper_uses_specialized_reachable_interns() {
    let mut interns = Interns::default();
    let s_p0 = interns.intern_str("_0");
    let t_u32 = TypeId(10);
    let t_payload = TypeId(11);
    let t_big = TypeId(12);
    interns.intern_type(u32_desc(t_u32));

    let mut payload_js = base_facts(t_payload);
    payload_js.is_indirect = true;
    payload_js.needs_clone = true;
    interns.intern_type(TypeDescriptor {
        id: t_payload,
        name: None,
        kind: TypeKind::Array {
            element: t_u32,
            length: 2,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: payload_js,
    });

    let variants: IndexVec<VariantIdx, VariantDescriptor> = (0..9u32)
        .map(|i| {
            let name = interns.intern_str(&format!("Var{i}"));
            VariantDescriptor {
                name,
                logical_discr: i128::from(i),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_p0),
                    ty: if i == 0 { t_payload } else { t_u32 },
                    offset: 0,
                }]),
            }
        })
        .collect();
    let mut big_js = base_facts(t_big);
    big_js.needs_clone = true;
    big_js.is_indirect = true;
    big_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: t_big,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 501,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants,
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: big_js,
    });

    // Two distinct `Interns` clones: an unreachable item sorting alphabetically BEFORE the
    // reachable item keeps unspecialized string tags unless skipped by `reachable` filtering.
    let unspec_interns = Arc::new(interns.clone());
    let spec_interns = Arc::new(interns);
    let mk_item = |name: &str, shared: Arc<Interns>| {
        let jir = LinkJir::from_summary_with_interns(
            mires_object::jir::summary::ItemSummary::synthetic_available(JsName::from(name), None),
            shared,
        );
        LinkItem {
            js: String::new(),
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        }
    };
    let dead_name = JsName::new("aaa_unreachable".to_owned());
    let live_name = JsName::new("zzz_reachable".to_owned());
    let mut table = BTreeMap::new();
    table.insert(
        dead_name.clone(),
        mk_item(dead_name.as_str(), unspec_interns),
    );
    table.insert(live_name.clone(), mk_item(live_name.as_str(), spec_interns));

    let reachable = vec![live_name];
    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);
    assert!(
        matches!(
            plan.decisions.get(&t_big),
            Some(SpecializedEnumRepr::IntTag { .. })
        ),
        "expected large enum to specialize to IntTag"
    );

    let nc = crate::lower::NestedClone {
        map: false,
        native_string: false,
        native_vec: false,
        rc_cell: false,
    };
    let helper = JsName::new(crate::lower::js::value::large_enum_clone_helper_name(
        t_big, nc,
    ));
    let referenced = BTreeSet::from([helper]);
    let lowered = crate::lower::js::value::needed_enum_clone_lowerings(
        &table,
        &reachable,
        &referenced,
        &BTreeSet::new(),
    );
    assert_eq!(lowered.len(), 1);
    let printed = mires_jsast::jsast::program_to_string(&[lowered[0].1.decl.clone()]);
    assert!(
        printed.contains("case 0:") && !printed.contains("\"Var0\""),
        "clone helper must use reachable specialized IntTag, got:\n{printed}"
    );
}

#[test]
fn broadens_immutable_int_tag_to_2_to_4_variants_and_null_niche_to_trailing_zst() {
    let mut interns = Interns::default();
    let s_f0 = interns.intern_str("_0");
    let s_f1 = interns.intern_str("_1");
    let v_a = interns.intern_str("A");
    let v_b = interns.intern_str("B");
    let v_c = interns.intern_str("C");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_immut_3 = TypeId(3);
    let t_mut_3 = TypeId(4);
    let t_ref_mut_3 = TypeId(5);
    let t_trailing_zst = TypeId(6);
    let t_leading_zst = TypeId(7);

    interns.intern_type(unit_desc(t_unit));
    interns.intern_type(u32_desc(t_u32));

    let mk_3_enum = |id: TypeId, def_hash: u64| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_a,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: t_u32,
                                    offset: 4,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_f1),
                                    ty: t_u32,
                                    offset: 8,
                                },
                            ]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_b,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_u32,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                        VariantDescriptor {
                            name: v_c,
                            fields: IndexVec::new(),
                            logical_discr: 2,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };
    interns.intern_type(mk_3_enum(t_immut_3, 400));
    interns.intern_type(mk_3_enum(t_mut_3, 401));
    let mut ref_mut_d = ref_desc(t_ref_mut_3, t_mut_3, PointerForm::Thin);
    ref_mut_d.kind = TypeKind::Reference {
        pointee: t_mut_3,
        mutable: true,
    };
    interns.intern_type(ref_mut_d);

    // 2-variant enum with trailing ZST field (`some_field == 0`) -> NullNiche.
    let mk_zst_niche = |id: TypeId, def_hash: u64, some_fields: Vec<FieldDescriptor>| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_a,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_b,
                            fields: IndexVec::from(some_fields),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };
    interns.intern_type(mk_zst_niche(
        t_trailing_zst,
        402,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: t_u32,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_f1),
                ty: t_unit,
                offset: 8,
            },
        ],
    ));
    interns.intern_type(mk_zst_niche(
        t_leading_zst,
        403,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: t_unit,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_f1),
                ty: t_u32,
                offset: 4,
            },
        ],
    ));

    let shared = Arc::new(interns);
    let body = Body::Function(FnBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 404,
            },
            instantiation: 0,
        },
        locals: mires_object::index_vec::IndexVec::from(vec![
            crate::jir::semantic::Local {
                ty: t_unit,
                role: crate::jir::semantic::LocalRole::Return,
            },
            crate::jir::semantic::Local {
                ty: t_mut_3,
                role: crate::jir::semantic::LocalRole::Temporary,
            },
            crate::jir::semantic::Local {
                ty: t_ref_mut_3,
                role: crate::jir::semantic::LocalRole::Temporary,
            },
        ]),
        blocks: mires_object::index_vec::IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(2),
                        projection: Vec::new(),
                        ty: t_ref_mut_3,
                    },
                    value: Rvalue::Reference {
                        place: Place {
                            local: LocalId(1),
                            projection: Vec::new(),
                            ty: t_mut_3,
                        },
                        kind: BorrowKind::Mutable,
                    },
                },
            }],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: Vec::new(),
            result: t_unit,
            abi: AbiSignature::default(),
        },
    });
    let mut table = BTreeMap::new();
    let fn_name = JsName::new("broaden_user".to_owned());
    let jir = LinkJir::from_decoded(
        mires_object::jir::summary::ItemSummary::synthetic_available(
            fn_name.clone(),
            Some(body.item()),
        ),
        body,
        mires_object::jir::origin::OriginTable::empty(StrId(0)),
        shared,
    );
    table.insert(
        fn_name.clone(),
        LinkItem {
            js: String::new(),
            name: fn_name.clone(),
            kind: ItemKind::Fn,
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        },
    );
    let reachable = vec![fn_name.clone()];
    let offered = vec![fn_name.clone()];
    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
    assert!(
        plan.immutable_int_tag_enums.contains(&t_immut_3),
        "3-variant deeply immutable IntTag enum must be marked immutable"
    );
    assert!(
        !plan.immutable_int_tag_enums.contains(&t_mut_3),
        "mutated 3-variant IntTag enum must stay mutable"
    );
    assert_eq!(
        plan.decisions.get(&t_trailing_zst),
        Some(&SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        }),
        "trailing ZST field at some_field == 0 must qualify for NullNiche"
    );
    assert_eq!(
        plan.decisions.get(&t_leading_zst),
        Some(&SpecializedEnumRepr::SentinelNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(1),
        }),
        "leading ZST field at some_field == 1 must keep SentinelNiche"
    );
    let updated = &table[&fn_name].jir.interns().unwrap().types;
    assert!(!updated.needs_clone(t_immut_3));
    assert!(updated.needs_clone(t_mut_3));
    assert!(!updated.is_indirect(t_trailing_zst));
    assert_eq!(
        updated
            .field(t_trailing_zst, Some(VariantIdx(1)), FieldIdx(0))
            .unwrap()
            .key,
        FieldKey::Transparent
    );
}

#[test]
fn const_tree_aggregate_newtype_erasure_executes_in_node_and_respects_guards() {
    let mut interns = Interns::default();
    let s_f0 = interns.intern_str("_0");
    let s_f1 = interns.intern_str("_1");
    let s_lazy = interns.intern_str("LazyStateID");
    let s_trans = interns.intern_str("OnepassTrans");
    let s_tagged = interns.intern_str("TaggedId");
    let s_outer = interns.intern_str("OuterId");
    let s_bad = interns.intern_str("BadArity");
    let s_static_wrap = interns.intern_str("StaticProjWrap");
    let s_c_wrap = interns.intern_str("CWrap");
    let s_outer_transp = interns.intern_str("OuterTransparent");
    let s_static_name = interns.intern_str("STATIC_WRAP");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_u64 = TypeId(3);
    let t_lazy = TypeId(4);
    let t_trans = TypeId(5);
    let t_tagged = TypeId(6);
    let t_outer = TypeId(7);
    let t_bad = TypeId(8);
    let t_static_wrap = TypeId(9);
    let t_c_wrap = TypeId(10);
    let t_outer_transp = TypeId(11);
    let t_ref_u32 = TypeId(12);

    interns.intern_type(unit_desc(t_unit));
    interns.intern_type(u32_desc(t_u32));
    let mut u64_js = base_facts(t_u64);
    u64_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W64,
    });
    interns.intern_type(TypeDescriptor {
        id: t_u64,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: u64_js,
    });
    interns.intern_type(ref_desc(t_ref_u32, t_u32, PointerForm::Slot));

    let mk_struct = |id: TypeId,
                     def_hash: u64,
                     vname: StrId,
                     fields: Vec<FieldDescriptor>,
                     size: u64,
                     align: u64,
                     abi: NominalAbi| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        TypeDescriptor {
            id,
            name: Some(vname),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: vname,
                    fields: IndexVec::from(fields),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(align).unwrap()),
            js,
        }
    };

    let one_field = |ty| {
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty,
            offset: 0,
        }]
    };
    interns.intern_type(mk_struct(
        t_lazy,
        201,
        s_lazy,
        one_field(t_u32),
        4,
        4,
        NominalAbi::Rust,
    ));
    interns.intern_type(mk_struct(
        t_trans,
        202,
        s_trans,
        one_field(t_u64),
        8,
        8,
        NominalAbi::Rust,
    ));
    interns.intern_type(mk_struct(
        t_tagged,
        203,
        s_tagged,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: t_unit,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_f1),
                ty: t_u32,
                offset: 0,
            },
        ],
        4,
        4,
        NominalAbi::Rust,
    ));
    interns.intern_type(mk_struct(
        t_outer,
        204,
        s_outer,
        one_field(t_lazy),
        4,
        4,
        NominalAbi::Rust,
    ));
    interns.intern_type(mk_struct(
        t_bad,
        205,
        s_bad,
        one_field(t_u32),
        4,
        4,
        NominalAbi::Rust,
    ));
    interns.intern_type(mk_struct(
        t_static_wrap,
        206,
        s_static_wrap,
        one_field(t_u32),
        4,
        4,
        NominalAbi::Rust,
    ));
    interns.intern_type(mk_struct(
        t_c_wrap,
        207,
        s_c_wrap,
        one_field(t_u32),
        4,
        4,
        NominalAbi::C,
    ));
    // Pre-existing backend-transparent `#[repr(transparent)] struct OuterTransparent(CWrap)`:
    // its backend-emitted constant is ALREADY `ConstTree::Aggregate([Scalar(55)])` for `CWrap`.
    let mut outer_transp_desc = mk_struct(
        t_outer_transp,
        208,
        s_outer_transp,
        vec![FieldDescriptor {
            key: FieldKey::Transparent,
            ty: t_c_wrap,
            offset: 0,
        }],
        4,
        4,
        NominalAbi::Transparent,
    );
    outer_transp_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_c_wrap,
    });
    outer_transp_desc.js.peeled = t_c_wrap;
    interns.intern_type(outer_transp_desc);

    let shared = Arc::new(interns);
    let static_item_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 900,
        },
        instantiation: 0,
    };
    let static_body = Body::Static(StaticBody {
        item: static_item_id,
        ty: t_static_wrap,
        init: ConstTree::Aggregate(vec![ConstTree::Scalar {
            bits: 11,
            width: IntWidth::W32,
        }]),
        mutable: false,
    });

    let mk_assign = |local: u32, ty: TypeId, tree: ConstTree| Statement {
        kind: StatementKind::Assign {
            destination: Place {
                local: LocalId(local),
                projection: Vec::new(),
                ty,
            },
            value: Rvalue::Use(Operand {
                kind: OperandKind::Constant(Constant::Memory(tree)),
                ty,
            }),
        },
    };
    let fn_body = Body::Function(FnBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 901,
            },
            instantiation: 0,
        },
        locals: mires_object::index_vec::IndexVec::from(vec![
            crate::jir::semantic::Local {
                ty: t_unit,
                role: crate::jir::semantic::LocalRole::Return,
            },
            crate::jir::semantic::Local {
                ty: t_lazy,
                role: crate::jir::semantic::LocalRole::Temporary,
            },
            crate::jir::semantic::Local {
                ty: t_trans,
                role: crate::jir::semantic::LocalRole::Temporary,
            },
            crate::jir::semantic::Local {
                ty: t_tagged,
                role: crate::jir::semantic::LocalRole::Temporary,
            },
            crate::jir::semantic::Local {
                ty: t_outer,
                role: crate::jir::semantic::LocalRole::Temporary,
            },
            crate::jir::semantic::Local {
                ty: t_bad,
                role: crate::jir::semantic::LocalRole::Temporary,
            },
            crate::jir::semantic::Local {
                ty: t_ref_u32,
                role: crate::jir::semantic::LocalRole::Temporary,
            },
            crate::jir::semantic::Local {
                ty: t_outer_transp,
                role: crate::jir::semantic::LocalRole::Temporary,
            },
        ]),
        blocks: mires_object::index_vec::IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![
                mk_assign(
                    1,
                    t_lazy,
                    ConstTree::Aggregate(vec![ConstTree::Scalar {
                        bits: 42,
                        width: IntWidth::W32,
                    }]),
                ),
                mk_assign(
                    2,
                    t_trans,
                    ConstTree::Aggregate(vec![ConstTree::Scalar {
                        bits: 0x1_0000_0005,
                        width: IntWidth::W64,
                    }]),
                ),
                mk_assign(
                    3,
                    t_tagged,
                    ConstTree::Aggregate(vec![
                        ConstTree::Unit,
                        ConstTree::Scalar {
                            bits: 99,
                            width: IntWidth::W32,
                        },
                    ]),
                ),
                mk_assign(
                    4,
                    t_outer,
                    ConstTree::Aggregate(vec![ConstTree::Aggregate(vec![ConstTree::Scalar {
                        bits: 7,
                        width: IntWidth::W32,
                    }])]),
                ),
                // Mismatched arity (0 fields for 1-field struct) -> must keep BadArity un-erased.
                mk_assign(5, t_bad, ConstTree::Aggregate(Vec::new())),
                // StaticField named projection -> must keep StaticProjWrap un-erased.
                mk_assign(
                    6,
                    t_ref_u32,
                    ConstTree::StaticField {
                        target: StaticRef {
                            definition: static_item_id.definition,
                            link_name: s_static_name,
                        },
                        path: StaticPath::single(mires_object::jir::semantic::StaticStep::Field(
                            s_f0,
                        )),
                    },
                ),
                // Pre-existing transparent OuterTransparent(CWrap) -> must keep CWrap Aggregate intact.
                mk_assign(
                    7,
                    t_outer_transp,
                    ConstTree::Aggregate(vec![ConstTree::Scalar {
                        bits: 55,
                        width: IntWidth::W32,
                    }]),
                ),
            ],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: Vec::new(),
            result: t_unit,
            abi: AbiSignature::default(),
        },
    });

    let mut table = BTreeMap::new();
    let fn_name = JsName::new("const_agg_user".to_owned());
    let static_js = JsName::new("STATIC_WRAP".to_owned());
    let mk_item = |name: JsName, kind: ItemKind, body: Body| {
        let summary = mires_object::jir::summary::ItemSummary::synthetic_available(
            name.clone(),
            Some(body.item()),
        )
        .with_kind(kind);
        let jir = LinkJir::from_decoded(
            summary,
            body,
            mires_object::jir::origin::OriginTable::empty(StrId(0)),
            Arc::clone(&shared),
        );
        LinkItem {
            js: String::new(),
            name,
            kind,
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        }
    };
    table.insert(
        fn_name.clone(),
        mk_item(fn_name.clone(), ItemKind::Fn, fn_body),
    );
    table.insert(
        static_js.clone(),
        mk_item(static_js.clone(), ItemKind::Static, static_body),
    );
    let reachable = vec![fn_name.clone(), static_js.clone()];
    let offered = vec![fn_name.clone(), static_js];
    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
    assert_eq!(
        plan.newtype_erasures.get(&t_lazy),
        Some(&TransparentField {
            field: FieldIdx(0),
            ty: t_u32
        })
    );
    assert_eq!(
        plan.newtype_erasures.get(&t_trans),
        Some(&TransparentField {
            field: FieldIdx(0),
            ty: t_u64
        })
    );
    assert_eq!(
        plan.newtype_erasures.get(&t_tagged),
        Some(&TransparentField {
            field: FieldIdx(1),
            ty: t_u32
        })
    );
    assert_eq!(
        plan.newtype_erasures.get(&t_outer),
        Some(&TransparentField {
            field: FieldIdx(0),
            ty: t_lazy
        })
    );
    assert!(
        !plan.newtype_erasures.contains_key(&t_bad),
        "mismatched-arity ConstTree::Aggregate must keep newtype excluded"
    );
    assert!(
        !plan.newtype_erasures.contains_key(&t_static_wrap),
        "StaticField named projection must keep newtype excluded"
    );
    assert!(
        !plan.newtype_erasures.contains_key(&t_c_wrap),
        "#[repr(C)] struct must stay excluded"
    );

    let rewritten = table[&fn_name].jir.body().unwrap();
    let blocks = &rewritten.as_fn().unwrap().blocks;
    let stmts = &blocks[BlockId(0)].statements;
    let const_tree_at = |idx: usize| {
        let StatementKind::Assign {
            value: Rvalue::Use(op),
            ..
        } = &stmts[idx].kind
        else {
            panic!("expected assign at stmt {idx}, got {:?}", stmts[idx].kind);
        };
        let OperandKind::Constant(Constant::Memory(tree)) = &op.kind else {
            panic!("expected memory const at stmt {idx}, got {:?}", op.kind);
        };
        tree.clone()
    };
    assert_eq!(
        const_tree_at(0),
        ConstTree::Scalar {
            bits: 42,
            width: IntWidth::W32,
        }
    );
    assert_eq!(
        const_tree_at(1),
        ConstTree::Scalar {
            bits: 0x1_0000_0005,
            width: IntWidth::W64,
        }
    );
    assert_eq!(
        const_tree_at(2),
        ConstTree::Scalar {
            bits: 99,
            width: IntWidth::W32,
        }
    );
    assert_eq!(
        const_tree_at(3),
        ConstTree::Scalar {
            bits: 7,
            width: IntWidth::W32,
        }
    );
    assert_eq!(
        const_tree_at(6),
        ConstTree::Aggregate(vec![ConstTree::Scalar {
            bits: 55,
            width: IntWidth::W32,
        }]),
        "pre-existing backend-transparent OuterTransparent(CWrap) must NOT strip CWrap's Aggregate"
    );

    // Lower rewritten AND defense-in-depth un-rewritten constants to JS and verify in Node.
    let updated_interns = table[&fn_name].jir.interns().unwrap();
    let mut fb = mires_jir_ssa::repr::FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 999,
            },
            instantiation: 0,
        },
        Signature {
            arguments: Vec::new(),
            result: t_unit,
            abi: AbiSignature::default(),
        },
    );
    fb.terminate(
        mires_jir_ssa::repr::FuncBuilder::ENTRY,
        mires_jir_ssa::repr::RTerm::Return(None),
    );
    let dummy_func = fb.finish();
    let plan_fn = crate::lower::fuse::plan_raw(
        &dummy_func,
        None,
        &updated_interns.types,
        updated_interns,
        &opts,
    );
    let summary = mires_object::jir::summary::ItemSummary::synthetic_available(
        JsName::from("const_agg_user"),
        None,
    );
    let mut cx = crate::lower::js::JsCx::new(
        &dummy_func,
        &plan_fn,
        &updated_interns.types,
        updated_interns,
        &opts,
        &summary,
        None,
    );
    let e_lazy = cx
        .const_expr(&const_tree_at(0), t_lazy)
        .expect("lower rewritten LazyStateID");
    let e_trans = cx
        .const_expr(&const_tree_at(1), t_trans)
        .expect("lower rewritten OnepassTrans");
    let e_tagged_raw = cx
        .const_expr(
            &ConstTree::Aggregate(vec![
                ConstTree::Unit,
                ConstTree::Scalar {
                    bits: 99,
                    width: IntWidth::W32,
                },
            ]),
            t_tagged,
        )
        .expect("lower raw Aggregate defense-in-depth TaggedId");
    let e_outer = cx
        .const_expr(&const_tree_at(3), t_outer)
        .expect("lower rewritten OuterId");
    let e_c_wrap = cx
        .const_expr(&const_tree_at(6), t_outer_transp)
        .expect("lower OuterTransparent(CWrap)");
    let (lo, hi) = cx
        .const_i64_pair(
            &ConstTree::Aggregate(vec![ConstTree::Scalar {
                bits: 0x1_0000_0005,
                width: IntWidth::W64,
            }]),
            t_trans,
        )
        .expect("const_i64_pair through transparent Aggregate");
    assert_eq!(mires_jsast::jsast::expr_to_string(&lo), "5");
    assert_eq!(mires_jsast::jsast::expr_to_string(&hi), "1");

    let js_check = format!(
        "const a = {};\n\
         const b = {};\n\
         const c = {};\n\
         const d = {};\n\
         const e = {};\n\
         if (a !== 42 || b !== 4294967301n || c !== 99 || d !== 7 || e._0 !== 55) {{\n\
           throw new Error(JSON.stringify({{ a, b: String(b), c, d, e }}));\n\
         }}\n\
         console.log('CONST_AGG_OK');\n",
        mires_jsast::jsast::expr_to_string(&e_lazy),
        mires_jsast::jsast::expr_to_string(&e_trans),
        mires_jsast::jsast::expr_to_string(&e_tagged_raw),
        mires_jsast::jsast::expr_to_string(&e_outer),
        mires_jsast::jsast::expr_to_string(&e_c_wrap),
    );
    let output = std::process::Command::new("node")
        .arg("-e")
        .arg(&js_check)
        .output()
        .expect("run node");
    assert!(
        output.status.success() && String::from_utf8_lossy(&output.stdout).contains("CONST_AGG_OK"),
        "node execution failed:\nstdout: {}\nstderr: {}\njs:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
        js_check
    );
}

#[test]
fn internal_repr_c_pins_self_without_poisoning_inner_types_while_exported_repr_c_excludes() {
    let mut interns = Interns::default();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_data = interns.intern_str("data");
    let s_strong = interns.intern_str("strong");
    let s_id = interns.intern_str("id");
    let s_opt = interns.intern_str("opt");
    let s_arc_inner = interns.intern_str("ArcInner");
    let s_exp_c = interns.intern_str("ExportedC");
    let s_inner_id = interns.intern_str("InnerLazyId");
    let s_exp_id = interns.intern_str("ExportedLazyId");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_inner_id = TypeId(3);
    let t_inner_opt = TypeId(4);
    let t_arc_inner = TypeId(5);
    let t_exp_id = TypeId(6);
    let t_exp_opt = TypeId(7);
    let t_exp_c = TypeId(8);

    interns.intern_type(unit_desc(t_unit));
    interns.intern_type(u32_desc(t_u32));

    let mk_struct = |id: TypeId,
                     def_hash: u64,
                     vname: StrId,
                     fields: Vec<FieldDescriptor>,
                     size: u64,
                     abi: NominalAbi| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        TypeDescriptor {
            id,
            name: Some(vname),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: vname,
                    fields: IndexVec::from(fields),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };

    interns.intern_type(mk_struct(
        t_inner_id,
        301,
        s_inner_id,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: t_u32,
            offset: 0,
        }],
        4,
        NominalAbi::Rust,
    ));
    interns.intern_type(option_desc(t_inner_opt, t_inner_id, s_none, s_some, s_f0));
    interns.intern_type(mk_struct(
        t_arc_inner,
        302,
        s_arc_inner,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_strong),
                ty: t_u32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_data),
                ty: t_inner_opt,
                offset: 4,
            },
        ],
        12,
        NominalAbi::C,
    ));

    interns.intern_type(mk_struct(
        t_exp_id,
        303,
        s_exp_id,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: t_u32,
            offset: 0,
        }],
        4,
        NominalAbi::Rust,
    ));
    interns.intern_type(option_desc(t_exp_opt, t_exp_id, s_none, s_some, s_f0));
    interns.intern_type(mk_struct(
        t_exp_c,
        304,
        s_exp_c,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_id),
                ty: t_exp_id,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_opt),
                ty: t_exp_opt,
                offset: 4,
            },
        ],
        12,
        NominalAbi::C,
    ));

    let shared = Arc::new(interns);
    let mk_fn = |name: &str, hash: u64, res: TypeId, exported: bool| {
        let linkage = if exported {
            Linkage::exported(name.into())
        } else {
            Linkage::internal()
        };
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            locals: mires_object::index_vec::IndexVec::from(vec![crate::jir::semantic::Local {
                ty: res,
                role: crate::jir::semantic::LocalRole::Return,
            }]),
            blocks: mires_object::index_vec::IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: res,
                abi: AbiSignature::default(),
            },
        });
        let summary = mires_object::jir::summary::ItemSummary::synthetic_available(
            JsName::from(name),
            Some(body.item()),
        )
        .with_linkage(linkage.clone());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            mires_object::jir::origin::OriginTable::empty(StrId(0)),
            Arc::clone(&shared),
        );
        LinkItem {
            js: String::new(),
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage,
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        }
    };

    let mut table = BTreeMap::new();
    let internal_name = JsName::new("internal_arc_user".to_owned());
    let exported_name = JsName::new("exported_c_api".to_owned());
    table.insert(
        internal_name.clone(),
        mk_fn("internal_arc_user", 401, t_arc_inner, false),
    );
    table.insert(
        exported_name.clone(),
        mk_fn("exported_c_api", 402, t_exp_c, true),
    );
    let reachable = vec![internal_name, exported_name];
    let offered = reachable.clone();
    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
    assert!(
        !plan.newtype_erasures.contains_key(&t_arc_inner),
        "internal #[repr(C)] wrapper itself must stay pinned"
    );
    assert_eq!(
        plan.newtype_erasures.get(&t_inner_id),
        Some(&TransparentField {
            field: FieldIdx(0),
            ty: t_u32
        }),
        "internal #[repr(C)] wrapper (ArcInner/CacheLine) must NOT poison inner newtypes"
    );
    assert_eq!(
        plan.decisions.get(&t_inner_opt),
        Some(&SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1)
        }),
        "internal #[repr(C)] wrapper must NOT poison inner Option<InnerLazyId> NullNiche"
    );
    assert!(
        !plan.newtype_erasures.contains_key(&t_exp_id),
        "exported #[repr(C)] struct must transitively exclude its inner newtypes"
    );
    assert!(
        !plan.decisions.contains_key(&t_exp_opt),
        "exported #[repr(C)] struct must transitively exclude its inner Option"
    );
}

#[test]
fn err_box_selection_nesting_and_chunked_fallback() {
    let mut interns = Interns::default();
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_0 = interns.intern_str("_0");

    let t_u32 = TypeId(1);
    let t_opt_u32 = TypeId(2);
    let t_res_u32 = TypeId(3);
    let t_opt_res_u32 = TypeId(4);
    let t_res_opt_u32 = TypeId(5);
    let t_opt_res_opt_u32 = TypeId(6);
    let t_res_res_u32 = TypeId(7);

    interns.intern_type(u32_desc(t_u32));

    let mk_opt = |id: TypeId, def_hash: u64, inner: TypeId| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: inner,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };

    let mk_res = |id: TypeId, def_hash: u64, ok_ty: TypeId, err_ty: TypeId| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_ok,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: ok_ty,
                                offset: 4,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_err,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: err_ty,
                                offset: 4,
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
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };

    interns.intern_type(mk_opt(t_opt_u32, 601, t_u32));
    interns.intern_type(mk_res(t_res_u32, 602, t_u32, t_u32));
    interns.intern_type(mk_opt(t_opt_res_u32, 603, t_res_u32));
    interns.intern_type(mk_res(t_res_opt_u32, 604, t_opt_u32, t_u32));
    interns.intern_type(mk_opt(t_opt_res_opt_u32, 605, t_res_opt_u32));
    interns.intern_type(mk_res(t_res_res_u32, 606, t_res_u32, t_u32));

    let fn_name = JsName::new("err_box_nested_user".to_owned());
    let mk_table = |shared: Arc<Interns>| {
        let jir = LinkJir::from_summary_with_interns(
            mires_object::jir::summary::ItemSummary::synthetic_available(fn_name.clone(), None),
            shared,
        );
        let mut t = BTreeMap::new();
        t.insert(
            fn_name.clone(),
            LinkItem {
                js: String::new(),
                name: fn_name.clone(),
                kind: ItemKind::Fn,
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            },
        );
        t
    };

    let reachable = vec![fn_name.clone()];
    let mut table = mk_table(Arc::new(interns.clone()));
    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);

    assert_eq!(plan.err_box_ctor.as_ref().map(JsName::as_str), Some("$er"));
    assert_eq!(plan.sentinel_none.as_ref().map(JsName::as_str), Some("$sn"));
    assert_eq!(
        plan.decisions.get(&t_res_u32),
        Some(&SpecializedEnumRepr::ErrBox {
            ok_variant: VariantIdx(0),
            ok_field: FieldIdx(0),
            err_variant: VariantIdx(1),
            err_field: FieldIdx(0),
        })
    );
    assert_eq!(
        plan.decisions.get(&t_opt_res_u32),
        Some(&SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        }),
        "Option<Result<u32, u32>> must stay NullNiche because ErrBox(u32) cannot inhabit null"
    );
    assert_eq!(
        plan.decisions.get(&t_res_opt_u32),
        Some(&SpecializedEnumRepr::ErrBox {
            ok_variant: VariantIdx(0),
            ok_field: FieldIdx(0),
            err_variant: VariantIdx(1),
            err_field: FieldIdx(0),
        }),
        "Result<Option<u32>, u32> must specialize to ErrBox because Option<u32> cannot inhabit $er"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_res_opt_u32),
        Some(&SpecializedEnumRepr::SentinelNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(0),
        }),
        "Option<Result<Option<u32>, u32>> must upgrade to SentinelNiche because inner may be null"
    );
    assert_eq!(
        plan.decisions.get(&t_res_res_u32),
        Some(&SpecializedEnumRepr::IntTag { fieldless: false }),
        "Result<Result<u32, u32>, u32> must fall back to IntTag because inner may inhabit $er"
    );

    let updated = &table[&fn_name].jir.interns().unwrap().types;
    assert_eq!(updated.err_box_ctor(), Some("$er"));
    assert_eq!(
        updated
            .field(t_res_u32, Some(VariantIdx(0)), FieldIdx(0))
            .map(|f| f.key),
        Some(FieldKey::Transparent)
    );
    assert_eq!(
        updated
            .field(t_res_u32, Some(VariantIdx(1)), FieldIdx(0))
            .map(|f| f.key),
        Some(FieldKey::Name(s_0))
    );
    assert!(!updated.is_indirect(t_res_u32));
    assert!(!updated.needs_clone(t_res_u32));
    assert_eq!(plan.sentinel_items().len(), 1);
    assert_eq!(plan.synthesized_items().len(), 2);

    // Chunked builds must fail closed for ErrBox (falling back to IntTag) to avoid cross-chunk
    // constructor identity drift.
    let mut chunked_table = mk_table(Arc::new(interns));
    let chunked_opts = opts.with_module(
        crate::opts::EsmConfig::default()
            .try_with_chunks(vec![(
                crate::opts::ChunkName::parse("c1").unwrap(),
                fn_name.as_str().to_owned(),
            )])
            .unwrap(),
    );
    let chunked_plan = specialize_table(
        &mut chunked_table,
        &reachable,
        &reachable,
        &BTreeSet::new(),
        &chunked_opts,
    );
    assert!(chunked_plan.err_box_ctor.is_none());
    assert_eq!(
        chunked_plan.decisions.get(&t_res_u32),
        Some(&SpecializedEnumRepr::IntTag { fieldless: false })
    );
}

#[test]
fn err_box_requires_monomorphic_ok_payload_and_matches_dense_solver() {
    use super::partition_facts::{
        scan_partition_repr_facts, solve_repr_plans_from_partition_facts, PartitionReprFacts,
    };

    let mut interns = Interns::default();
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_a = interns.intern_str("A");
    let s_b = interns.intern_str("B");
    let s_struct = interns.intern_str("Node");
    let s_wrap = interns.intern_str("PolyWrap");
    let s_union = interns.intern_str("RawUnion");
    let s_0 = interns.intern_str("_0");
    let s_1 = interns.intern_str("_1");

    let t_i32 = TypeId(1);
    let t_err = TypeId(2);
    let t_never = TypeId(3);
    let t_struct = TypeId(4);
    let t_fieldless = TypeId(5);
    let t_poly_enum = TypeId(6);
    let t_opt_struct = TypeId(7);
    let t_opt_opt_struct = TypeId(8);
    let t_opt_poly = TypeId(9);
    let t_opt_opt_poly = TypeId(10);
    let t_wrap_poly = TypeId(11);
    let t_single_boxed = TypeId(12);
    let t_single_unboxed_poly = TypeId(13);
    let t_union = TypeId(14);

    let t_res_i32 = TypeId(20);
    let t_res_struct = TypeId(21);
    let t_res_fieldless = TypeId(22);
    let t_res_opt_struct = TypeId(23);
    let t_res_opt_opt_struct = TypeId(24);
    let t_res_single_boxed = TypeId(25);
    let t_res_poly = TypeId(26);
    let t_res_opt_poly = TypeId(27);
    let t_res_opt_opt_poly = TypeId(28);
    let t_res_wrap_poly = TypeId(29);
    let t_res_single_unboxed_poly = TypeId(30);
    let t_res_union = TypeId(31);

    let mut i32_js = base_facts(t_i32);
    i32_js.shape = JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    interns.intern_type(TypeDescriptor {
        id: t_i32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: i32_js,
    });
    interns.intern_type(u32_desc(t_err));
    interns.intern_type(TypeDescriptor {
        id: t_never,
        name: None,
        kind: TypeKind::Never,
        layout: LayoutFacts::zst(),
        js: base_facts(t_never),
    });

    // Plain struct (single JS hidden class).
    let mut struct_js = base_facts(t_struct);
    struct_js.is_indirect = true;
    struct_js.needs_clone = true;
    interns.intern_type(TypeDescriptor {
        id: t_struct,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 700,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_struct,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_0),
                        ty: t_i32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_1),
                        ty: t_err,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: struct_js,
    });

    // Fieldless enum (primitive JS number/string tag).
    let mut fieldless_js = base_facts(t_fieldless);
    fieldless_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: true });
    interns.intern_type(TypeDescriptor {
        id: t_fieldless,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 701,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_a,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_b,
                        fields: IndexVec::new(),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: fieldless_js,
    });

    // Multi-variant payload-bearing enum (stays IntTag { fieldless: false }, distinct shapes).
    let mut poly_js = base_facts(t_poly_enum);
    poly_js.is_indirect = true;
    poly_js.needs_clone = true;
    poly_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: t_poly_enum,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 702,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_a,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_0),
                            ty: t_i32,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_b,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: t_i32,
                                offset: 4,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_1),
                                ty: t_struct,
                                offset: 8,
                            },
                        ]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: poly_js,
    });

    // Transparent wrapper over the polymorphic enum.
    let mut wrap_js = base_facts(t_wrap_poly);
    wrap_js.is_indirect = true;
    wrap_js.needs_clone = true;
    wrap_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_poly_enum,
    });
    wrap_js.peeled = t_poly_enum;
    interns.intern_type(TypeDescriptor {
        id: t_wrap_poly,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 703,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_wrap,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: t_poly_enum,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: wrap_js,
    });

    // Single-inhabited 2-variant enum with 2 payload fields: stays tagged (1 hidden class).
    let mut single_boxed_js = base_facts(t_single_boxed);
    single_boxed_js.is_indirect = true;
    single_boxed_js.needs_clone = true;
    single_boxed_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: t_single_boxed,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 704,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_a,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: t_i32,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_1),
                                ty: t_err,
                                offset: 4,
                            },
                        ]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_b,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_0),
                            ty: t_never,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: single_boxed_js,
    });

    // Single-inhabited 2-variant enum with 1 polymorphic payload field: unboxed via NullNiche
    // directly into `t_poly_enum`, so an outer `Result` must decline `ErrBox`.
    let mut single_unboxed_js = base_facts(t_single_unboxed_poly);
    single_unboxed_js.is_indirect = true;
    single_unboxed_js.needs_clone = true;
    single_unboxed_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: t_single_unboxed_poly,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 705,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_a,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_0),
                            ty: t_poly_enum,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_b,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_0),
                            ty: t_never,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: single_unboxed_js,
    });

    // Union ADT (disallowed).
    let mut union_js = base_facts(t_union);
    union_js.is_indirect = true;
    union_js.needs_clone = true;
    interns.intern_type(TypeDescriptor {
        id: t_union,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 706,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: s_union,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_0),
                    ty: t_i32,
                    offset: 0,
                }]),
                opaque: false,
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: union_js,
    });

    let mk_opt = |id: TypeId, def_hash: u64, inner: TypeId| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: inner,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(20, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };

    let mk_res = |id: TypeId, def_hash: u64, ok_ty: TypeId, err_ty: TypeId| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_ok,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: ok_ty,
                                offset: 4,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_err,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: err_ty,
                                offset: 4,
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
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };

    interns.intern_type(mk_opt(t_opt_struct, 710, t_struct));
    interns.intern_type(mk_opt(t_opt_opt_struct, 711, t_opt_struct));
    interns.intern_type(mk_opt(t_opt_poly, 712, t_poly_enum));
    interns.intern_type(mk_opt(t_opt_opt_poly, 713, t_opt_poly));

    interns.intern_type(mk_res(t_res_i32, 720, t_i32, t_err));
    interns.intern_type(mk_res(t_res_struct, 721, t_struct, t_err));
    interns.intern_type(mk_res(t_res_fieldless, 722, t_fieldless, t_err));
    interns.intern_type(mk_res(t_res_opt_struct, 723, t_opt_struct, t_err));
    interns.intern_type(mk_res(t_res_opt_opt_struct, 724, t_opt_opt_struct, t_err));
    interns.intern_type(mk_res(t_res_single_boxed, 725, t_single_boxed, t_err));
    interns.intern_type(mk_res(t_res_poly, 726, t_poly_enum, t_err));
    interns.intern_type(mk_res(t_res_opt_poly, 727, t_opt_poly, t_err));
    interns.intern_type(mk_res(t_res_opt_opt_poly, 728, t_opt_opt_poly, t_err));
    interns.intern_type(mk_res(t_res_wrap_poly, 729, t_wrap_poly, t_err));
    interns.intern_type(mk_res(
        t_res_single_unboxed_poly,
        730,
        t_single_unboxed_poly,
        t_err,
    ));
    interns.intern_type(mk_res(t_res_union, 731, t_union, t_err));

    let t_unit = TypeId(0);
    interns.intern_type(unit_desc(t_unit));

    let fn_name = JsName::new("err_box_monomorphic_gate_user".to_owned());
    let all_res_tys = [
        t_res_i32,
        t_res_struct,
        t_res_fieldless,
        t_res_opt_struct,
        t_res_opt_opt_struct,
        t_res_single_boxed,
        t_res_poly,
        t_res_opt_poly,
        t_res_opt_opt_poly,
        t_res_wrap_poly,
        t_res_single_unboxed_poly,
        t_res_union,
    ];
    let mk_table = |shared: Arc<Interns>| {
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 799,
            },
            instantiation: 0,
        };
        let mut locals = vec![crate::jir::semantic::Local {
            ty: t_unit,
            role: crate::jir::semantic::LocalRole::Return,
        }];
        for ty in all_res_tys {
            locals.push(crate::jir::semantic::Local {
                ty,
                role: crate::jir::semantic::LocalRole::Temporary,
            });
        }
        let body = Body::Function(FnBody {
            item: item_id,
            locals: mires_object::index_vec::IndexVec::from(locals),
            blocks: mires_object::index_vec::IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
        });
        let jir = LinkJir::from_decoded(
            mires_object::jir::summary::ItemSummary::synthetic_available(
                fn_name.clone(),
                Some(item_id),
            ),
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            shared,
        );
        let mut t = BTreeMap::new();
        t.insert(
            fn_name.clone(),
            LinkItem {
                js: String::new(),
                name: fn_name.clone(),
                kind: ItemKind::Fn,
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            },
        );
        t
    };

    let reachable = vec![fn_name.clone()];
    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let mut table_whole = mk_table(Arc::new(interns.clone()));
    let whole_plan = specialize_table(
        &mut table_whole,
        &reachable,
        &reachable,
        &BTreeSet::new(),
        &opts,
    );

    let table_dense = mk_table(Arc::new(interns));
    let offered: BTreeSet<JsName> = reachable.iter().cloned().collect();
    let facts = scan_partition_repr_facts(
        &table_dense,
        &reachable,
        &offered,
        &BTreeMap::<ItemId, JsName>::new(),
        &BTreeMap::<TypeId, JsName>::new(),
        &opts,
    );
    let rt = PartitionReprFacts::from_wire_bytes(&facts.to_wire_bytes())
        .expect("round-trip partition repr facts");
    let (dense_plan, _) = solve_repr_plans_from_partition_facts(&[&rt], &BTreeSet::new(), &opts);

    assert_eq!(
        dense_plan, whole_plan,
        "partition_facts dense solver must agree bit-for-bit with analyze.rs"
    );

    let err_box = SpecializedEnumRepr::ErrBox {
        ok_variant: VariantIdx(0),
        ok_field: FieldIdx(0),
        err_variant: VariantIdx(1),
        err_field: FieldIdx(0),
    };
    let int_tag = SpecializedEnumRepr::IntTag { fieldless: false };

    // Monomorphic / primitive Ok payloads select ErrBox.
    for (ty, label) in [
        (t_res_i32, "Result<i32, E>"),
        (t_res_struct, "Result<Struct, E>"),
        (t_res_fieldless, "Result<FieldlessEnum, E>"),
        (t_res_opt_struct, "Result<Option<Struct>, E>"),
        (t_res_opt_opt_struct, "Result<Option<Option<Struct>>, E>"),
        (
            t_res_single_boxed,
            "Result<SingleInhabitedMultiFieldEnum, E>",
        ),
    ] {
        assert_eq!(
            whole_plan.decisions.get(&ty),
            Some(&err_box),
            "{label} must select ErrBox"
        );
    }

    // Polymorphic / multi-shape Ok payloads decline ErrBox and stay on IntTag { fieldless: false }.
    for (ty, label) in [
        (t_res_poly, "Result<MultiVariantPayloadEnum, E>"),
        (t_res_opt_poly, "Result<Option<MultiVariantPayloadEnum>, E>"),
        (
            t_res_opt_opt_poly,
            "Result<Option<Option<MultiVariantPayloadEnum>>, E>",
        ),
        (
            t_res_wrap_poly,
            "Result<TransparentWrap<MultiVariantPayloadEnum>, E>",
        ),
        (
            t_res_single_unboxed_poly,
            "Result<SingleInhabitedUnboxedPoly, E>",
        ),
        (t_res_union, "Result<Union, E>"),
    ] {
        assert_eq!(
            whole_plan.decisions.get(&ty),
            Some(&int_tag),
            "{label} must decline ErrBox and stay on IntTag"
        );
    }
}

#[test]
fn splits_float_keys_on_internal_int_tag_enums_and_fails_closed_on_boundary_and_collision() {
    use mires_object::jir::types::FloatWidth;

    let mut interns = Interns::new();
    let s_0 = interns.intern_str("_0");
    let s_0f = interns.intern_str("_0$f");
    let s_f64 = interns.intern_str("F64");
    let s_u64 = interns.intern_str("U64");
    let s_i64 = interns.intern_str("I64");

    let t_unit = TypeId(0);
    let t_f64 = TypeId(1);
    let t_u64 = TypeId(2);
    let t_i64 = TypeId(3);
    let t_parser_num = TypeId(10);
    let t_pure_f64_pair = TypeId(11);
    let t_exported_num = TypeId(12);
    let t_colliding = TypeId(13);

    interns.intern_type(unit_desc(t_unit));
    interns.intern_type(TypeDescriptor {
        id: t_f64,
        name: None,
        kind: TypeKind::Float(FloatWidth::F64),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_f64),
    });
    let mut u64_js = base_facts(t_u64);
    u64_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W64,
    });
    interns.intern_type(TypeDescriptor {
        id: t_u64,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: u64_js,
    });
    let mut i64_js = base_facts(t_i64);
    i64_js.shape = JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W64,
    });
    interns.intern_type(TypeDescriptor {
        id: t_i64,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W64,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: i64_js,
    });

    let mk_enum = |id: TypeId, hash: u64, variants: Vec<VariantDescriptor>| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(variants),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
            js,
        }
    };

    let f_desc = |k, ty| FieldDescriptor {
        key: FieldKey::Name(k),
        ty,
        offset: 8,
    };

    // 1. Mixed F64(f64) | U64(u64) | I64(i64) on `_0`: F64 splits to `_0$f`, U64/I64 keep `_0`.
    interns.intern_type(mk_enum(
        t_parser_num,
        901,
        vec![
            VariantDescriptor {
                name: s_f64,
                fields: IndexVec::from(vec![f_desc(s_0, t_f64)]),
                logical_discr: 0,
            },
            VariantDescriptor {
                name: s_u64,
                fields: IndexVec::from(vec![f_desc(s_0, t_u64)]),
                logical_discr: 1,
            },
            VariantDescriptor {
                name: s_i64,
                fields: IndexVec::from(vec![f_desc(s_0, t_i64)]),
                logical_discr: 2,
            },
        ],
    ));

    // 2. Pure float tuple enum A(f64) | B(f64) on `_0`: both rename `_0` -> `_0$f`.
    interns.intern_type(mk_enum(
        t_pure_f64_pair,
        902,
        vec![
            VariantDescriptor {
                name: s_f64,
                fields: IndexVec::from(vec![f_desc(s_0, t_f64)]),
                logical_discr: 0,
            },
            VariantDescriptor {
                name: s_u64,
                fields: IndexVec::from(vec![f_desc(s_0, t_f64)]),
                logical_discr: 1,
            },
        ],
    ));

    // 3. Exported enum with F64(f64) | U64(u64): stays Tag with untouched `_0`.
    interns.intern_type(mk_enum(
        t_exported_num,
        903,
        vec![
            VariantDescriptor {
                name: s_f64,
                fields: IndexVec::from(vec![f_desc(s_0, t_f64)]),
                logical_discr: 0,
            },
            VariantDescriptor {
                name: s_u64,
                fields: IndexVec::from(vec![f_desc(s_0, t_u64)]),
                logical_discr: 1,
            },
        ],
    ));

    // 4. Colliding `_0$f` already present on another variant: fails closed (keeps `_0`).
    interns.intern_type(mk_enum(
        t_colliding,
        904,
        vec![
            VariantDescriptor {
                name: s_f64,
                fields: IndexVec::from(vec![f_desc(s_0, t_f64)]),
                logical_discr: 0,
            },
            VariantDescriptor {
                name: s_u64,
                fields: IndexVec::from(vec![f_desc(s_0, t_u64), f_desc(s_0f, t_i64)]),
                logical_discr: 1,
            },
        ],
    ));

    let shared = Arc::new(interns);
    let fn_internal = JsName::new("internal_user".to_owned());
    let fn_export = JsName::new("exported_user".to_owned());

    let mk_fn_item = |name: JsName, hash: u64, linkage: Linkage, tys: &[TypeId], ret: TypeId| {
        let mut locals = vec![crate::jir::semantic::Local {
            ty: ret,
            role: crate::jir::semantic::LocalRole::Return,
        }];
        for &ty in tys {
            locals.push(crate::jir::semantic::Local {
                ty,
                role: crate::jir::semantic::LocalRole::Temporary,
            });
        }
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            instantiation: 0,
        };
        let body = Body::Function(FnBody {
            item: item_id,
            locals: mires_object::index_vec::IndexVec::from(locals),
            blocks: mires_object::index_vec::IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: ret,
                abi: AbiSignature::default(),
            },
        });
        let jir = LinkJir::from_decoded(
            mires_object::jir::summary::ItemSummary::synthetic_available(
                name.clone(),
                Some(item_id),
            ),
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            shared.clone(),
        );
        LinkItem {
            js: String::new(),
            name,
            kind: ItemKind::Fn,
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage,
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        }
    };

    let mut table = BTreeMap::new();
    table.insert(
        fn_internal.clone(),
        mk_fn_item(
            fn_internal.clone(),
            910,
            Linkage::internal(),
            &[t_parser_num, t_pure_f64_pair, t_colliding],
            t_unit,
        ),
    );
    table.insert(
        fn_export.clone(),
        mk_fn_item(
            fn_export.clone(),
            911,
            Linkage::exported(fn_export.clone()),
            &[],
            t_exported_num,
        ),
    );
    let mut table_subset = table.clone();

    let reachable = vec![fn_internal.clone(), fn_export];
    let offered = reachable.clone();
    let opts = Opts::default().with_optimized();

    let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
    // ThinLTO subset rewrite must produce identical rewritten keys.
    super::apply::rewrite_subset_interns(&mut table_subset, &reachable, &plan);

    let variant_field_keys = |tbl: &BTreeMap<JsName, LinkItem>, ty: TypeId| -> Vec<Vec<String>> {
        let interns = tbl[&fn_internal].jir.interns().expect("interns");
        let desc = interns.types.get(ty).expect("desc");
        let TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        else {
            panic!("not enum");
        };
        variants
            .iter()
            .map(|v| {
                v.fields
                    .iter()
                    .map(|f| match f.key {
                        FieldKey::Name(s) => interns.str(s).unwrap().to_owned(),
                        FieldKey::Index(_) | FieldKey::Transparent => String::new(),
                    })
                    .collect()
            })
            .collect()
    };

    for tbl in [&table, &table_subset] {
        assert_eq!(
            variant_field_keys(tbl, t_parser_num),
            vec![vec!["_0$f"], vec!["_0"], vec!["_0"]],
            "mixed float/non-float IntTag enum must split float variant to _0$f"
        );
        assert_eq!(
            variant_field_keys(tbl, t_pure_f64_pair),
            vec![vec!["_0$f"], vec!["_0$f"]],
            "all-float _0 IntTag enum must isolate onto _0$f away from global _0 map"
        );
        assert_eq!(
            variant_field_keys(tbl, t_exported_num),
            vec![vec!["_0"], vec!["_0"]],
            "exported enum must fail closed and keep original _0 key"
        );
        assert_eq!(
            variant_field_keys(tbl, t_colliding),
            vec![vec!["_0"], vec!["_0", "_0$f"]],
            "enum with pre-existing _0$f key must fail closed on collision"
        );
    }
}

#[test]
fn immutable_structs_coinductive_positive_and_fail_closed_negatives() {
    use mires_object::jir::semantic::{
        AggregateKind, Local, LocalRole, Projection, RawPointerKind,
    };

    let mut interns = Interns::default();
    let s_inner = interns.intern_str("Inner");
    let s_outer = interns.intern_str("Outer");
    let s_shared_ok = interns.intern_str("SharedOk");
    let s_mut_ref = interns.intern_str("MutRefStruct");
    let s_field_wr = interns.intern_str("FieldWriteStruct");
    let s_raw_ptr = interns.intern_str("RawPtrStruct");
    let s_uc = interns.intern_str("UnsafeCell");
    let s_uc_hold = interns.intern_str("UcHolder");
    let s_drop = interns.intern_str("DropStruct");
    let s_exp = interns.intern_str("ExportedStruct");
    let s_id_mut = interns.intern_str("IdentityMutated");
    let s_undom = interns.intern_str("UndominatedBorrow");
    let s_a = interns.intern_str("a");
    let s_b = interns.intern_str("b");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_v0 = interns.intern_str("V0");
    let s_v1 = interns.intern_str("V1");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_inner = TypeId(3);
    let t_tup = TypeId(4);
    let t_outer = TypeId(5);
    let t_opt_inner = TypeId(6);
    let t_enum_inner = TypeId(7);
    let t_shared_ok = TypeId(8);
    let t_mut_ref = TypeId(9);
    let t_field_wr = TypeId(10);
    let t_raw_ptr = TypeId(11);
    let t_uc = TypeId(12);
    let t_uc_hold = TypeId(13);
    let t_drop = TypeId(14);
    let t_exp = TypeId(15);
    let t_id_mut = TypeId(16);
    let t_undom = TypeId(17);
    let t_ref_shared_ok = TypeId(18);
    let t_ref_mut = TypeId(19);
    let t_raw_ty = TypeId(20);
    let t_ref_id_mut = TypeId(21);
    let t_ref_undom = TypeId(22);

    let mk_struct = |id: TypeId, hash: u64, name: StrId, fields: Vec<(StrId, TypeId)>| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        TypeDescriptor {
            id,
            name: Some(name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(
                        fields
                            .into_iter()
                            .enumerate()
                            .map(|(i, (k, ty))| FieldDescriptor {
                                key: FieldKey::Name(k),
                                ty,
                                offset: (i * 4) as u64,
                            })
                            .collect::<Vec<_>>(),
                    ),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };

    let mut tup_js = base_facts(t_tup);
    tup_js.is_indirect = true;
    tup_js.needs_clone = true;
    let d_tup = TypeDescriptor {
        id: t_tup,
        name: None,
        kind: TypeKind::Tuple(vec![t_u32, t_inner]),
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: tup_js,
    };

    let mut d_drop = mk_struct(t_drop, 1007, s_drop, vec![(s_a, t_u32), (s_b, t_u32)]);
    d_drop.layout = d_drop
        .layout
        .with_drop(mires_object::jir::types::DropKind::Own);

    let d_raw_ty = TypeDescriptor {
        id: t_raw_ty,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_raw_ptr,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: {
            let mut j = base_facts(t_raw_ty);
            j.shape = JsShape::Pointer(PointerForm::Thin);
            j
        },
    };
    let mut d_ref_mut = ref_desc(t_ref_mut, t_mut_ref, PointerForm::Thin);
    if let TypeKind::Reference { mutable, .. } = &mut d_ref_mut.kind {
        *mutable = true;
    }

    for desc in [
        unit_desc(t_unit),
        u32_desc(t_u32),
        mk_struct(t_inner, 1001, s_inner, vec![(s_a, t_u32), (s_b, t_u32)]),
        d_tup,
        mk_struct(t_outer, 1002, s_outer, vec![(s_a, t_inner), (s_b, t_tup)]),
        option_desc(t_opt_inner, t_inner, s_none, s_some, s_f0),
        payload_enum_desc(t_enum_inner, 1003, s_v0, t_inner, s_v1, t_outer, s_f0),
        mk_struct(
            t_shared_ok,
            1004,
            s_shared_ok,
            vec![(s_a, t_u32), (s_b, t_u32)],
        ),
        mk_struct(t_mut_ref, 1005, s_mut_ref, vec![(s_a, t_u32), (s_b, t_u32)]),
        mk_struct(
            t_field_wr,
            1006,
            s_field_wr,
            vec![(s_a, t_u32), (s_b, t_u32)],
        ),
        mk_struct(t_raw_ptr, 1008, s_raw_ptr, vec![(s_a, t_u32), (s_b, t_u32)]),
        mk_struct(t_uc, 1009, s_uc, vec![(s_a, t_u32), (s_b, t_u32)]),
        mk_struct(t_uc_hold, 1010, s_uc_hold, vec![(s_a, t_uc), (s_b, t_u32)]),
        d_drop,
        mk_struct(t_exp, 1011, s_exp, vec![(s_a, t_u32), (s_b, t_u32)]),
        mk_struct(t_id_mut, 1012, s_id_mut, vec![(s_a, t_u32), (s_b, t_u32)]),
        mk_struct(t_undom, 1013, s_undom, vec![(s_a, t_u32), (s_b, t_u32)]),
        ref_desc(t_ref_shared_ok, t_shared_ok, PointerForm::Thin),
        d_ref_mut,
        d_raw_ty,
        ref_desc(t_ref_id_mut, t_id_mut, PointerForm::Thin),
        ref_desc(t_ref_undom, t_undom, PointerForm::Thin),
    ] {
        interns.types.insert(desc);
    }
    let shared = Arc::new(interns);

    // Local 0 = Return (), 1 = cond(u32), 2 = SharedOk, 3 = &SharedOk,
    // 4 = MutRefStruct, 5 = &mut MutRefStruct, 6 = FieldWriteStruct,
    // 7 = RawPtrStruct, 8 = *const RawPtrStruct,
    // 9 = IdentityMutated, 10 = &IdentityMutated,
    // 11 = UndominatedBorrow, 12 = &UndominatedBorrow.
    let locals = vec![
        Local {
            role: LocalRole::Return,
            ty: t_unit,
        },
        Local {
            role: LocalRole::Argument,
            ty: t_u32,
        },
        Local {
            role: LocalRole::Temporary,
            ty: t_shared_ok,
        },
        Local {
            role: LocalRole::Temporary,
            ty: t_ref_shared_ok,
        },
        Local {
            role: LocalRole::Temporary,
            ty: t_mut_ref,
        },
        Local {
            role: LocalRole::Temporary,
            ty: t_ref_mut,
        },
        Local {
            role: LocalRole::Temporary,
            ty: t_field_wr,
        },
        Local {
            role: LocalRole::Temporary,
            ty: t_raw_ptr,
        },
        Local {
            role: LocalRole::Temporary,
            ty: t_raw_ty,
        },
        Local {
            role: LocalRole::Temporary,
            ty: t_id_mut,
        },
        Local {
            role: LocalRole::Temporary,
            ty: t_ref_id_mut,
        },
        Local {
            role: LocalRole::Temporary,
            ty: t_undom,
        },
        Local {
            role: LocalRole::Temporary,
            ty: t_ref_undom,
        },
    ];
    let bare_place = |l: u32, ty: TypeId| Place {
        local: LocalId(l),
        projection: Vec::new(),
        ty,
    };
    let u32_zero = Operand {
        ty: t_u32,
        kind: OperandKind::Constant(Constant::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
    };
    let mk_agg = |ty: TypeId| Rvalue::Aggregate {
        kind: AggregateKind::Adt {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: ty.0 as u64,
            },
            variant: VariantIdx(0),
            active_field: None,
        },
        result: ty,
        operands: vec![u32_zero.clone(), u32_zero.clone()],
    };
    let stmt = |kind: StatementKind| Statement { kind };

    // bb0: single write + shared borrow on SharedOk; &mut on MutRefStruct;
    //      field write on FieldWriteStruct; RawPointer on RawPtrStruct;
    //      DOUBLE bare write + shared borrow on IdentityMutated;
    //      Switch(cond) -> [1: bb1, otherwise: bb2]
    // bb1: single write to UndominatedBorrow; Goto bb2
    // bb2: shared borrow of UndominatedBorrow (NOT dominated by bb1!); Return
    let blocks = vec![
        BasicBlock {
            cleanup: false,
            statements: vec![
                stmt(StatementKind::Assign {
                    destination: bare_place(2, t_shared_ok),
                    value: mk_agg(t_shared_ok),
                }),
                stmt(StatementKind::Assign {
                    destination: bare_place(3, t_ref_shared_ok),
                    value: Rvalue::Reference {
                        place: bare_place(2, t_shared_ok),
                        kind: BorrowKind::Shared,
                    },
                }),
                stmt(StatementKind::Assign {
                    destination: bare_place(5, t_ref_mut),
                    value: Rvalue::Reference {
                        place: bare_place(4, t_mut_ref),
                        kind: BorrowKind::Mutable,
                    },
                }),
                stmt(StatementKind::Assign {
                    destination: Place {
                        local: LocalId(6),
                        projection: vec![Projection::Field {
                            field: FieldIdx(0),
                            ty: t_u32,
                        }],
                        ty: t_u32,
                    },
                    value: Rvalue::Use(u32_zero.clone()),
                }),
                stmt(StatementKind::Assign {
                    destination: bare_place(8, t_raw_ty),
                    value: Rvalue::RawPointer {
                        place: bare_place(7, t_raw_ptr),
                        kind: RawPointerKind::Const,
                    },
                }),
                stmt(StatementKind::Assign {
                    destination: bare_place(9, t_id_mut),
                    value: mk_agg(t_id_mut),
                }),
                stmt(StatementKind::Assign {
                    destination: bare_place(10, t_ref_id_mut),
                    value: Rvalue::Reference {
                        place: bare_place(9, t_id_mut),
                        kind: BorrowKind::Shared,
                    },
                }),
                stmt(StatementKind::Assign {
                    destination: bare_place(9, t_id_mut),
                    value: mk_agg(t_id_mut),
                }),
            ],
            terminator: Terminator::Switch {
                discriminant: Operand {
                    ty: t_u32,
                    kind: OperandKind::Copy(bare_place(1, t_u32)),
                },
                targets: vec![(1, BlockId(1))],
                otherwise: BlockId(2),
            },
        },
        BasicBlock {
            cleanup: false,
            statements: vec![stmt(StatementKind::Assign {
                destination: bare_place(11, t_undom),
                value: mk_agg(t_undom),
            })],
            terminator: Terminator::Goto(BlockId(2)),
        },
        BasicBlock {
            cleanup: false,
            statements: vec![stmt(StatementKind::Assign {
                destination: bare_place(12, t_ref_undom),
                value: Rvalue::Reference {
                    place: bare_place(11, t_undom),
                    kind: BorrowKind::Shared,
                },
            })],
            terminator: Terminator::Return,
        },
    ];

    let f_int = JsName::new("internal_structs".to_owned());
    let f_exp = JsName::new("exported_structs".to_owned());
    let int_body = Body::Function(FnBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1090,
            },
            instantiation: 0,
        },
        locals: IndexVec::from(locals),
        blocks: IndexVec::from(blocks),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![t_u32],
            result: t_unit,
            abi: AbiSignature::default(),
        },
    });
    let int_item = LinkItem {
        js: String::new(),
        name: f_int.clone(),
        kind: ItemKind::Fn,
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: String::new(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: LinkJir::from_decoded(
            mires_object::jir::summary::ItemSummary::synthetic_available(
                f_int.clone(),
                Some(int_body.item()),
            ),
            int_body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            shared.clone(),
        ),
    };
    let mut table = BTreeMap::new();
    table.insert(f_int.clone(), int_item);
    table.insert(
        f_exp.clone(),
        dummy_item("exported_structs", shared, t_exp, true),
    );
    let reachable = vec![f_int.clone(), f_exp];
    let opts = Opts::default().with_optimized();

    let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);
    let updated = &table[&f_int].jir.interns().unwrap().types;

    for ty in [t_inner, t_tup, t_outer, t_shared_ok] {
        assert!(
            plan.immutable_structs.contains(&ty),
            "expected {ty:?} in immutable_structs"
        );
        assert!(
            !updated.needs_clone(ty),
            "expected {ty:?} needs_clone == false"
        );
    }
    assert!(
        plan.immutable_int_tag_enums.contains(&t_enum_inner),
        "enum containing deeply immutable struct must coinductively be immutable"
    );
    assert!(!updated.needs_clone(t_enum_inner));
    assert!(
        !updated.needs_clone(t_opt_inner),
        "NullNiche Option<ImmutStruct> must inherit needs_clone == false"
    );

    for (label, ty) in [
        ("MutRefStruct", t_mut_ref),
        ("FieldWriteStruct", t_field_wr),
        ("RawPtrStruct", t_raw_ptr),
        ("UnsafeCell", t_uc),
        ("UcHolder", t_uc_hold),
        ("DropStruct", t_drop),
        ("ExportedStruct", t_exp),
        ("IdentityMutated", t_id_mut),
        ("UndominatedBorrow", t_undom),
    ] {
        assert!(
            !plan.immutable_structs.contains(&ty),
            "{label} ({ty:?}) must NOT be in immutable_structs"
        );
        assert!(
            updated.needs_clone(ty),
            "{label} ({ty:?}) must retain needs_clone == true"
        );
    }
}

#[test]
fn opaque_host_handle_and_host_try_preserve_rc_newtype_erasure_and_fail_closed() {
    use mires_object::jir::semantic::{Local, LocalRole};
    use mires_object::jir::types::{HeapAllocator, SigAbi, SigDescriptor, StructCandidate};

    let mut interns = Interns::default();
    let s_ptr = interns.intern_str("ptr");
    let s_ph = interns.intern_str("phantom");
    let s_rc = interns.intern_str("Rc");
    let s_props = interns.intern_str("Props");
    let s_handle = interns.intern_str("HostHandle");
    let s_comp = interns.intern_str("Component");
    let s_bad_op = interns.intern_str("BadOpaque");
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_f0 = interns.intern_str("_0");
    let s_try = interns.intern_str("mires.host.try");
    let s_cb1 = interns.intern_str("mires.host.callback1");
    let s_fn_try_ok = interns.intern_str("fndef_try_ok");
    let s_fn_try_bad = interns.intern_str("fndef_try_bad");
    let s_fn_cb_ok = interns.intern_str("fndef_cb_ok");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_raw_ptr = TypeId(3);
    let t_handle = TypeId(4);
    let t_rc_comp = TypeId(5);
    let t_rc_bad_op = TypeId(6);
    let t_rc_try_ok = TypeId(7);
    let t_rc_try_bad = TypeId(8);
    let t_rc_cb_cap = TypeId(9);
    let t_props = TypeId(10);
    let t_comp = TypeId(11);
    let t_bad_op = TypeId(12);
    let t_res_try_ok = TypeId(13);
    let t_res_try_bad = TypeId(14);
    let t_fndef_try_ok = TypeId(15);
    let t_fndef_try_bad = TypeId(16);
    let t_fndef_cb_ok = TypeId(17);
    let t_clos_cb_ok = TypeId(18);

    let sig_try_ok = interns.intern_sig(SigDescriptor {
        inputs: Vec::new(),
        output: t_rc_try_ok,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let sig_try_bad = interns.intern_sig(SigDescriptor {
        inputs: Vec::new(),
        output: t_rc_try_bad,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let sig_cb_ok = interns.intern_sig(SigDescriptor {
        inputs: vec![t_handle],
        output: t_unit,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });

    let mut raw_ptr_js = base_facts(t_raw_ptr);
    raw_ptr_js.shape = JsShape::Pointer(PointerForm::Thin);
    let d_raw_ptr = TypeDescriptor {
        id: t_raw_ptr,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: raw_ptr_js,
    };

    let d_handle = TypeDescriptor {
        id: t_handle,
        name: Some(s_handle),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 2000,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_handle,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_handle),
    };

    let mk_rc = |id: TypeId, hash: u64| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        let mut layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
        layout.drop = DropKind::Own;
        TypeDescriptor {
            id,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: vec![t_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: t_raw_ptr,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_ph),
                            ty: t_unit,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout,
            js,
        }
    };

    let mut props_js = base_facts(t_props);
    props_js.is_indirect = true;
    props_js.needs_clone = true;
    let d_props = TypeDescriptor {
        id: t_props,
        name: Some(s_props),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 2010,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_props,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_ptr),
                        ty: t_rc_comp,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_u32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: props_js,
    };

    // Transparent `#[js_opaque]` handle `Component<Props>(HostHandle, PhantomData<Props>)`:
    // must strip `EXPORTED | HOST_BOUNDARY` so `Props` and its `Rc` field stay unpinned.
    let mut comp_js = base_facts(t_comp);
    comp_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_handle,
    });
    comp_js.peeled = t_handle;
    let d_comp = TypeDescriptor {
        id: t_comp,
        name: Some(s_comp),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 2011,
            },
            args: vec![t_props],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_comp,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_handle,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: t_unit,
                        offset: 4,
                    },
                ]),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::Opaque,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: comp_js,
    };

    // Non-transparent `BoundaryKind::Opaque` struct: must fail closed and propagate boundary flags.
    let mut bad_op_js = base_facts(t_bad_op);
    bad_op_js.is_indirect = true;
    let d_bad_op = TypeDescriptor {
        id: t_bad_op,
        name: Some(s_bad_op),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 2012,
            },
            args: vec![t_rc_bad_op],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_bad_op,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_handle,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: t_rc_bad_op,
                        offset: 4,
                    },
                ]),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::Opaque,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: bad_op_js,
    };

    let mk_res = |id: TypeId, hash: u64, ok_ty: TypeId| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: vec![ok_ty, t_handle],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_ok,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: ok_ty,
                                offset: 4,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_err,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_handle,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: Some(VariantIdx(0)),
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Result,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };

    let id_try_ok = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 2020,
        },
        instantiation: 0,
    };
    let id_try_bad = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 2021,
        },
        instantiation: 0,
    };
    let id_cb_ok = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 2022,
        },
        instantiation: 0,
    };

    let d_fndef_try_ok = TypeDescriptor {
        id: t_fndef_try_ok,
        name: None,
        kind: TypeKind::FnDef {
            def: id_try_ok.definition,
            sig: sig_try_ok,
            instance: Some(DirectItemRef {
                item: id_try_ok,
                link_name: s_fn_try_ok,
            }),
        },
        layout: LayoutFacts::zst(),
        js: base_facts(t_fndef_try_ok),
    };
    let d_fndef_try_bad = TypeDescriptor {
        id: t_fndef_try_bad,
        name: None,
        kind: TypeKind::FnDef {
            def: id_try_bad.definition,
            sig: sig_try_bad,
            instance: Some(DirectItemRef {
                item: id_try_bad,
                link_name: s_fn_try_bad,
            }),
        },
        layout: LayoutFacts::zst(),
        js: base_facts(t_fndef_try_bad),
    };
    let d_fndef_cb_ok = TypeDescriptor {
        id: t_fndef_cb_ok,
        name: None,
        kind: TypeKind::FnDef {
            def: id_cb_ok.definition,
            sig: sig_cb_ok,
            instance: Some(DirectItemRef {
                item: id_cb_ok,
                link_name: s_fn_cb_ok,
            }),
        },
        layout: LayoutFacts::zst(),
        js: base_facts(t_fndef_cb_ok),
    };
    let mut clos_layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
    clos_layout.drop = DropKind::Structural;
    let mut clos_js = base_facts(t_clos_cb_ok);
    clos_js.is_indirect = true;
    let d_clos_cb_ok = TypeDescriptor {
        id: t_clos_cb_ok,
        name: None,
        kind: TypeKind::Closure {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 2023,
            },
            upvars: vec![t_rc_cb_cap],
            fn_pointer_shim: None,
        },
        layout: clos_layout,
        js: clos_js,
    };

    for desc in [
        unit_desc(t_unit),
        u32_desc(t_u32),
        d_raw_ptr,
        d_handle,
        mk_rc(t_rc_comp, 2001),
        mk_rc(t_rc_bad_op, 2002),
        mk_rc(t_rc_try_ok, 2003),
        mk_rc(t_rc_try_bad, 2004),
        mk_rc(t_rc_cb_cap, 2005),
        d_props,
        d_comp,
        d_bad_op,
        mk_res(t_res_try_ok, 2013, t_rc_try_ok),
        mk_res(t_res_try_bad, 2014, t_rc_try_bad),
        d_fndef_try_ok,
        d_fndef_try_bad,
        d_fndef_cb_ok,
        d_clos_cb_ok,
    ] {
        interns.intern_type(desc);
    }
    let shared = Arc::new(interns);

    let mk_fn = |name: &str,
                 item: ItemId,
                 args: Vec<TypeId>,
                 result: TypeId,
                 semantic: BodySemantic,
                 exported: bool,
                 locals: Vec<Local>,
                 blocks: Vec<BasicBlock>| {
        let js_name = JsName::new(name.to_owned());
        let body = Body::Function(FnBody {
            item,
            locals: IndexVec::from(locals),
            blocks: IndexVec::from(blocks),
            semantic,
            signature: Signature {
                arguments: args,
                result,
                abi: AbiSignature::default(),
            },
        });
        let jir = LinkJir::from_decoded(
            mires_object::jir::summary::ItemSummary::synthetic_available(
                js_name.clone(),
                Some(item),
            ),
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            shared.clone(),
        );
        LinkItem {
            js: String::new(),
            name: js_name.clone(),
            kind: ItemKind::Fn,
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: if exported {
                Linkage::exported(js_name)
            } else {
                Linkage::internal()
            },
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        }
    };

    let host_call = |section: StrId, arg_local: u32, arg_ty: TypeId, dst_ty: TypeId, next: u32| {
        Terminator::Call(Call {
            callee: Callee::Direct(DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: next as u64,
                    },
                    instantiation: 0,
                },
                link_name: section,
            }),
            arguments: vec![Operand {
                ty: arg_ty,
                kind: OperandKind::Move(Place {
                    local: LocalId(arg_local),
                    projection: Vec::new(),
                    ty: arg_ty,
                }),
            }],
            destination: Place {
                local: LocalId(0),
                projection: Vec::new(),
                ty: dst_ty,
            },
            target: Some(BlockId(next)),
            unwind: Unwind::Continue,
            semantic: CallSemantic::Host(HostPayload::Marker {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: next as u64,
                },
                section,
                helpers: Vec::new(),
            }),
            track_caller: mires_object::jir::origin::CallerLocation::None,
        })
    };

    let driver_blocks = vec![
        BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: host_call(s_try, 1, t_fndef_try_ok, t_res_try_ok, 1),
        },
        BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: host_call(s_try, 2, t_fndef_try_bad, t_res_try_bad, 2),
        },
        BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: host_call(s_cb1, 3, t_fndef_cb_ok, t_handle, 3),
        },
        BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: host_call(s_cb1, 4, t_clos_cb_ok, t_handle, 4),
        },
        BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Return,
        },
    ];
    let driver_locals = vec![
        Local {
            role: LocalRole::Return,
            ty: t_unit,
        },
        Local {
            role: LocalRole::Temporary,
            ty: t_fndef_try_ok,
        },
        Local {
            role: LocalRole::Temporary,
            ty: t_fndef_try_bad,
        },
        Local {
            role: LocalRole::Temporary,
            ty: t_fndef_cb_ok,
        },
        Local {
            role: LocalRole::Temporary,
            ty: t_clos_cb_ok,
        },
    ];
    let ret_block = vec![BasicBlock {
        cleanup: false,
        statements: Vec::new(),
        terminator: Terminator::Return,
    }];

    let mut table = BTreeMap::new();
    let mut insert = |item: LinkItem| {
        table.insert(item.name.clone(), item);
    };
    insert(mk_fn(
        "exp_handles",
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 2030,
            },
            instantiation: 0,
        },
        vec![t_comp, t_bad_op],
        t_unit,
        BodySemantic::Ordinary,
        true,
        vec![Local {
            role: LocalRole::Return,
            ty: t_unit,
        }],
        ret_block.clone(),
    ));
    insert(mk_fn(
        "driver",
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 2031,
            },
            instantiation: 0,
        },
        Vec::new(),
        t_unit,
        BodySemantic::Ordinary,
        false,
        driver_locals,
        driver_blocks,
    ));
    insert(mk_fn(
        "fndef_try_ok",
        id_try_ok,
        Vec::new(),
        t_rc_try_ok,
        BodySemantic::Ordinary,
        false,
        vec![Local {
            role: LocalRole::Return,
            ty: t_rc_try_ok,
        }],
        ret_block.clone(),
    ));
    insert(mk_fn(
        "fndef_try_bad",
        id_try_bad,
        Vec::new(),
        t_rc_try_bad,
        BodySemantic::Ordinary,
        false,
        vec![Local {
            role: LocalRole::Return,
            ty: t_rc_try_bad,
        }],
        ret_block.clone(),
    ));
    insert(mk_fn(
        "fndef_cb_ok",
        id_cb_ok,
        vec![t_handle],
        t_unit,
        BodySemantic::Ordinary,
        false,
        vec![Local {
            role: LocalRole::Return,
            ty: t_unit,
        }],
        ret_block.clone(),
    ));
    insert(mk_fn(
        "clos_cb_ok",
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 2023,
            },
            instantiation: t_clos_cb_ok.0,
        },
        vec![t_clos_cb_ok, t_handle],
        t_unit,
        BodySemantic::Ordinary,
        false,
        vec![Local {
            role: LocalRole::Return,
            ty: t_unit,
        }],
        ret_block.clone(),
    ));
    // Two drop glues for `t_clos_cb_ok`: `aaa_offered_drop` (offered) and `zzz_unoffered_drop`
    // (sorts AFTER alphabetically, NOT offered). `build_drop_glue_by_ty` must prefer the offered one!
    insert(mk_fn(
        "aaa_offered_drop",
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 2024,
            },
            instantiation: 0,
        },
        vec![t_clos_cb_ok],
        t_unit,
        BodySemantic::DropGlue {
            ty: t_clos_cb_ok,
            loop_bound: DropGlueLoop::General,
        },
        false,
        vec![Local {
            role: LocalRole::Return,
            ty: t_unit,
        }],
        ret_block.clone(),
    ));
    insert(mk_fn(
        "zzz_unoffered_drop",
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 2025,
            },
            instantiation: 0,
        },
        vec![t_clos_cb_ok],
        t_unit,
        BodySemantic::DropGlue {
            ty: t_clos_cb_ok,
            loop_bound: DropGlueLoop::General,
        },
        false,
        vec![Local {
            role: LocalRole::Return,
            ty: t_unit,
        }],
        ret_block,
    ));

    let reachable: Vec<JsName> = [
        "exp_handles",
        "driver",
        "fndef_try_ok",
        "fndef_cb_ok",
        "clos_cb_ok",
        "aaa_offered_drop",
    ]
    .into_iter()
    .map(|s| JsName::new(s.to_owned()))
    .collect();
    let offered = reachable.clone();
    let opts = Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
    let updated = &table[&JsName::new("driver".to_owned())]
        .jir
        .interns()
        .unwrap()
        .types;

    // 1. Transparent `#[js_opaque]` `Component<Props>` strips `EXPORTED | HOST_BOUNDARY`:
    //    `Rc` inside `Props` gets newtype-erased (`rc_direct = true`, `is_indirect = false`).
    assert!(
        plan.newtype_erasures.contains_key(&t_rc_comp),
        "transparent #[js_opaque] Component<Props> must not pin Props's Rc from newtype_erasures"
    );
    assert!(
        !updated.is_indirect(t_rc_comp),
        "erased Rc<u32> must have is_indirect == false (rc_direct = true)"
    );

    // 2. Non-transparent `BoundaryKind::Opaque` fails closed and pins inner `Rc`.
    assert!(
        !plan.newtype_erasures.contains_key(&t_rc_bad_op),
        "non-transparent BoundaryKind::Opaque must fail closed and pin inner Rc"
    );

    // 3. `HostIntrinsic::Try` with offered `FnDef` pins `Result<Rc, JsValue>` directly to `Tag`
    //    while allowing `Rc` itself to be newtype-erased!
    assert!(
        !plan.decisions.contains_key(&t_res_try_ok),
        "HostIntrinsic::Try Result<Rc, JsValue> must remain pinned to EnumRepr::Tag"
    );
    assert!(
        plan.newtype_erasures.contains_key(&t_rc_try_ok),
        "HostIntrinsic::Try must not transitively taint ok payload Rc<T> with HOST_BOUNDARY"
    );

    // 4. `HostIntrinsic::Try` with unoffered `FnDef` fails closed and pins `Rc`.
    assert!(
        !plan.newtype_erasures.contains_key(&t_rc_try_bad),
        "HostIntrinsic::Try with unoffered FnDef must fail closed and pin Rc"
    );

    // 5. `Callback1` closure capturing `Rc` keeps `Rc` erased because offered drop glue wins over
    //    alphabetically later unoffered drop glue.
    assert!(
        plan.newtype_erasures.contains_key(&t_rc_cb_cap),
        "offered drop glue must not be shadowed by unoffered drop glue on Callback1 closure"
    );
}

#[test]
fn typeof_union_positive_selection_needs_clone_and_option_niche_disjointness() {
    use mires_object::jir::semantic::{Local, LocalRole};
    use mires_object::jir::types::{
        FloatWidth, HeapAllocator, StructCandidate, TypeofTag, TypeofUnionRepr, TypeofVariant,
    };

    let mut interns = Interns::default();
    let s_null = interns.intern_str("Null");
    let s_text = interns.intern_str("Text");
    let s_num = interns.intern_str("Number");
    let s_flag = interns.intern_str("Bool");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_s = interns.intern_str("s");
    let s_ptr = interns.intern_str("ptr");

    let t_unit = TypeId(1);
    let t_f64 = TypeId(2);
    let t_bool = TypeId(3);
    let t_u32 = TypeId(4);
    let t_str_unsized = TypeId(5);
    let t_raw_rc_str = TypeId(6);
    let t_rc_str = TypeId(7);
    let t_string = TypeId(8);
    let t_mut_struct = TypeId(9);
    let t_imm_struct = TypeId(10);
    // 4-variant Value { Null, Text(String), Number(f64), Bool(bool) }
    let t_value = TypeId(11);
    // Option<Value> must pick SentinelNiche (NEVER NullNiche, because Value has TypeofTag::Null!)
    let t_opt_value = TypeId(12);
    // 3-variant ValueRc { Null, Text(Rc<str>), Number(f64) }
    let t_value_rc = TypeId(13);
    // Option<ValueRc> must also pick SentinelNiche!
    let t_opt_value_rc = TypeId(14);
    // 2-variant StrOrNum { Text(String), Number(f64) } (NO Null variant!)
    let t_str_or_num = TypeId(15);
    // Option<StrOrNum> CAN pick NullNiche because StrOrNum has no Null variant!
    let t_opt_str_or_num = TypeId(16);
    // ValueCopyMut { Null, Obj(MutStruct), Num(f64) } -> needs_clone == true
    let t_val_copy_mut = TypeId(17);
    // ValueCopyImm { Null, Obj(ImmStruct), Num(f64) } -> needs_clone == false (deeply immutable!)
    let t_val_copy_imm = TypeId(18);
    let t_mut_ref_mut_struct = TypeId(19);

    let f64_d = TypeDescriptor {
        id: t_f64,
        name: None,
        kind: TypeKind::Float(FloatWidth::F64),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_f64),
    };
    let bool_d = TypeDescriptor {
        id: t_bool,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: base_facts(t_bool),
    };
    let str_unsized_d = TypeDescriptor {
        id: t_str_unsized,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
        js: base_facts(t_str_unsized),
    };
    let mut raw_rc_str_js = base_facts(t_raw_rc_str);
    raw_rc_str_js.shape = JsShape::Pointer(PointerForm::FatSlice);
    let raw_rc_str_d = TypeDescriptor {
        id: t_raw_rc_str,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_str_unsized,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: raw_rc_str_js,
    };
    let mut rc_str_js = base_facts(t_rc_str);
    rc_str_js.is_indirect = true;
    rc_str_js.needs_clone = true;
    let rc_str_d = TypeDescriptor {
        id: t_rc_str,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 200,
            },
            args: vec![t_str_unsized],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_text,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_ptr),
                    ty: t_raw_rc_str,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(DropKind::Own),
        js: rc_str_js,
    };
    let mut string_js = base_facts(t_string);
    string_js.is_indirect = true;
    string_js.needs_clone = false;
    let string_d = TypeDescriptor {
        id: t_string,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 201,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_text,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_s),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    boundary_kind: StructBoundaryKind::String,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(DropKind::Own),
        js: string_js,
    };
    let mk_struct = |id: TypeId, hash: u64| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_s,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_s),
                            ty: t_u32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };
    let mk_enum = |id: TypeId, hash: u64, variants: Vec<(StrId, Option<TypeId>)>| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        let variants = IndexVec::from(
            variants
                .into_iter()
                .enumerate()
                .map(|(i, (name, field_ty))| VariantDescriptor {
                    name,
                    fields: match field_ty {
                        Some(ty) => IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty,
                            offset: 8,
                        }]),
                        None => IndexVec::new(),
                    },
                    logical_discr: i as i128,
                })
                .collect::<Vec<_>>(),
        );
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants,
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
            js,
        }
    };
    let mut mut_ref_d = ref_desc(t_mut_ref_mut_struct, t_mut_struct, PointerForm::Thin);
    mut_ref_d.kind = TypeKind::Reference {
        pointee: t_mut_struct,
        mutable: true,
    };

    for d in [
        unit_desc(t_unit),
        f64_d,
        bool_d,
        u32_desc(t_u32),
        str_unsized_d,
        raw_rc_str_d,
        rc_str_d,
        string_d,
        mk_struct(t_mut_struct, 210),
        mk_struct(t_imm_struct, 211),
        mk_enum(
            t_value,
            220,
            vec![
                (s_null, None),
                (s_text, Some(t_string)),
                (s_num, Some(t_f64)),
                (s_flag, Some(t_bool)),
            ],
        ),
        option_desc(t_opt_value, t_value, s_none, s_some, s_f0),
        mk_enum(
            t_value_rc,
            221,
            vec![
                (s_null, None),
                (s_text, Some(t_rc_str)),
                (s_num, Some(t_f64)),
            ],
        ),
        option_desc(t_opt_value_rc, t_value_rc, s_none, s_some, s_f0),
        mk_enum(
            t_str_or_num,
            222,
            vec![(s_text, Some(t_string)), (s_num, Some(t_f64))],
        ),
        option_desc(t_opt_str_or_num, t_str_or_num, s_none, s_some, s_f0),
        mk_enum(
            t_val_copy_mut,
            223,
            vec![
                (s_null, None),
                (s_text, Some(t_mut_struct)),
                (s_num, Some(t_f64)),
            ],
        ),
        mk_enum(
            t_val_copy_imm,
            224,
            vec![
                (s_null, None),
                (s_text, Some(t_imm_struct)),
                (s_num, Some(t_f64)),
            ],
        ),
        mut_ref_d,
    ] {
        interns.types.insert(d);
    }
    let shared = Arc::new(interns);

    // Mutate `t_mut_struct` through a `&mut MutStruct` so `t_mut_struct` keeps `needs_clone = true`
    // while `t_imm_struct` becomes deeply immutable (`needs_clone = false`).
    let f_name = JsName::new("driver_typeof".to_owned());
    let f_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 777,
        },
        instantiation: 0,
    };
    let args = vec![
        t_opt_value,
        t_opt_value_rc,
        t_opt_str_or_num,
        t_val_copy_mut,
        t_val_copy_imm,
        t_mut_ref_mut_struct,
    ];
    let mut locals = vec![Local {
        role: LocalRole::Return,
        ty: t_unit,
    }];
    for &ty in &args {
        locals.push(Local {
            role: LocalRole::Argument,
            ty,
        });
    }
    let f_body = Body::Function(FnBody {
        item: f_id,
        locals: IndexVec::from(locals),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(6),
                        projection: vec![mires_object::jir::semantic::Projection::Deref],
                        ty: t_mut_struct,
                    },
                    value: Rvalue::Use(Operand {
                        ty: t_mut_struct,
                        kind: OperandKind::Move(Place {
                            local: LocalId(6),
                            projection: vec![mires_object::jir::semantic::Projection::Deref],
                            ty: t_mut_struct,
                        }),
                    }),
                },
            }],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: args,
            result: t_unit,
            abi: AbiSignature::default(),
        },
    });
    let f_item = LinkItem {
        name: f_name.clone(),
        kind: ItemKind::Fn,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: "driver_typeof".to_owned(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: LinkJir::from_decoded(
            mires_object::jir::summary::ItemSummary::synthetic_available(
                f_name.clone(),
                Some(f_id),
            ),
            f_body,
            mires_object::jir::origin::OriginTable::empty(StrId(0)),
            shared,
        ),
    };
    let mut table = BTreeMap::new();
    table.insert(f_name.clone(), f_item);
    let reachable = vec![f_name.clone()];
    let opts = Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);
    let updated = &table[&f_name].jir.interns().unwrap().types;

    // 1. Value { Null, Text(String), Number(f64), Bool(bool) } -> TypeofUnion([Null, Object, Number, Boolean])
    let exp_value = TypeofUnionRepr::try_new(&[
        TypeofVariant::null(),
        TypeofVariant::payload(TypeofTag::Object, FieldIdx(0)).unwrap(),
        TypeofVariant::payload(TypeofTag::Number, FieldIdx(0)).unwrap(),
        TypeofVariant::payload(TypeofTag::Boolean, FieldIdx(0)).unwrap(),
    ])
    .unwrap();
    assert_eq!(
        plan.decisions.get(&t_value),
        Some(&SpecializedEnumRepr::TypeofUnion(exp_value))
    );
    assert!(!updated.is_indirect(t_value));
    assert!(!updated.needs_clone(t_value));

    // 2. Option<Value> MUST choose SentinelNiche (NEVER NullNiche!).
    assert!(
        matches!(
            plan.decisions.get(&t_opt_value),
            Some(SpecializedEnumRepr::SentinelNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
                some_field: FieldIdx(0),
            })
        ),
        "Option<TypeofUnion with Null> must pick SentinelNiche, got {:?}",
        plan.decisions.get(&t_opt_value)
    );
    assert!(plan.sentinel_none.is_some());

    // 3. ValueRc { Null, Text(Rc<str>), Number(f64) } -> TypeofUnion([Null, StringOrObject, Number])
    let exp_value_rc = TypeofUnionRepr::try_new(&[
        TypeofVariant::null(),
        TypeofVariant::payload(TypeofTag::StringOrObject, FieldIdx(0)).unwrap(),
        TypeofVariant::payload(TypeofTag::Number, FieldIdx(0)).unwrap(),
    ])
    .unwrap();
    assert_eq!(
        plan.decisions.get(&t_value_rc),
        Some(&SpecializedEnumRepr::TypeofUnion(exp_value_rc))
    );
    assert!(!updated.is_indirect(t_value_rc));
    assert!(!updated.needs_clone(t_value_rc));
    assert!(matches!(
        plan.decisions.get(&t_opt_value_rc),
        Some(SpecializedEnumRepr::SentinelNiche { .. })
    ));

    // 4. StrOrNum { Text(String), Number(f64) } -> TypeofUnion without Null; Option<StrOrNum> -> NullNiche!
    let exp_str_or_num = TypeofUnionRepr::try_new(&[
        TypeofVariant::payload(TypeofTag::Object, FieldIdx(0)).unwrap(),
        TypeofVariant::payload(TypeofTag::Number, FieldIdx(0)).unwrap(),
    ])
    .unwrap();
    assert_eq!(
        plan.decisions.get(&t_str_or_num),
        Some(&SpecializedEnumRepr::TypeofUnion(exp_str_or_num))
    );
    assert_eq!(
        plan.decisions.get(&t_opt_str_or_num),
        Some(&SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        }),
        "Option<TypeofUnion without Null> may use NullNiche"
    );

    // 5. Copy-struct Object variant propagates `needs_clone = true` when mutable, `false` when immutable.
    assert!(matches!(
        plan.decisions.get(&t_val_copy_mut),
        Some(SpecializedEnumRepr::TypeofUnion(_))
    ));
    assert!(!updated.is_indirect(t_val_copy_mut));
    assert!(
        updated.needs_clone(t_val_copy_mut),
        "TypeofUnion with mutable Copy struct Object variant must set needs_clone = true"
    );
    assert!(matches!(
        plan.decisions.get(&t_val_copy_imm),
        Some(SpecializedEnumRepr::TypeofUnion(_))
    ));
    assert!(!updated.is_indirect(t_val_copy_imm));
    assert!(
        !updated.needs_clone(t_val_copy_imm),
        "TypeofUnion with deeply-immutable Object variant should keep needs_clone = false"
    );
    assert_eq!(plan.typeof_union_count(), 5);
}

#[test]
fn typeof_union_fail_closed_negatives() {
    use mires_object::jir::types::{FloatWidth, HeapAllocator, StructCandidate};

    let mut interns = Interns::default();
    let s_a = interns.intern_str("A");
    let s_b = interns.intern_str("B");
    let s_c = interns.intern_str("C");
    let s_f0 = interns.intern_str("_0");
    let s_f1 = interns.intern_str("_1");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_tag = interns.intern_str("kind");
    let s_ptr = interns.intern_str("ptr");

    let t_unit = TypeId(1);
    let t_i32 = TypeId(2);
    let t_f64 = TypeId(3);
    let t_i64 = TypeId(4);
    let t_bool = TypeId(5);
    let t_str = TypeId(6);
    let t_ref_str = TypeId(7);
    let t_u32 = TypeId(8);
    let t_s1 = TypeId(9);
    let t_s2 = TypeId(10);
    let t_opt_s1 = TypeId(11);
    let t_never = TypeId(12);
    let t_raw_rc_str = TypeId(13);
    let t_rc_str = TypeId(14);
    let t_raw_rc_u32 = TypeId(15);
    let t_rc_u32 = TypeId(16);

    // Negative candidate enums:
    let t_two_nums = TypeId(20); // A(i32), B(f64) -> duplicate Number
    let t_two_objs = TypeId(21); // A(S1), B(S2) -> duplicate Object
    let t_two_units = TypeId(22); // A, B, C(f64) -> duplicate Null
    let t_str_and_obj = TypeId(23); // A(&str), B(S1) -> StringOrObject overlaps Object
    let t_rc_str_and_rc_u32 = TypeId(24); // A(Rc<str>), B(Rc<u32>) -> StringOrObject overlaps Object
    let t_multi_field = TypeId(25); // A, B(f64, i32) -> multi-field variant
    let t_nullable_opt = TypeId(26); // A, B(Option<S1>), C(f64) -> nullable Object payload
    let t_has_i64 = TypeId(27); // A, B(i64), C(bool) -> i64 is disallowed
    let t_repr_c = TypeId(28); // #[repr(C)] -> stays Tag
    let t_exported = TypeId(29); // exported -> stays Tag
    let t_vtable = TypeId(30); // VTABLE_CONCRETE -> falls back to IntTag
    let t_tag_key = TypeId(31); // explicit tag_key -> falls back to IntTag
    let t_uninhabited = TypeId(32); // A, B(!), C(f64) -> uninhabited variant

    let mut i32_js = base_facts(t_i32);
    i32_js.shape = JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    let i32_d = TypeDescriptor {
        id: t_i32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: i32_js,
    };
    let f64_d = TypeDescriptor {
        id: t_f64,
        name: None,
        kind: TypeKind::Float(FloatWidth::F64),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_f64),
    };
    let mut i64_js = base_facts(t_i64);
    i64_js.shape = JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W64,
    });
    let i64_d = TypeDescriptor {
        id: t_i64,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W64,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: i64_js,
    };
    let bool_d = TypeDescriptor {
        id: t_bool,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: base_facts(t_bool),
    };
    let str_d = TypeDescriptor {
        id: t_str,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
        js: base_facts(t_str),
    };
    let ref_str_d = ref_desc(t_ref_str, t_str, PointerForm::Str);
    let never_d = TypeDescriptor {
        id: t_never,
        name: None,
        kind: TypeKind::Never,
        layout: LayoutFacts::zst(),
        js: base_facts(t_never),
    };
    let mk_struct = |id: TypeId, hash: u64| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_a,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: t_u32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };
    let mk_raw = |id: TypeId, pointee: TypeId, form: PointerForm, size: u64| {
        let mut js = base_facts(id);
        js.shape = JsShape::Pointer(form);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };
    let mk_rc = |id: TypeId, hash: u64, payload: TypeId, raw: TypeId, size: u64| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: vec![payload],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_b,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_ptr),
                        ty: raw,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(DropKind::Own),
            js,
        }
    };
    let mk_enum = |id: TypeId,
                   hash: u64,
                   abi: NominalAbi,
                   tag_key: Option<StrId>,
                   variants: Vec<(StrId, Vec<TypeId>)>| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        let variants = IndexVec::from(
            variants
                .into_iter()
                .enumerate()
                .map(|(i, (name, field_tys))| VariantDescriptor {
                    name,
                    fields: IndexVec::from(
                        field_tys
                            .into_iter()
                            .enumerate()
                            .map(|(fi, ty)| FieldDescriptor {
                                key: FieldKey::Name(if fi == 0 { s_f0 } else { s_f1 }),
                                ty,
                                offset: 8 + (fi as u64) * 8,
                            })
                            .collect::<Vec<_>>(),
                    ),
                    logical_discr: i as i128,
                })
                .collect::<Vec<_>>(),
        );
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants,
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
            js,
        }
    };

    for d in [
        unit_desc(t_unit),
        i32_d,
        f64_d,
        i64_d,
        bool_d,
        str_d,
        ref_str_d,
        u32_desc(t_u32),
        mk_struct(t_s1, 301),
        mk_struct(t_s2, 302),
        option_desc(t_opt_s1, t_s1, s_none, s_some, s_f0),
        never_d,
        mk_raw(t_raw_rc_str, t_str, PointerForm::FatSlice, 8),
        mk_rc(t_rc_str, 303, t_str, t_raw_rc_str, 8),
        mk_raw(t_raw_rc_u32, t_u32, PointerForm::Thin, 4),
        mk_rc(t_rc_u32, 304, t_u32, t_raw_rc_u32, 4),
        mk_enum(
            t_two_nums,
            310,
            NominalAbi::Rust,
            None,
            vec![(s_a, vec![t_i32]), (s_b, vec![t_f64])],
        ),
        mk_enum(
            t_two_objs,
            311,
            NominalAbi::Rust,
            None,
            vec![(s_a, vec![t_s1]), (s_b, vec![t_s2])],
        ),
        mk_enum(
            t_two_units,
            312,
            NominalAbi::Rust,
            None,
            vec![(s_a, vec![]), (s_b, vec![]), (s_c, vec![t_f64])],
        ),
        mk_enum(
            t_str_and_obj,
            313,
            NominalAbi::Rust,
            None,
            vec![(s_a, vec![t_ref_str]), (s_b, vec![t_s1])],
        ),
        mk_enum(
            t_rc_str_and_rc_u32,
            314,
            NominalAbi::Rust,
            None,
            vec![(s_a, vec![t_rc_str]), (s_b, vec![t_rc_u32])],
        ),
        mk_enum(
            t_multi_field,
            315,
            NominalAbi::Rust,
            None,
            vec![(s_a, vec![]), (s_b, vec![t_f64, t_i32])],
        ),
        mk_enum(
            t_nullable_opt,
            316,
            NominalAbi::Rust,
            None,
            vec![(s_a, vec![]), (s_b, vec![t_opt_s1]), (s_c, vec![t_f64])],
        ),
        mk_enum(
            t_has_i64,
            317,
            NominalAbi::Rust,
            None,
            vec![(s_a, vec![]), (s_b, vec![t_i64]), (s_c, vec![t_bool])],
        ),
        mk_enum(
            t_repr_c,
            318,
            NominalAbi::C,
            None,
            vec![(s_a, vec![]), (s_b, vec![t_f64]), (s_c, vec![t_bool])],
        ),
        mk_enum(
            t_exported,
            319,
            NominalAbi::Rust,
            None,
            vec![(s_a, vec![]), (s_b, vec![t_f64]), (s_c, vec![t_bool])],
        ),
        mk_enum(
            t_vtable,
            320,
            NominalAbi::Rust,
            None,
            vec![(s_a, vec![]), (s_b, vec![t_f64]), (s_c, vec![t_bool])],
        ),
        mk_enum(
            t_tag_key,
            321,
            NominalAbi::Rust,
            Some(s_tag),
            vec![(s_a, vec![]), (s_b, vec![t_f64]), (s_c, vec![t_bool])],
        ),
        mk_enum(
            t_uninhabited,
            322,
            NominalAbi::Rust,
            None,
            vec![(s_a, vec![]), (s_b, vec![t_never]), (s_c, vec![t_f64])],
        ),
    ] {
        interns.types.insert(d);
    }
    let shared = Arc::new(interns);

    let f_int = JsName::new("neg_int".to_owned());
    let f_exp = JsName::new("neg_exp".to_owned());
    let v_name = JsName::new("vtable_neg".to_owned());

    let mut table = BTreeMap::new();
    table.insert(
        f_int.clone(),
        custom_item(
            "neg_int",
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 888,
                },
                instantiation: 0,
            },
            BodySemantic::Ordinary,
            shared.clone(),
            vec![
                t_two_nums,
                t_two_objs,
                t_two_units,
                t_str_and_obj,
                t_rc_str_and_rc_u32,
                t_multi_field,
                t_nullable_opt,
                t_has_i64,
                t_repr_c,
                t_vtable,
                t_tag_key,
                t_uninhabited,
            ],
            t_unit,
            vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }],
        ),
    );
    table.insert(
        f_exp.clone(),
        dummy_item("neg_exp", shared.clone(), t_exported, true),
    );
    let vtable_body = Body::Vtable(mires_object::jir::semantic::VtableBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 999,
            },
            instantiation: 0,
        },
        concrete: t_vtable,
        trait_ref: None,
        drop_in_place: None,
        size: 24,
        align: std::num::NonZeroU64::new(8).unwrap(),
        methods: Vec::new(),
    });
    let vtable_item = LinkItem {
        name: v_name.clone(),
        kind: ItemKind::Vtable,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: "vtable_neg".to_owned(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: LinkJir::from_decoded(
            mires_object::jir::summary::ItemSummary::synthetic_available(
                v_name.clone(),
                Some(vtable_body.item()),
            ),
            vtable_body,
            mires_object::jir::origin::OriginTable::empty(StrId(0)),
            shared,
        ),
    };
    table.insert(v_name.clone(), vtable_item);

    let reachable = vec![f_int, f_exp, v_name];
    let opts = Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);

    assert_eq!(
        plan.typeof_union_count(),
        0,
        "none of the negative fixtures may qualify as TypeofUnion: {:?}",
        plan.decisions
    );
    for ty in [
        t_two_nums,
        t_two_objs,
        t_two_units,
        t_str_and_obj,
        t_rc_str_and_rc_u32,
        t_multi_field,
        t_nullable_opt,
        t_has_i64,
        t_vtable,
        t_tag_key,
        t_uninhabited,
    ] {
        assert!(
            !matches!(
                plan.decisions.get(&ty),
                Some(SpecializedEnumRepr::TypeofUnion(_))
            ),
            "type {ty:?} must fail closed (not TypeofUnion), got {:?}",
            plan.decisions.get(&ty)
        );
    }
    assert!(
        !plan.decisions.contains_key(&t_repr_c),
        "#[repr(C)] enum must stay WireEnumRepr::Tag"
    );
    assert!(
        !plan.decisions.contains_key(&t_exported),
        "exported enum must stay WireEnumRepr::Tag"
    );
}

#[test]
fn zero_niche_u32_selection_nesting_and_fail_closed_negatives() {
    use mires_object::jir::types::Niche;

    let mut interns = Interns::default();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_nz = interns.intern_str("NonZeroU32");
    let s_node_id = interns.intern_str("NodeId");
    let s_nz_i32 = interns.intern_str("NonZeroI32");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_i32 = TypeId(3);
    let t_char = TypeId(4);
    let t_pat_u32 = TypeId(5);
    let t_nz_u32 = TypeId(6);
    let t_node_id = TypeId(7);
    let t_opt_nz_u32 = TypeId(8);
    let t_opt_node_id = TypeId(9);
    let t_opt_opt_node_id = TypeId(10);
    let t_rev_opt_nz = TypeId(11);
    let t_opt_u32 = TypeId(12);
    let t_opt_nonmax_u32 = TypeId(13);
    let t_nz_i32 = TypeId(14);
    let t_opt_nz_i32 = TypeId(15);
    let t_opt_char = TypeId(16);
    let t_opt_exported = TypeId(17);
    let t_opt_repr_c = TypeId(18);
    let t_opt_host = TypeId(19);
    let t_exp_nz_u32 = TypeId(20);

    let mut i32_js = base_facts(t_i32);
    i32_js.shape = JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    let i32_d = TypeDescriptor {
        id: t_i32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: i32_js,
    };
    let char_d = TypeDescriptor {
        id: t_char,
        name: None,
        kind: TypeKind::Char,
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_char),
    };
    let mut pat_u32_js = base_facts(t_pat_u32);
    pat_u32_js.peeled = t_u32;
    pat_u32_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    let pat_u32_d = TypeDescriptor {
        id: t_pat_u32,
        name: None,
        kind: TypeKind::Pattern(t_u32),
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: pat_u32_js,
    };
    let mut nz_u32_js = base_facts(t_nz_u32);
    nz_u32_js.peeled = t_u32;
    nz_u32_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_pat_u32,
    });
    nz_u32_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    let nz_u32_d = TypeDescriptor {
        id: t_nz_u32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1001,
            },
            args: vec![t_u32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nz,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: t_pat_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: nz_u32_js,
    };
    // Plain Rust 1-field newtype `struct NodeId(NonZeroU32)` (erased by `select_newtype_erasures`)
    let mut node_id_js = base_facts(t_node_id);
    node_id_js.is_indirect = true;
    node_id_js.needs_clone = true;
    let node_id_d = TypeDescriptor {
        id: t_node_id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1002,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node_id,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: t_nz_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: node_id_js,
    };
    let mut nz_i32_js = base_facts(t_nz_i32);
    nz_i32_js.peeled = t_i32;
    nz_i32_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_i32,
    });
    nz_i32_js.shape = JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    let nz_i32_d = TypeDescriptor {
        id: t_nz_i32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1003,
            },
            args: vec![t_i32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nz_i32,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: t_i32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: nz_i32_js,
    };

    let mk_niche_opt = |id: TypeId,
                        hash: u64,
                        payload_ty: TypeId,
                        niche_start: u128,
                        reversed: bool,
                        abi: NominalAbi,
                        boundary: PinnedBoundary| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        let some_v = if reversed {
            VariantIdx(0)
        } else {
            VariantIdx(1)
        };
        let variants = if reversed {
            vec![
                VariantDescriptor {
                    name: s_some,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: payload_ty,
                        offset: 0,
                    }]),
                    logical_discr: 0,
                },
                VariantDescriptor {
                    name: s_none,
                    fields: IndexVec::new(),
                    logical_discr: 1,
                },
            ]
        } else {
            vec![
                VariantDescriptor {
                    name: s_none,
                    fields: IndexVec::new(),
                    logical_discr: 0,
                },
                VariantDescriptor {
                    name: s_some,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: payload_ty,
                        offset: 0,
                    }]),
                    logical_discr: 1,
                },
            ]
        };
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: vec![payload_ty],
                abi,
                boundary,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(variants),
                    tag_layout: EnumTagLayout::Niche(Niche {
                        untagged_variant: some_v,
                        niche_field: vec![FieldIdx(0), FieldIdx(0)],
                        niche_start,
                        valid_range: (0, u128::from(u32::MAX)),
                    }),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };

    let mut exp_nz_u32_js = base_facts(t_exp_nz_u32);
    exp_nz_u32_js.peeled = t_u32;
    exp_nz_u32_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_pat_u32,
    });
    exp_nz_u32_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    let exp_nz_u32_d = TypeDescriptor {
        id: t_exp_nz_u32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1004,
            },
            args: vec![t_u32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nz,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: t_pat_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: exp_nz_u32_js,
    };

    for d in [
        unit_desc(t_unit),
        u32_desc(t_u32),
        i32_d,
        char_d,
        pat_u32_d,
        nz_u32_d,
        exp_nz_u32_d,
        node_id_d,
        nz_i32_d,
        mk_niche_opt(
            t_opt_nz_u32,
            1010,
            t_nz_u32,
            0,
            false,
            NominalAbi::Rust,
            PinnedBoundary::None,
        ),
        mk_niche_opt(
            t_opt_node_id,
            1011,
            t_node_id,
            0,
            false,
            NominalAbi::Rust,
            PinnedBoundary::None,
        ),
        option_desc(t_opt_opt_node_id, t_opt_node_id, s_none, s_some, s_f0),
        mk_niche_opt(
            t_rev_opt_nz,
            1012,
            t_nz_u32,
            0,
            true,
            NominalAbi::Rust,
            PinnedBoundary::None,
        ),
        option_desc(t_opt_u32, t_u32, s_none, s_some, s_f0),
        mk_niche_opt(
            t_opt_nonmax_u32,
            1013,
            t_u32,
            u128::from(u32::MAX),
            false,
            NominalAbi::Rust,
            PinnedBoundary::None,
        ),
        mk_niche_opt(
            t_opt_nz_i32,
            1014,
            t_nz_i32,
            0,
            false,
            NominalAbi::Rust,
            PinnedBoundary::None,
        ),
        mk_niche_opt(
            t_opt_char,
            1015,
            t_char,
            0,
            false,
            NominalAbi::Rust,
            PinnedBoundary::None,
        ),
        mk_niche_opt(
            t_opt_exported,
            1016,
            t_exp_nz_u32,
            0,
            false,
            NominalAbi::Rust,
            PinnedBoundary::None,
        ),
        mk_niche_opt(
            t_opt_repr_c,
            1017,
            t_nz_u32,
            0,
            false,
            NominalAbi::C,
            PinnedBoundary::None,
        ),
        mk_niche_opt(
            t_opt_host,
            1018,
            t_nz_u32,
            0,
            false,
            NominalAbi::Rust,
            PinnedBoundary::Host,
        ),
    ] {
        interns.types.insert(d);
    }
    let shared = Arc::new(interns);
    let f_int = JsName::new("zn_int".to_owned());
    let f_exp = JsName::new("zn_exp".to_owned());
    let mut table = BTreeMap::new();
    table.insert(
        f_int.clone(),
        custom_item(
            "zn_int",
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1090,
                },
                instantiation: 0,
            },
            BodySemantic::Ordinary,
            shared.clone(),
            vec![
                t_opt_nz_u32,
                t_opt_node_id,
                t_opt_opt_node_id,
                t_rev_opt_nz,
                t_opt_u32,
                t_opt_nonmax_u32,
                t_opt_nz_i32,
                t_opt_char,
                t_opt_repr_c,
                t_opt_host,
            ],
            t_unit,
            vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }],
        ),
    );
    table.insert(
        f_exp.clone(),
        dummy_item("zn_exp", shared, t_opt_exported, true),
    );

    let reachable = vec![f_int.clone(), f_exp];
    let opts = Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);

    assert_eq!(plan.zero_niche_u32_count(), 3);
    assert_eq!(
        plan.decisions.get(&t_opt_nz_u32),
        Some(&SpecializedEnumRepr::ZeroNicheU32 {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(0),
        })
    );
    assert_eq!(
        plan.decisions.get(&t_opt_node_id),
        Some(&SpecializedEnumRepr::ZeroNicheU32 {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(0),
        })
    );
    assert_eq!(
        plan.decisions.get(&t_rev_opt_nz),
        Some(&SpecializedEnumRepr::ZeroNicheU32 {
            none_variant: VariantIdx(1),
            some_variant: VariantIdx(0),
            some_field: FieldIdx(0),
        })
    );
    // Outer `Option<Option<NodeId>>` uses `NullNiche` cleanly because inner `ZeroNicheU32` is
    // always a JS `number` (`0` or `1..=u32::MAX`), never `null`!
    assert_eq!(
        plan.decisions.get(&t_opt_opt_node_id),
        Some(&SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        })
    );

    // Check applied JS facts (`is_indirect = false`, `needs_clone = false`).
    let applied = &table[&f_int].jir.interns().unwrap().types;
    for ty in [t_opt_nz_u32, t_opt_node_id, t_rev_opt_nz] {
        assert!(!applied.is_indirect(ty));
        assert!(!applied.needs_clone(ty));
    }

    // Fail-closed negatives:
    assert!(matches!(
        plan.decisions.get(&t_opt_u32),
        Some(SpecializedEnumRepr::NullNiche { .. })
    ));
    assert!(matches!(
        plan.decisions.get(&t_opt_nonmax_u32),
        Some(SpecializedEnumRepr::NullNiche { .. })
    ));
    assert!(matches!(
        plan.decisions.get(&t_opt_nz_i32),
        Some(SpecializedEnumRepr::NullNiche { .. })
    ));
    assert!(matches!(
        plan.decisions.get(&t_opt_char),
        Some(SpecializedEnumRepr::NullNiche { .. })
    ));
    assert!(!plan.decisions.contains_key(&t_opt_exported));
    assert!(!plan.decisions.contains_key(&t_opt_repr_c));
    assert!(!plan.decisions.contains_key(&t_opt_host));
}

#[test]
fn tagged_int_positive_selection_and_fail_closed_negatives() {
    use mires_object::jir::semantic::{CastKind, Local, LocalRole, Projection};
    use mires_object::jir::types::{
        FloatWidth, TaggedIntPayloadKind, TaggedIntRepr, TaggedIntVariant,
    };

    let mut interns = Interns::default();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_v0 = interns.intern_str("V0");
    let s_v1 = interns.intern_str("V1");
    let s_f0 = interns.intern_str("_0");
    let s_node_id = interns.intern_str("NodeId");
    let s_bad_id = interns.intern_str("BadId");
    let s_outer_id = interns.intern_str("OuterId");
    let s_unsafe_cell = interns.intern_str("UnsafeCell");

    let t_unit = TypeId(1);
    let t_bool = TypeId(2);
    let t_u8 = TypeId(3);
    let t_i8 = TypeId(4);
    let t_i16 = TypeId(5);
    let t_char = TypeId(6);
    let t_u32 = TypeId(7);
    let t_i32 = TypeId(8);
    let t_u64 = TypeId(9);
    let t_f64 = TypeId(10);
    let t_node_id = TypeId(11);
    let t_ref_node_id = TypeId(12);
    let t_bad_id = TypeId(13);
    let t_ref_bad_id = TypeId(14);
    let t_ptr_bad_id = TypeId(15);
    let t_outer_id = TypeId(16);
    let t_ref_outer_id = TypeId(17);
    let t_clike = TypeId(18);
    // Positives:
    let t_source = TypeId(20);
    let t_opt_source = TypeId(21);
    let t_small_mixed = TypeId(22);
    let t_sixteen = TypeId(23);
    let t_local_borrow_ok = TypeId(24);
    let t_ref_u32 = TypeId(25);
    let t_eq_borrow_ok = TypeId(26);
    let t_ref_eq_borrow = TypeId(27);
    // Negatives:
    let t_mut_borrow_bad = TypeId(30);
    let t_mut_ref_u32 = TypeId(31);
    let t_raw_ptr_bad = TypeId(32);
    let t_raw_ptr_enum = TypeId(33);
    let t_addr_obs_bad = TypeId(34);
    let t_field_edge_bad = TypeId(35);
    let t_bad_u64 = TypeId(36);
    let t_bad_f64 = TypeId(37);
    let t_bad_drop = TypeId(38);
    let t_bad_unsafe_cell = TypeId(39);
    let t_bad_repr_c = TypeId(40);
    let t_bad_static = TypeId(41);
    let t_bad_transmute = TypeId(42);
    let t_bad_vtable = TypeId(43);
    let t_bad_exported = TypeId(44);
    let t_bad_seventeen = TypeId(45);

    let mk_int = |id: TypeId, signed: bool, width: IntWidth| {
        let mut js = base_facts(id);
        js.shape = JsShape::Int(IntFacts { signed, width });
        let bytes = u64::from(width.bytes());
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(bytes, std::num::NonZeroU64::new(bytes).unwrap()),
            js,
        }
    };
    let mk_newtype = |id: TypeId, hash: u64, name: StrId, inner: TypeId| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: inner,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };
    let mk_ref = |id: TypeId, pointee: TypeId, mutable: bool| {
        let mut js = base_facts(id);
        js.shape = JsShape::Pointer(PointerForm::Slot);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };
    let mk_raw_ptr = |id: TypeId, pointee: TypeId| {
        let mut js = base_facts(id);
        js.shape = JsShape::Pointer(PointerForm::Slot);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };
    let mk_enum =
        |id: TypeId, hash: u64, abi: NominalAbi, drop: DropKind, payloads: Vec<Option<TypeId>>| {
            let mut js = base_facts(id);
            js.is_indirect = true;
            js.needs_clone = true;
            js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            let variants: Vec<VariantDescriptor> = payloads
                .into_iter()
                .enumerate()
                .map(|(i, p)| VariantDescriptor {
                    name: if i == 0 { s_v0 } else { s_v1 },
                    fields: match p {
                        None => IndexVec::new(),
                        Some(ty) => IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty,
                            offset: 4,
                        }]),
                    },
                    logical_discr: i as i128,
                })
                .collect();
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(variants),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap())
                    .with_drop(drop),
                js,
            }
        };

    let mut clike_js = base_facts(t_clike);
    clike_js.shape = JsShape::Enum(WireEnumRepr::Number {
        width: IntWidth::W8,
        signed: false,
    });
    let clike_d = TypeDescriptor {
        id: t_clike,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 2009,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_v0,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_v1,
                        fields: IndexVec::new(),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: clike_js,
    };

    let mut uc_js = base_facts(t_bad_unsafe_cell);
    uc_js.is_indirect = true;
    uc_js.needs_clone = true;
    uc_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    let uc_d = TypeDescriptor {
        id: t_bad_unsafe_cell,
        name: Some(s_unsafe_cell),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 2039,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_v0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_v1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 4,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: uc_js,
    };

    let mut sixteen_variants = vec![None; 16];
    sixteen_variants[1] = Some(t_u8);
    sixteen_variants[15] = Some(t_i32);
    let mut seventeen_variants = vec![None; 17];
    seventeen_variants[1] = Some(t_u8);

    for d in [
        unit_desc(t_unit),
        TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: base_facts(t_bool),
        },
        mk_int(t_u8, false, IntWidth::W8),
        mk_int(t_i8, true, IntWidth::W8),
        mk_int(t_i16, true, IntWidth::W16),
        TypeDescriptor {
            id: t_char,
            name: None,
            kind: TypeKind::Char,
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_char),
        },
        mk_int(t_u32, false, IntWidth::W32),
        mk_int(t_i32, true, IntWidth::W32),
        mk_int(t_u64, false, IntWidth::W64),
        TypeDescriptor {
            id: t_f64,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: base_facts(t_f64),
        },
        mk_newtype(t_node_id, 2001, s_node_id, t_u32),
        mk_ref(t_ref_node_id, t_node_id, false),
        mk_newtype(t_bad_id, 2002, s_bad_id, t_u32),
        mk_ref(t_ref_bad_id, t_bad_id, false),
        mk_raw_ptr(t_ptr_bad_id, t_bad_id),
        mk_newtype(t_outer_id, 2003, s_outer_id, t_bad_id),
        mk_ref(t_ref_outer_id, t_outer_id, false),
        clike_d,
        mk_enum(
            t_source,
            2020,
            NominalAbi::Rust,
            DropKind::None,
            vec![Some(t_node_id), Some(t_node_id)],
        ),
        option_desc(t_opt_source, t_source, s_none, s_some, s_f0),
        mk_enum(
            t_small_mixed,
            2022,
            NominalAbi::Rust,
            DropKind::None,
            vec![
                None,
                Some(t_bool),
                Some(t_u8),
                Some(t_i8),
                Some(t_i16),
                Some(t_char),
                Some(t_clike),
            ],
        ),
        mk_enum(
            t_sixteen,
            2023,
            NominalAbi::Rust,
            DropKind::None,
            sixteen_variants,
        ),
        mk_enum(
            t_local_borrow_ok,
            2024,
            NominalAbi::Rust,
            DropKind::None,
            vec![Some(t_u32), Some(t_u32)],
        ),
        mk_ref(t_ref_u32, t_u32, false),
        mk_enum(
            t_eq_borrow_ok,
            2026,
            NominalAbi::Rust,
            DropKind::None,
            vec![Some(t_node_id), Some(t_node_id)],
        ),
        mk_ref(t_ref_eq_borrow, t_eq_borrow_ok, false),
        mk_enum(
            t_mut_borrow_bad,
            2030,
            NominalAbi::Rust,
            DropKind::None,
            vec![Some(t_u32), Some(t_u32)],
        ),
        mk_ref(t_mut_ref_u32, t_u32, true),
        mk_enum(
            t_raw_ptr_bad,
            2032,
            NominalAbi::Rust,
            DropKind::None,
            vec![Some(t_u32), Some(t_u32)],
        ),
        mk_raw_ptr(t_raw_ptr_enum, t_raw_ptr_bad),
        mk_enum(
            t_addr_obs_bad,
            2034,
            NominalAbi::Rust,
            DropKind::None,
            vec![Some(t_bad_id), Some(t_bad_id)],
        ),
        mk_enum(
            t_field_edge_bad,
            2035,
            NominalAbi::Rust,
            DropKind::None,
            vec![Some(t_outer_id), Some(t_outer_id)],
        ),
        mk_enum(
            t_bad_u64,
            2036,
            NominalAbi::Rust,
            DropKind::None,
            vec![Some(t_u64), Some(t_u32)],
        ),
        mk_enum(
            t_bad_f64,
            2037,
            NominalAbi::Rust,
            DropKind::None,
            vec![Some(t_f64), Some(t_u32)],
        ),
        mk_enum(
            t_bad_drop,
            2038,
            NominalAbi::Rust,
            DropKind::Own,
            vec![Some(t_u32), Some(t_u32)],
        ),
        uc_d,
        mk_enum(
            t_bad_repr_c,
            2040,
            NominalAbi::C,
            DropKind::None,
            vec![Some(t_u32), Some(t_u32)],
        ),
        mk_enum(
            t_bad_static,
            2041,
            NominalAbi::Rust,
            DropKind::None,
            vec![Some(t_u32), Some(t_u32)],
        ),
        mk_enum(
            t_bad_transmute,
            2042,
            NominalAbi::Rust,
            DropKind::None,
            vec![Some(t_u32), Some(t_u32)],
        ),
        mk_enum(
            t_bad_vtable,
            2043,
            NominalAbi::Rust,
            DropKind::None,
            vec![Some(t_u32), Some(t_u32)],
        ),
        mk_enum(
            t_bad_exported,
            2044,
            NominalAbi::Rust,
            DropKind::None,
            vec![Some(t_u32), Some(t_u32)],
        ),
        mk_enum(
            t_bad_seventeen,
            2045,
            NominalAbi::Rust,
            DropKind::None,
            seventeen_variants,
        ),
    ] {
        interns.types.insert(d);
    }

    let s_eq_helper = interns.intern_str("node_id_eq");
    let eq_helper_id = ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 2900,
        },
        instantiation: 0,
    };
    let s_use_ref_bad = interns.intern_str("use_ref_bad");
    let use_ref_bad_id = ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 2901,
        },
        instantiation: 0,
    };
    let s_use_ref_outer = interns.intern_str("use_ref_outer");
    let use_ref_outer_id = ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 2902,
        },
        instantiation: 0,
    };
    let shared = Arc::new(interns);

    // Helper `node_id_eq(&NodeId, &NodeId) -> u32`: reads value only, NEVER observes pointer addr.
    let f_eq_helper = JsName::new("node_id_eq".to_owned());
    let f_use_ref_bad = JsName::new("use_ref_bad".to_owned());
    let f_use_ref_outer = JsName::new("use_ref_outer".to_owned());
    let f_driver = JsName::new("ti_driver".to_owned());
    let f_exp = JsName::new("ti_exp".to_owned());
    let s_item = JsName::new("ti_static".to_owned());
    let v_item = JsName::new("ti_vtable".to_owned());

    let mut table = BTreeMap::new();
    table.insert(
        f_eq_helper.clone(),
        custom_item(
            "node_id_eq",
            eq_helper_id,
            BodySemantic::Ordinary,
            shared.clone(),
            vec![t_ref_node_id],
            t_u32,
            vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: t_u32,
                        },
                        value: Rvalue::Use(Operand {
                            ty: t_u32,
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: vec![
                                    Projection::Deref,
                                    Projection::Field {
                                        field: FieldIdx(0),
                                        ty: t_u32,
                                    },
                                ],
                                ty: t_u32,
                            }),
                        }),
                    },
                }],
                terminator: Terminator::Return,
            }],
        ),
    );
    // `use_ref_bad(&BadId)` casts `&BadId -> *const BadId` -> marks `REF_ADDR_OBSERVED(BadId)`!
    let bad_body = Body::Function(FnBody {
        item: use_ref_bad_id,
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: t_unit,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_ref_bad_id,
            },
            Local {
                role: LocalRole::Temporary,
                ty: t_ptr_bad_id,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(2),
                        projection: Vec::new(),
                        ty: t_ptr_bad_id,
                    },
                    value: Rvalue::Cast {
                        kind: CastKind::PointerCoercion,
                        value: Operand {
                            ty: t_ref_bad_id,
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: t_ref_bad_id,
                            }),
                        },
                        result: t_ptr_bad_id,
                    },
                },
            }],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![t_ref_bad_id],
            result: t_unit,
            abi: AbiSignature::default(),
        },
    });
    table.insert(
        f_use_ref_bad.clone(),
        LinkItem {
            name: f_use_ref_bad.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "use_ref_bad".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(
                    f_use_ref_bad.clone(),
                    Some(use_ref_bad_id),
                ),
                bad_body,
                mires_object::jir::origin::OriginTable::empty(StrId(0)),
                shared.clone(),
            ),
        },
    );
    // `use_ref_outer(&OuterId)` reborrows `&((*_1).0)` (`&BadId`) -> adds `ref_field_edge(OuterId, BadId)`.
    let outer_body = Body::Function(FnBody {
        item: use_ref_outer_id,
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: t_unit,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_ref_outer_id,
            },
            Local {
                role: LocalRole::Temporary,
                ty: t_ref_bad_id,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(2),
                        projection: Vec::new(),
                        ty: t_ref_bad_id,
                    },
                    value: Rvalue::Reference {
                        place: Place {
                            local: LocalId(1),
                            projection: vec![
                                Projection::Deref,
                                Projection::Field {
                                    field: FieldIdx(0),
                                    ty: t_bad_id,
                                },
                            ],
                            ty: t_bad_id,
                        },
                        kind: BorrowKind::Shared,
                    },
                },
            }],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![t_ref_outer_id],
            result: t_unit,
            abi: AbiSignature::default(),
        },
    });
    table.insert(
        f_use_ref_outer.clone(),
        LinkItem {
            name: f_use_ref_outer.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "use_ref_outer".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(
                    f_use_ref_outer.clone(),
                    Some(use_ref_outer_id),
                ),
                outer_body,
                mires_object::jir::origin::OriginTable::empty(StrId(0)),
                shared.clone(),
            ),
        },
    );

    // Driver exercises ALL positive & negative MIR patterns in one reachable function:
    let driver_id = ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 2903,
        },
        instantiation: 0,
    };
    let driver_args = vec![
        t_opt_source,
        t_small_mixed,
        t_sixteen,
        t_local_borrow_ok, // LocalId(4)
        t_ref_eq_borrow,   // LocalId(5)
        t_mut_borrow_bad,  // LocalId(6)
        t_raw_ptr_bad,     // LocalId(7)
        t_addr_obs_bad,    // LocalId(8)
        t_field_edge_bad,  // LocalId(9)
        t_bad_u64,         // LocalId(10)
        t_bad_f64,         // LocalId(11)
        t_bad_drop,        // LocalId(12)
        t_bad_unsafe_cell, // LocalId(13)
        t_bad_repr_c,      // LocalId(14)
        t_bad_transmute,   // LocalId(15)
        t_bad_seventeen,   // LocalId(16)
    ];
    let mut driver_locals = vec![Local {
        role: LocalRole::Return,
        ty: t_unit,
    }];
    for &arg in &driver_args {
        driver_locals.push(Local {
            role: LocalRole::Argument,
            ty: arg,
        });
    }
    // Temps:
    // 17: &u32 (pure local deref on t_local_borrow_ok)
    // 18: u32 (copy *17)
    // 19: &NodeId (passed to node_id_eq on t_eq_borrow_ok)
    // 20: &mut u32 (mut payload borrow on t_mut_borrow_bad)
    // 21: *const RawPtrBad (raw ptr on t_raw_ptr_bad)
    // 22: &BadId (passed to use_ref_bad on t_addr_obs_bad)
    // 23: &OuterId (passed to use_ref_outer on t_field_edge_bad)
    // 24: u64 (transmute target for t_bad_transmute)
    // 25: u32 (call result)
    for ty in [
        t_ref_u32,
        t_u32,
        t_ref_node_id,
        t_mut_ref_u32,
        t_raw_ptr_enum,
        t_ref_bad_id,
        t_ref_outer_id,
        t_u64,
        t_u32,
    ] {
        driver_locals.push(Local {
            role: LocalRole::Temporary,
            ty,
        });
    }
    let driver_body = Body::Function(FnBody {
        item: driver_id,
        locals: IndexVec::from(driver_locals),
        blocks: IndexVec::from(vec![
            BasicBlock {
                cleanup: false,
                statements: vec![
                    // 1. Pure local shared payload borrow on `t_local_borrow_ok`: MUST ALLOW!
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(17),
                                projection: Vec::new(),
                                ty: t_ref_u32,
                            },
                            value: Rvalue::Reference {
                                place: Place {
                                    local: LocalId(4),
                                    projection: vec![
                                        Projection::Downcast {
                                            variant: VariantIdx(0),
                                        },
                                        Projection::Field {
                                            field: FieldIdx(0),
                                            ty: t_u32,
                                        },
                                    ],
                                    ty: t_u32,
                                },
                                kind: BorrowKind::Shared,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(18),
                                projection: Vec::new(),
                                ty: t_u32,
                            },
                            value: Rvalue::Use(Operand {
                                ty: t_u32,
                                kind: OperandKind::Copy(Place {
                                    local: LocalId(17),
                                    projection: vec![Projection::Deref],
                                    ty: t_u32,
                                }),
                            }),
                        },
                    },
                    // 2. Non-local shared payload borrow on `t_eq_borrow_ok` passed to `node_id_eq`
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(19),
                                projection: Vec::new(),
                                ty: t_ref_node_id,
                            },
                            value: Rvalue::Reference {
                                place: Place {
                                    local: LocalId(5),
                                    projection: vec![
                                        Projection::Deref,
                                        Projection::Downcast {
                                            variant: VariantIdx(0),
                                        },
                                        Projection::Field {
                                            field: FieldIdx(0),
                                            ty: t_node_id,
                                        },
                                    ],
                                    ty: t_node_id,
                                },
                                kind: BorrowKind::Shared,
                            },
                        },
                    },
                    // 3. Mutable payload borrow on `t_mut_borrow_bad`: MUST DISQUALIFY!
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(20),
                                projection: Vec::new(),
                                ty: t_mut_ref_u32,
                            },
                            value: Rvalue::Reference {
                                place: Place {
                                    local: LocalId(6),
                                    projection: vec![
                                        Projection::Downcast {
                                            variant: VariantIdx(0),
                                        },
                                        Projection::Field {
                                            field: FieldIdx(0),
                                            ty: t_u32,
                                        },
                                    ],
                                    ty: t_u32,
                                },
                                kind: BorrowKind::Mutable,
                            },
                        },
                    },
                    // 4. RawPointer on `t_raw_ptr_bad`: MUST DISQUALIFY!
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(21),
                                projection: Vec::new(),
                                ty: t_raw_ptr_enum,
                            },
                            value: Rvalue::RawPointer {
                                place: Place {
                                    local: LocalId(7),
                                    projection: Vec::new(),
                                    ty: t_raw_ptr_bad,
                                },
                                kind: mires_object::jir::semantic::RawPointerKind::Const,
                            },
                        },
                    },
                    // 5. Shared payload borrow on `t_addr_obs_bad` passed to `use_ref_bad`: MUST DISQUALIFY!
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(22),
                                projection: Vec::new(),
                                ty: t_ref_bad_id,
                            },
                            value: Rvalue::Reference {
                                place: Place {
                                    local: LocalId(8),
                                    projection: vec![
                                        Projection::Downcast {
                                            variant: VariantIdx(0),
                                        },
                                        Projection::Field {
                                            field: FieldIdx(0),
                                            ty: t_bad_id,
                                        },
                                    ],
                                    ty: t_bad_id,
                                },
                                kind: BorrowKind::Shared,
                            },
                        },
                    },
                    // 6. Shared payload borrow on `t_field_edge_bad` passed to `use_ref_outer`: MUST DISQUALIFY!
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(23),
                                projection: Vec::new(),
                                ty: t_ref_outer_id,
                            },
                            value: Rvalue::Reference {
                                place: Place {
                                    local: LocalId(9),
                                    projection: vec![
                                        Projection::Downcast {
                                            variant: VariantIdx(0),
                                        },
                                        Projection::Field {
                                            field: FieldIdx(0),
                                            ty: t_outer_id,
                                        },
                                    ],
                                    ty: t_outer_id,
                                },
                                kind: BorrowKind::Shared,
                            },
                        },
                    },
                    // 7. Transmute on `t_bad_transmute`: MUST DISQUALIFY!
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(24),
                                projection: Vec::new(),
                                ty: t_u64,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::Transmute,
                                value: Operand {
                                    ty: t_bad_transmute,
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(15),
                                        projection: Vec::new(),
                                        ty: t_bad_transmute,
                                    }),
                                },
                                result: t_u64,
                            },
                        },
                    },
                ],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: eq_helper_id,
                        link_name: s_eq_helper,
                    }),
                    arguments: vec![Operand {
                        ty: t_ref_node_id,
                        kind: OperandKind::Copy(Place {
                            local: LocalId(19),
                            projection: Vec::new(),
                            ty: t_ref_node_id,
                        }),
                    }],
                    destination: Place {
                        local: LocalId(25),
                        projection: Vec::new(),
                        ty: t_u32,
                    },
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: use_ref_bad_id,
                        link_name: s_use_ref_bad,
                    }),
                    arguments: vec![Operand {
                        ty: t_ref_bad_id,
                        kind: OperandKind::Copy(Place {
                            local: LocalId(22),
                            projection: Vec::new(),
                            ty: t_ref_bad_id,
                        }),
                    }],
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: t_unit,
                    },
                    target: Some(BlockId(2)),
                    unwind: Unwind::Continue,
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: use_ref_outer_id,
                        link_name: s_use_ref_outer,
                    }),
                    arguments: vec![Operand {
                        ty: t_ref_outer_id,
                        kind: OperandKind::Copy(Place {
                            local: LocalId(23),
                            projection: Vec::new(),
                            ty: t_ref_outer_id,
                        }),
                    }],
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: t_unit,
                    },
                    target: Some(BlockId(3)),
                    unwind: Unwind::Continue,
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: driver_args,
            result: t_unit,
            abi: AbiSignature::default(),
        },
    });
    table.insert(
        f_driver.clone(),
        LinkItem {
            name: f_driver.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "ti_driver".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(
                    f_driver.clone(),
                    Some(driver_id),
                ),
                driver_body,
                mires_object::jir::origin::OriginTable::empty(StrId(0)),
                shared.clone(),
            ),
        },
    );
    table.insert(
        f_exp.clone(),
        dummy_item("ti_exp", shared.clone(), t_bad_exported, true),
    );
    let static_body = Body::Static(StaticBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 2904,
            },
            instantiation: 0,
        },
        ty: t_bad_static,
        init: ConstTree::Unit,
        mutable: false,
    });
    table.insert(
        s_item.clone(),
        LinkItem {
            name: s_item.clone(),
            kind: ItemKind::Static,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "ti_static".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(
                    s_item.clone(),
                    Some(static_body.item()),
                ),
                static_body,
                mires_object::jir::origin::OriginTable::empty(StrId(0)),
                shared.clone(),
            ),
        },
    );
    let vtable_body = Body::Vtable(mires_object::jir::semantic::VtableBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 2905,
            },
            instantiation: 0,
        },
        concrete: t_bad_vtable,
        trait_ref: None,
        drop_in_place: None,
        size: 8,
        align: std::num::NonZeroU64::new(4).unwrap(),
        methods: Vec::new(),
    });
    table.insert(
        v_item.clone(),
        LinkItem {
            name: v_item.clone(),
            kind: ItemKind::Vtable,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "ti_vtable".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(
                    v_item.clone(),
                    Some(vtable_body.item()),
                ),
                vtable_body,
                mires_object::jir::origin::OriginTable::empty(StrId(0)),
                shared,
            ),
        },
    );

    let reachable = vec![
        f_eq_helper,
        f_use_ref_bad,
        f_use_ref_outer,
        f_driver.clone(),
        f_exp,
        s_item,
        v_item,
    ];
    let opts = Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);

    let exp_source = TaggedIntRepr::try_new(&[
        TaggedIntVariant::payload(TaggedIntPayloadKind::U32, FieldIdx(0)).unwrap(),
        TaggedIntVariant::payload(TaggedIntPayloadKind::U32, FieldIdx(0)).unwrap(),
    ])
    .unwrap();
    assert_eq!(
        plan.decisions.get(&t_source),
        Some(&SpecializedEnumRepr::TaggedInt(exp_source))
    );
    assert_eq!(
        plan.decisions.get(&t_opt_source),
        Some(&SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        })
    );
    let small_repr = match plan.decisions.get(&t_small_mixed) {
        Some(SpecializedEnumRepr::TaggedInt(ti)) => *ti,
        other => panic!("SmallMixed must select TaggedInt, got {other:?}"),
    };
    assert!(!small_repr.is_wide32());
    assert_eq!(small_repr.stride(), 8);
    assert_eq!(small_repr.shift(), 3);
    assert_eq!(small_repr.mask(), 7);

    let sixteen_repr = match plan.decisions.get(&t_sixteen) {
        Some(SpecializedEnumRepr::TaggedInt(ti)) => *ti,
        other => panic!("Sixteen must select TaggedInt, got {other:?}"),
    };
    assert!(sixteen_repr.is_wide32());
    assert_eq!(sixteen_repr.stride(), 16);
    assert_eq!(sixteen_repr.shift(), 4);
    assert_eq!(sixteen_repr.mask(), 15);

    assert_eq!(
        plan.decisions.get(&t_local_borrow_ok),
        Some(&SpecializedEnumRepr::TaggedInt(exp_source)),
        "pure local-deref shared payload borrow must still qualify for TaggedInt"
    );
    assert_eq!(
        plan.decisions.get(&t_eq_borrow_ok),
        Some(&SpecializedEnumRepr::TaggedInt(exp_source)),
        "non-local shared payload borrow with no REF_ADDR_OBSERVED must still qualify for TaggedInt"
    );
    assert_eq!(plan.tagged_int_count(), 5);

    let applied = &table[&f_driver].jir.interns().unwrap().types;
    for ty in [
        t_source,
        t_small_mixed,
        t_sixteen,
        t_local_borrow_ok,
        t_eq_borrow_ok,
    ] {
        assert!(!applied.is_indirect(ty));
        assert!(!applied.needs_clone(ty));
    }

    // Fail-closed negatives: NONE may select TaggedInt!
    for bad_ty in [
        t_mut_borrow_bad,
        t_raw_ptr_bad,
        t_addr_obs_bad,
        t_field_edge_bad,
        t_bad_u64,
        t_bad_f64,
        t_bad_drop,
        t_bad_unsafe_cell,
        t_bad_repr_c,
        t_bad_static,
        t_bad_transmute,
        t_bad_vtable,
        t_bad_exported,
        t_bad_seventeen,
    ] {
        assert!(
            !matches!(
                plan.decisions.get(&bad_ty),
                Some(SpecializedEnumRepr::TaggedInt(_))
            ),
            "negative fixture {bad_ty:?} must NOT select TaggedInt, got {:?}",
            plan.decisions.get(&bad_ty)
        );
    }
}

#[test]
fn tagged_int_allows_offered_typed_alloc_and_vec_drop_but_fails_closed_on_user_casts_and_downcasts()
{
    use mires_object::jir::semantic::{
        CastKind, Local, LocalRole, Projection, RawPointerKind, StandardOperation,
    };
    use mires_object::jir::types::{TaggedIntPayloadKind, TaggedIntRepr, TaggedIntVariant};

    let mut interns = Interns::default();
    let s_v0 = interns.intern_str("Signal");
    let s_v1 = interns.intern_str("Computed");
    let s_f0 = interns.intern_str("_0");
    let s_f1 = interns.intern_str("_1");
    let s_holder = interns.intern_str("Holder");
    let s_smi = interns.intern_str("SmiElem");
    let s_transmute = interns.intern_str("transmute");

    let t_unit = TypeId(1);
    let t_u8 = TypeId(2);
    let t_u32 = TypeId(3);
    let t_u64 = TypeId(4);
    let t_ptr_u8 = TypeId(5);

    // Positive: `E_alloc_ok` passes through offered TypedAlloc/TypedRealloc/TypedDealloc/BoxNew
    // (`*mut u8 <-> *mut E_alloc_ok`) AND offered `VecDrop` (`&raw mut (*ptr)` without Downcast).
    let t_alloc_ok = TypeId(10);
    let t_ptr_alloc_ok = TypeId(11);

    // Negatives:
    // 1. User `Ordinary` PtrToPtr `*const E -> *const u8`
    let t_user_byte_bad = TypeId(12);
    let t_ptr_user_byte_bad = TypeId(13);
    // 2. Nested in `Holder { _0: E }` cast via `*const Holder -> *const u8` in `Ordinary` fn
    let t_nested_bad = TypeId(14);
    let t_holder = TypeId(15);
    let t_ptr_holder = TypeId(16);
    // 3. Non-offered `TypedAlloc` hook
    let t_unoffered_alloc_bad = TypeId(17);
    let t_ptr_unoffered_alloc_bad = TypeId(18);
    // 4. `CastKind::Transmute` inside offered `TypedAlloc`
    let t_alloc_transmute_bad = TypeId(19);
    // 5. `Rvalue::RawPointer` descending through `Downcast` inside offered `VecDrop`
    let t_vecdrop_downcast_bad = TypeId(20);
    let t_ptr_vecdrop_downcast_bad = TypeId(21);
    let t_ptr_u32 = TypeId(22);
    // 6. `Callee::Intrinsic("transmute")`
    let t_intr_transmute_bad = TypeId(23);
    // 7. SMI struct `SmiElem { _0: u32, _1: u32 }` in offered `TypedAlloc` MUST remain SMI-excluded
    //    because `pod_codec` (`PodUnbyteView`) fallback does not know about `smi_u32_fields`.
    let t_smi_elem = TypeId(24);
    let t_ptr_smi_elem = TypeId(25);

    let mk_int = |id: TypeId, signed: bool, width: IntWidth| {
        let mut js = base_facts(id);
        js.shape = JsShape::Int(IntFacts { signed, width });
        let bytes = u64::from(width.bytes());
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(bytes, std::num::NonZeroU64::new(bytes).unwrap()),
            js,
        }
    };
    let mk_raw_ptr = |id: TypeId, pointee: TypeId, mutable: bool| {
        let mut js = base_facts(id);
        js.shape = JsShape::Pointer(PointerForm::Slot);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer { pointee, mutable },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };
    let mk_enum = |id: TypeId, hash: u64| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_v0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_u32,
                                offset: 4,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_v1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_u32,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };
    let mk_struct = |id: TypeId, hash: u64, name: StrId, fields: Vec<(StrId, TypeId, u64)>| {
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(
                        fields
                            .into_iter()
                            .map(|(k, ty, offset)| FieldDescriptor {
                                key: FieldKey::Name(k),
                                ty,
                                offset,
                            })
                            .collect::<Vec<_>>(),
                    ),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    };

    for d in [
        unit_desc(t_unit),
        mk_int(t_u8, false, IntWidth::W8),
        mk_int(t_u32, false, IntWidth::W32),
        mk_int(t_u64, false, IntWidth::W64),
        mk_raw_ptr(t_ptr_u8, t_u8, true),
        mk_raw_ptr(t_ptr_u32, t_u32, true),
        mk_enum(t_alloc_ok, 3101),
        mk_raw_ptr(t_ptr_alloc_ok, t_alloc_ok, true),
        mk_enum(t_user_byte_bad, 3102),
        mk_raw_ptr(t_ptr_user_byte_bad, t_user_byte_bad, true),
        mk_enum(t_nested_bad, 3103),
        mk_struct(t_holder, 3104, s_holder, vec![(s_f0, t_nested_bad, 0)]),
        mk_raw_ptr(t_ptr_holder, t_holder, true),
        mk_enum(t_unoffered_alloc_bad, 3105),
        mk_raw_ptr(t_ptr_unoffered_alloc_bad, t_unoffered_alloc_bad, true),
        mk_enum(t_alloc_transmute_bad, 3106),
        mk_enum(t_vecdrop_downcast_bad, 3107),
        mk_raw_ptr(t_ptr_vecdrop_downcast_bad, t_vecdrop_downcast_bad, true),
        mk_enum(t_intr_transmute_bad, 3108),
        mk_struct(
            t_smi_elem,
            3109,
            s_smi,
            vec![(s_f0, t_u32, 0), (s_f1, t_u32, 4)],
        ),
        mk_raw_ptr(t_ptr_smi_elem, t_smi_elem, true),
    ] {
        interns.types.insert(d);
    }
    let shared = Arc::new(interns);

    let mk_fn = |name: &str,
                 hash: u64,
                 semantic: BodySemantic,
                 args: Vec<TypeId>,
                 ret: TypeId,
                 locals: Vec<Local>,
                 blocks: Vec<BasicBlock>| {
        let js_name = JsName::new(name.to_owned());
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: hash,
            },
            instantiation: hash as u128,
        };
        let body = Body::Function(FnBody {
            item: item_id,
            signature: Signature {
                arguments: args,
                result: ret,
                abi: AbiSignature::default(),
            },
            locals: IndexVec::from(locals),
            blocks: IndexVec::from(blocks),
            semantic,
        });
        (
            js_name.clone(),
            LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: name.to_owned(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_decoded(
                    mires_object::jir::summary::ItemSummary::synthetic_available(
                        js_name,
                        Some(item_id),
                    ),
                    body,
                    mires_object::jir::origin::OriginTable::empty(StrId(0)),
                    shared.clone(),
                ),
            },
        )
    };

    let mut table = BTreeMap::new();

    // 1. Offered TypedAlloc (`CastKind::Transmute` `*mut u8 -> *mut E_alloc_ok`, matching rustc's
    //    `NonNull<u8>` lowering) and offered `StdContainerDrop` (`Box::drop` casting `*mut E -> *mut u8`).
    let (n_alloc_ok, it_alloc_ok) = mk_fn(
        "alloc_ok",
        4001,
        BodySemantic::Standard(StandardOperation::TypedAlloc),
        vec![t_ptr_u8],
        t_ptr_alloc_ok,
        vec![
            Local {
                role: LocalRole::Return,
                ty: t_ptr_alloc_ok,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_ptr_u8,
            },
        ],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: t_ptr_alloc_ok,
                    },
                    value: Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: Operand {
                            ty: t_ptr_u8,
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: t_ptr_u8,
                            }),
                        },
                        result: t_ptr_alloc_ok,
                    },
                },
            }],
            terminator: Terminator::Return,
        }],
    );
    table.insert(n_alloc_ok.clone(), it_alloc_ok);

    let (n_dealloc_ok, it_dealloc_ok) = mk_fn(
        "dealloc_ok",
        4002,
        BodySemantic::StdContainerDrop,
        vec![t_ptr_alloc_ok],
        t_ptr_u8,
        vec![
            Local {
                role: LocalRole::Return,
                ty: t_ptr_u8,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_ptr_alloc_ok,
            },
        ],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: t_ptr_u8,
                    },
                    value: Rvalue::Cast {
                        kind: CastKind::PtrToPtr,
                        value: Operand {
                            ty: t_ptr_alloc_ok,
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: t_ptr_alloc_ok,
                            }),
                        },
                        result: t_ptr_u8,
                    },
                },
            }],
            terminator: Terminator::Return,
        }],
    );
    table.insert(n_dealloc_ok.clone(), it_dealloc_ok);

    // 2. Offered VecDrop for `t_alloc_ok`: `&raw mut (*ptr)` without `Downcast`.
    let (n_vecdrop_ok, it_vecdrop_ok) = mk_fn(
        "vecdrop_ok",
        4003,
        BodySemantic::Standard(StandardOperation::VecDrop),
        vec![t_ptr_alloc_ok],
        t_unit,
        vec![
            Local {
                role: LocalRole::Return,
                ty: t_unit,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_ptr_alloc_ok,
            },
            Local {
                role: LocalRole::Temporary,
                ty: t_ptr_alloc_ok,
            },
        ],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(2),
                        projection: Vec::new(),
                        ty: t_ptr_alloc_ok,
                    },
                    value: Rvalue::RawPointer {
                        place: Place {
                            local: LocalId(1),
                            projection: vec![Projection::Deref],
                            ty: t_alloc_ok,
                        },
                        kind: RawPointerKind::Mutable,
                    },
                },
            }],
            terminator: Terminator::Return,
        }],
    );
    table.insert(n_vecdrop_ok.clone(), it_vecdrop_ok);

    // 3. Offered TypedAlloc for `t_smi_elem` (`*mut u8 -> *mut SmiElem`): SMI MUST stay disqualified.
    let (n_alloc_smi, it_alloc_smi) = mk_fn(
        "alloc_smi",
        4004,
        BodySemantic::Standard(StandardOperation::TypedAlloc),
        vec![t_ptr_u8],
        t_ptr_smi_elem,
        vec![
            Local {
                role: LocalRole::Return,
                ty: t_ptr_smi_elem,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_ptr_u8,
            },
        ],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: t_ptr_smi_elem,
                    },
                    value: Rvalue::Cast {
                        kind: CastKind::PtrToPtr,
                        value: Operand {
                            ty: t_ptr_u8,
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: t_ptr_u8,
                            }),
                        },
                        result: t_ptr_smi_elem,
                    },
                },
            }],
            terminator: Terminator::Return,
        }],
    );
    table.insert(n_alloc_smi.clone(), it_alloc_smi);

    // 4. Non-offered TypedAlloc for `t_unoffered_alloc_bad`: MUST fail closed.
    let (n_unoffered_alloc, it_unoffered_alloc) = mk_fn(
        "unoffered_alloc",
        4005,
        BodySemantic::Standard(StandardOperation::TypedAlloc),
        vec![t_ptr_u8],
        t_ptr_unoffered_alloc_bad,
        vec![
            Local {
                role: LocalRole::Return,
                ty: t_ptr_unoffered_alloc_bad,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_ptr_u8,
            },
        ],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: t_ptr_unoffered_alloc_bad,
                    },
                    value: Rvalue::Cast {
                        kind: CastKind::PtrToPtr,
                        value: Operand {
                            ty: t_ptr_u8,
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: t_ptr_u8,
                            }),
                        },
                        result: t_ptr_unoffered_alloc_bad,
                    },
                },
            }],
            terminator: Terminator::Return,
        }],
    );
    table.insert(n_unoffered_alloc.clone(), it_unoffered_alloc);

    // 5. Offered TypedAlloc with `CastKind::Transmute` on `t_alloc_transmute_bad`: MUST fail closed.
    let (n_alloc_transmute, it_alloc_transmute) = mk_fn(
        "alloc_transmute",
        4006,
        BodySemantic::Standard(StandardOperation::TypedAlloc),
        vec![t_alloc_transmute_bad],
        t_u64,
        vec![
            Local {
                role: LocalRole::Return,
                ty: t_u64,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_alloc_transmute_bad,
            },
        ],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: t_u64,
                    },
                    value: Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: Operand {
                            ty: t_alloc_transmute_bad,
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: t_alloc_transmute_bad,
                            }),
                        },
                        result: t_u64,
                    },
                },
            }],
            terminator: Terminator::Return,
        }],
    );
    table.insert(n_alloc_transmute.clone(), it_alloc_transmute);

    // 6. Offered VecDrop descending through `Downcast` on `t_vecdrop_downcast_bad`: MUST fail closed.
    let (n_vecdrop_bad, it_vecdrop_bad) = mk_fn(
        "vecdrop_bad",
        4007,
        BodySemantic::Standard(StandardOperation::VecDrop),
        vec![t_ptr_vecdrop_downcast_bad],
        t_unit,
        vec![
            Local {
                role: LocalRole::Return,
                ty: t_unit,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_ptr_vecdrop_downcast_bad,
            },
            Local {
                role: LocalRole::Temporary,
                ty: t_ptr_u32,
            },
        ],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(2),
                        projection: Vec::new(),
                        ty: t_ptr_u32,
                    },
                    value: Rvalue::RawPointer {
                        place: Place {
                            local: LocalId(1),
                            projection: vec![
                                Projection::Deref,
                                Projection::Downcast {
                                    variant: VariantIdx(0),
                                },
                                Projection::Field {
                                    field: FieldIdx(0),
                                    ty: t_u32,
                                },
                            ],
                            ty: t_u32,
                        },
                        kind: RawPointerKind::Mutable,
                    },
                },
            }],
            terminator: Terminator::Return,
        }],
    );
    table.insert(n_vecdrop_bad.clone(), it_vecdrop_bad);

    // 7. Ordinary user driver performing user `*mut E -> *mut u8`, `*mut Holder -> *mut u8`,
    //    `Intrinsic("transmute")`, and storing `u32::MAX` into `SmiElem`.
    let (n_user, it_user) = mk_fn(
        "user_driver",
        4008,
        BodySemantic::Ordinary,
        vec![t_ptr_user_byte_bad, t_ptr_holder, t_intr_transmute_bad],
        t_unit,
        vec![
            Local {
                role: LocalRole::Return,
                ty: t_unit,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_ptr_user_byte_bad,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_ptr_holder,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_intr_transmute_bad,
            },
            Local {
                role: LocalRole::Temporary,
                ty: t_ptr_u8,
            },
            Local {
                role: LocalRole::Temporary,
                ty: t_u64,
            },
            Local {
                role: LocalRole::Temporary,
                ty: t_smi_elem,
            },
        ],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(4),
                                projection: Vec::new(),
                                ty: t_ptr_u8,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::PtrToPtr,
                                value: Operand {
                                    ty: t_ptr_user_byte_bad,
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(1),
                                        projection: Vec::new(),
                                        ty: t_ptr_user_byte_bad,
                                    }),
                                },
                                result: t_ptr_u8,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(4),
                                projection: Vec::new(),
                                ty: t_ptr_u8,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::PtrToPtr,
                                value: Operand {
                                    ty: t_ptr_holder,
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(2),
                                        projection: Vec::new(),
                                        ty: t_ptr_holder,
                                    }),
                                },
                                result: t_ptr_u8,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(6),
                                projection: Vec::new(),
                                ty: t_smi_elem,
                            },
                            value: Rvalue::Aggregate {
                                kind: mires_object::jir::semantic::AggregateKind::Adt {
                                    definition: DefinitionId {
                                        crate_id: 2,
                                        local_hash: 3109,
                                    },
                                    variant: VariantIdx(0),
                                    active_field: None,
                                },
                                result: t_smi_elem,
                                operands: vec![
                                    Operand {
                                        ty: t_u32,
                                        kind: OperandKind::Constant(Constant::Scalar {
                                            bits: u128::from(u32::MAX),
                                            width: IntWidth::W32,
                                        }),
                                    },
                                    Operand {
                                        ty: t_u32,
                                        kind: OperandKind::Constant(Constant::Scalar {
                                            bits: 0,
                                            width: IntWidth::W32,
                                        }),
                                    },
                                ],
                            },
                        },
                    },
                ],
                terminator: Terminator::Call(Call {
                    callee: Callee::Intrinsic {
                        name: s_transmute,
                        types: vec![t_intr_transmute_bad, t_u64],
                        fallback: None,
                    },
                    arguments: vec![Operand {
                        ty: t_intr_transmute_bad,
                        kind: OperandKind::Copy(Place {
                            local: LocalId(3),
                            projection: Vec::new(),
                            ty: t_intr_transmute_bad,
                        }),
                    }],
                    destination: Place {
                        local: LocalId(5),
                        projection: Vec::new(),
                        ty: t_u64,
                    },
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ],
    );
    table.insert(n_user.clone(), it_user);

    let reachable = vec![
        n_alloc_ok.clone(),
        n_dealloc_ok.clone(),
        n_vecdrop_ok.clone(),
        n_alloc_smi.clone(),
        n_unoffered_alloc,
        n_alloc_transmute.clone(),
        n_vecdrop_bad.clone(),
        n_user.clone(),
    ];
    let offered = vec![
        n_alloc_ok,
        n_dealloc_ok,
        n_vecdrop_ok,
        n_alloc_smi,
        n_alloc_transmute,
        n_vecdrop_bad,
        n_user,
    ];
    let opts = Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    // Verify ThinLTO partition facts match monolithic whole-program selection identically.
    let offered_set: BTreeSet<&str> = offered.iter().map(JsName::as_str).collect();
    let items_by_id = super::scan::build_items_by_id(&table);
    let drop_glue_by_ty: BTreeMap<TypeId, &str> = BTreeMap::new();
    let part = super::partition_facts::scan_partition_repr_facts(
        &table,
        &reachable,
        &offered_set,
        &items_by_id,
        &drop_glue_by_ty,
        &opts,
    );
    let rt = super::partition_facts::PartitionReprFacts::from_wire_bytes(&part.to_wire_bytes())
        .expect("wire round-trip");
    let (thin_plan, _) = super::partition_facts::solve_repr_plans_from_partition_facts(
        &[&rt],
        &BTreeSet::new(),
        &opts,
    );

    let whole_plan = specialize_table(&mut table, &reachable, &offered, &BTreeSet::new(), &opts);
    assert_eq!(thin_plan, whole_plan);

    let exp_ti = TaggedIntRepr::try_new(&[
        TaggedIntVariant::payload(TaggedIntPayloadKind::U32, FieldIdx(0)).unwrap(),
        TaggedIntVariant::payload(TaggedIntPayloadKind::U32, FieldIdx(0)).unwrap(),
    ])
    .unwrap();
    assert_eq!(
        whole_plan.decisions.get(&t_alloc_ok),
        Some(&SpecializedEnumRepr::TaggedInt(exp_ti)),
        "offered TypedAlloc/TypedDealloc + VecDrop must allow TaggedInt"
    );
    for bad in [
        t_user_byte_bad,
        t_nested_bad,
        t_unoffered_alloc_bad,
        t_alloc_transmute_bad,
        t_vecdrop_downcast_bad,
        t_intr_transmute_bad,
    ] {
        assert!(
            !matches!(
                whole_plan.decisions.get(&bad),
                Some(SpecializedEnumRepr::TaggedInt(_))
            ),
            "fail-closed negative {bad:?} must NOT select TaggedInt, got {:?}",
            whole_plan.decisions.get(&bad)
        );
    }
    assert!(
        !whole_plan.smi_u32_fields.contains(&(t_smi_elem, 0))
            && !whole_plan.smi_u32_fields.contains(&(t_smi_elem, 1)),
        "SMI u32 fields must stay fail-closed on TypedAlloc fallback PodUnbyteView"
    );
}

#[test]
fn fieldless_enum_classified_as_int_tag_in_pass_a_prevents_mismatched_typeof_union() {
    use mires_object::jir::semantic::{Local, LocalRole};

    let mut interns = Interns::default();
    let s_done = interns.intern_str("Done");
    let s_has_more = interns.intern_str("HasMoreOutput");
    let s_failed = interns.intern_str("Failed");
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_f0 = interns.intern_str("_0");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_status = TypeId(3);
    let t_res = TypeId(4);

    let mut status_js = base_facts(t_status);
    status_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: true });
    let status_d = TypeDescriptor {
        id: t_status,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 901,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_done,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_has_more,
                        fields: IndexVec::new(),
                        logical_discr: 1,
                    },
                    VariantDescriptor {
                        name: s_failed,
                        fields: IndexVec::new(),
                        logical_discr: 2,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: status_js,
    };

    let mut res_js = base_facts(t_res);
    res_js.is_indirect = true;
    res_js.needs_clone = true;
    res_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    let res_d = TypeDescriptor {
        id: t_res,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 902,
            },
            args: vec![t_status, t_u32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_status,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_err,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 4,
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
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: res_js,
    };

    for d in [unit_desc(t_unit), u32_desc(t_u32), status_d, res_d] {
        interns.intern_type(d);
    }
    let shared = Arc::new(interns);
    let f_name = JsName::new("driver_fieldless_typeof".to_owned());
    let f_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 903,
        },
        instantiation: 0,
    };
    let f_body = Body::Function(FnBody {
        item: f_id,
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: t_unit,
            },
            Local {
                role: LocalRole::Argument,
                ty: t_res,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![t_res],
            result: t_unit,
            abi: AbiSignature::default(),
        },
    });
    let f_item = LinkItem {
        name: f_name.clone(),
        kind: ItemKind::Fn,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: "driver_fieldless_typeof".to_owned(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: LinkJir::from_decoded(
            mires_object::jir::summary::ItemSummary::synthetic_available(
                f_name.clone(),
                Some(f_id),
            ),
            f_body,
            mires_object::jir::origin::OriginTable::empty(StrId(0)),
            shared,
        ),
    };
    let mut table = BTreeMap::new();
    table.insert(f_name.clone(), f_item);
    let reachable = vec![f_name];
    let opts = Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);
    assert_eq!(
        plan.decisions.get(&t_status),
        Some(&SpecializedEnumRepr::IntTag { fieldless: true }),
        "fieldless enum must be classified as IntTag in Pass A"
    );
    assert!(
        !matches!(
            plan.decisions.get(&t_res),
            Some(SpecializedEnumRepr::TypeofUnion(_))
        ),
        "Result<FieldlessEnum, u32> must NEVER select mismatched TypeofUnion([String, Number]): got {:?}",
        plan.decisions.get(&t_res)
    );
}

#[test]
fn codec_only_option_f64_selects_null_niche_while_exported_and_host_fail_closed() {
    use mires_object::jir::semantic::{Local, LocalRole};
    use std::num::NonZeroU64;

    let mut interns = Interns::new();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_opt = interns.intern_str("Option");
    let s_host = interns.intern_str("HtmlElement");

    let t_unit = TypeId(1);
    let t_f64 = TypeId(2);
    let t_host = TypeId(3);
    let t_opt_f64 = TypeId(4);
    let t_opt_host = TypeId(5);
    let t_opt_exp = TypeId(6);

    interns.intern_type(unit_desc(t_unit));
    interns.intern_type(TypeDescriptor {
        id: t_f64,
        name: None,
        kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
        js: JsFacts::plain(t_f64),
    });
    interns.intern_type(TypeDescriptor {
        id: t_host,
        name: Some(s_host),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_host,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: mires_object::jir::types::StructBoundaryKind::HostAny,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(t_host),
    });

    let mk_opt = |id: TypeId, def_hash: u64, payload: TypeId| TypeDescriptor {
        id,
        name: Some(s_opt),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: def_hash,
            },
            args: vec![payload],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_some,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: payload,
                            offset: 8,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    boundary_kind: mires_object::jir::types::EnumBoundaryKind::Option,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(id)
        },
    };
    interns.intern_type(mk_opt(t_opt_f64, 100, t_f64));
    interns.intern_type(mk_opt(t_opt_host, 101, t_host));
    interns.intern_type(mk_opt(t_opt_exp, 102, t_f64));

    let shared = Arc::new(interns);
    let mk_item =
        |name: &str, hash: u64, arg_ty: TypeId, semantic: BodySemantic, linkage: Linkage| {
            let jname = JsName::new(name.to_owned());
            let id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 0,
            };
            let body = Body::Function(FnBody {
                item: id,
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: t_unit,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: arg_ty,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }]),
                semantic,
                signature: Signature {
                    arguments: vec![arg_ty],
                    result: t_unit,
                    abi: AbiSignature::default(),
                },
            });
            let item = LinkItem {
                name: jname.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                debug_path: name.to_owned(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_decoded(
                    mires_object::jir::summary::ItemSummary::synthetic_available(
                        jname.clone(),
                        Some(id),
                    ),
                    body,
                    mires_object::jir::origin::OriginTable::empty(StrId(0)),
                    Arc::clone(&shared),
                ),
            };
            (jname, item)
        };

    let (n1, i1) = mk_item(
        "to_js_opt_f64",
        910,
        t_opt_f64,
        BodySemantic::JsCodecToJs,
        Linkage::internal(),
    );
    let (n2, i2) = mk_item(
        "to_js_opt_host",
        911,
        t_opt_host,
        BodySemantic::JsCodecToJs,
        Linkage::internal(),
    );
    let (n3, i3) = mk_item(
        "raw_export_opt_f64",
        912,
        t_opt_exp,
        BodySemantic::Ordinary,
        Linkage::exported("raw_export_opt_f64".into()),
    );

    let mut table = BTreeMap::new();
    table.insert(n1.clone(), i1);
    table.insert(n2.clone(), i2);
    table.insert(n3.clone(), i3);
    let reachable = vec![n1, n2, n3];
    let opts = Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);
    assert_eq!(
        plan.decisions.get(&t_opt_f64),
        Some(&SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        }),
        "codec-only Option<f64> must select NullNiche: got {:?}",
        plan.decisions.get(&t_opt_f64)
    );
    assert_eq!(
        plan.decisions.get(&t_opt_host),
        Some(&SpecializedEnumRepr::SentinelNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(0),
        }),
        "codec-only Option<HostHandle> must select SentinelNiche (never NullNiche, since HostHandle may inhabit null): got {:?}",
        plan.decisions.get(&t_opt_host)
    );
    assert!(
        !plan.decisions.contains_key(&t_opt_exp),
        "SOUNDNESS: raw Linkage::exported Option<f64> must stay Tag: got {:?}",
        plan.decisions.get(&t_opt_exp)
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers marshaled #[js_export] Option<T> NullNiche, unmarshaled fail-closed subtrees, and ThinLTO parity"
)]
fn marshaled_js_export_option_selects_null_niche_and_fails_closed_with_thinlto_parity() {
    use mires_object::jir::semantic::{Local, LocalRole};
    use mires_object::jir::types::{HeapAllocator, PointerForm};
    use std::num::NonZeroU64;

    let mut interns = Interns::new();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_opt = interns.intern_str("Option");
    let s_input = interns.intern_str("Input");
    let s_f_opt = interns.intern_str("max_h");
    let s_f_vec = interns.intern_str("items");
    let s_f_enum = interns.intern_str("mode");
    let s_vec = interns.intern_str("Vec");
    let s_host = interns.intern_str("HostAny");
    let s_cb = interns.intern_str("JsCallback");
    let s_user_enum = interns.intern_str("UserMode");
    let s_a = interns.intern_str("A");
    let s_b = interns.intern_str("B");

    let t_unit = TypeId(1);
    let t_f64 = TypeId(2);
    let t_u32 = TypeId(3);
    let t_host = TypeId(4);
    let t_opt_f64 = TypeId(10);
    let t_opt_u32 = TypeId(11);
    let t_vec_opt_u32 = TypeId(12);
    let t_user_enum = TypeId(13);
    let t_input = TypeId(14);
    let t_opt_out = TypeId(15);
    let t_opt_nested_inner = TypeId(16);
    let t_opt_nested_outer = TypeId(17);
    let t_opt_host = TypeId(18);
    let t_opt_ref_target = TypeId(19);
    let t_ref_opt = TypeId(20);
    let t_opt_raw_target = TypeId(21);
    let t_raw_opt = TypeId(22);
    let t_opt_cb_target = TypeId(23);
    let t_cb_opt = TypeId(24);
    let t_opt_raw_export = TypeId(25);
    let t_opt_import = TypeId(26);

    interns.intern_type(unit_desc(t_unit));
    interns.intern_type(TypeDescriptor {
        id: t_f64,
        name: None,
        kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
        js: JsFacts::plain(t_f64),
    });
    interns.intern_type(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(t_u32),
    });
    interns.intern_type(TypeDescriptor {
        id: t_host,
        name: Some(s_host),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_host,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: mires_object::jir::types::StructBoundaryKind::HostAny,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(t_host),
    });

    let mk_opt = |id: TypeId, def_hash: u64, payload: TypeId| TypeDescriptor {
        id,
        name: Some(s_opt),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: def_hash,
            },
            args: vec![payload],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_some,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: payload,
                            offset: 8,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    boundary_kind: mires_object::jir::types::EnumBoundaryKind::Option,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(id)
        },
    };
    interns.intern_type(mk_opt(t_opt_f64, 200, t_f64));
    interns.intern_type(mk_opt(t_opt_u32, 201, t_u32));
    interns.intern_type(mk_opt(t_opt_out, 202, t_f64));
    interns.intern_type(mk_opt(t_opt_nested_inner, 203, t_f64));
    interns.intern_type(mk_opt(t_opt_nested_outer, 204, t_opt_nested_inner));
    interns.intern_type(mk_opt(t_opt_host, 205, t_host));
    interns.intern_type(mk_opt(t_opt_ref_target, 206, t_f64));
    interns.intern_type(mk_opt(t_opt_raw_target, 207, t_f64));
    interns.intern_type(mk_opt(t_opt_cb_target, 208, t_f64));
    interns.intern_type(mk_opt(t_opt_raw_export, 209, t_f64));
    interns.intern_type(mk_opt(t_opt_import, 210, t_f64));

    // Vec<Option<u32>, Global>
    interns.intern_type(TypeDescriptor {
        id: t_vec_opt_u32,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 1,
            },
            args: vec![t_opt_u32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: mires_object::jir::types::StructBoundaryKind::Vec(
                        HeapAllocator::Global,
                    ),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(t_vec_opt_u32)
        },
    });
    // Non-Option tagged user enum in #[js_export] struct must stay Tag (never specialized).
    interns.intern_type(TypeDescriptor {
        id: t_user_enum,
        name: Some(s_user_enum),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 300,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_a,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_b,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: t_f64,
                            offset: 8,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(t_user_enum)
        },
    });
    // Input { max_h: Option<f64>, items: Vec<Option<u32>>, mode: UserMode }
    interns.intern_type(TypeDescriptor {
        id: t_input,
        name: Some(s_input),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 301,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_input,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_f_opt),
                        ty: t_opt_f64,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_f_vec),
                        ty: t_vec_opt_u32,
                        offset: 16,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_f_enum),
                        ty: t_user_enum,
                        offset: 32,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(48, NonZeroU64::new(8).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(t_input)
        },
    });
    // &Option<f64> (Thin ref before specialization; would flip to Slot if Option became NullNiche!)
    interns.intern_type(TypeDescriptor {
        id: t_ref_opt,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_opt_ref_target,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(t_ref_opt)
        },
    });
    // *const Option<f64>
    interns.intern_type(TypeDescriptor {
        id: t_raw_opt,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_opt_raw_target,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(t_raw_opt),
    });
    // JsCallback<Option<f64>>
    interns.intern_type(TypeDescriptor {
        id: t_cb_opt,
        name: Some(s_cb),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 2,
            },
            args: vec![t_opt_cb_target],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_cb,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: mires_object::jir::types::StructBoundaryKind::JsCallback,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(t_cb_opt),
    });

    let shared = Arc::new(interns);
    let mk_item = |name: &str,
                   hash: u64,
                   arg_ty: TypeId,
                   ret_ty: TypeId,
                   semantic: BodySemantic,
                   linkage: Linkage,
                   kind: ItemKind,
                   with_dts: bool| {
        let jname = JsName::new(name.to_owned());
        let id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            instantiation: 0,
        };
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: ret_ty,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: arg_ty,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic,
            signature: Signature {
                arguments: vec![arg_ty],
                result: ret_ty,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: Default::default(),
                },
            },
        });
        let item = LinkItem {
            name: jname.clone(),
            kind,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage,
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: with_dts.then(|| mires_object::dts::Dts {
                params: Vec::new(),
                ret: "void".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: format!("pub fn {name}()"),
                throws: None,
                docs: Vec::new(),
            }),
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(
                    jname.clone(),
                    Some(id),
                ),
                body,
                mires_object::jir::origin::OriginTable::empty(StrId(0)),
                Arc::clone(&shared),
            ),
        };
        (jname, item)
    };

    let items = vec![
        // Positive 1: #[js_export] with DTS taking Input { max_h: Option<f64>, items: Vec<Option<u32>>, mode: UserMode }
        mk_item(
            "js_export_input",
            920,
            t_input,
            t_unit,
            BodySemantic::JsExport,
            Linkage::exported("js_export_input".into()),
            ItemKind::Fn,
            true,
        ),
        // Positive 2: BodySemantic::JsExportOut taking Option<f64>
        mk_item(
            "js_export_out_opt",
            921,
            t_opt_out,
            t_unit,
            BodySemantic::JsExportOut,
            Linkage::internal(),
            ItemKind::Fn,
            false,
        ),
        // Mixed: #[js_export(unchecked)] taking Option<Option<f64>> -> inner NullNiche, outer stays Tag
        mk_item(
            "js_export_nested_opt",
            922,
            t_opt_nested_outer,
            t_unit,
            BodySemantic::JsExportUnchecked,
            Linkage::exported("js_export_nested_opt".into()),
            ItemKind::Fn,
            true,
        ),
        // Negative 1: #[js_export] Option<HostAny> -> stays Tag
        mk_item(
            "js_export_opt_host",
            923,
            t_opt_host,
            t_unit,
            BodySemantic::JsExport,
            Linkage::exported("js_export_opt_host".into()),
            ItemKind::Fn,
            true,
        ),
        // Negative 2: #[js_export] &Option<f64> (Thin ref -> Slot hazard) -> stays Tag
        mk_item(
            "js_export_ref_opt",
            924,
            t_ref_opt,
            t_unit,
            BodySemantic::JsExport,
            Linkage::exported("js_export_ref_opt".into()),
            ItemKind::Fn,
            true,
        ),
        // Negative 3: #[js_export] *const Option<f64> -> stays Tag
        mk_item(
            "js_export_raw_opt",
            925,
            t_raw_opt,
            t_unit,
            BodySemantic::JsExport,
            Linkage::exported("js_export_raw_opt".into()),
            ItemKind::Fn,
            true,
        ),
        // Negative 4: #[js_export] JsCallback<Option<f64>> -> stays Tag
        mk_item(
            "js_export_cb_opt",
            926,
            t_cb_opt,
            t_unit,
            BodySemantic::JsExport,
            Linkage::exported("js_export_cb_opt".into()),
            ItemKind::Fn,
            true,
        ),
        // Negative 5: raw BodySemantic::Ordinary exported fn -> stays Tag
        mk_item(
            "raw_ordinary_export",
            927,
            t_opt_raw_export,
            t_unit,
            BodySemantic::Ordinary,
            Linkage::exported("raw_ordinary_export".into()),
            ItemKind::Fn,
            false,
        ),
        // Negative 6: ItemKind::Import -> stays Tag
        mk_item(
            "raw_import_opt",
            928,
            t_opt_import,
            t_unit,
            BodySemantic::Ordinary,
            Linkage::internal(),
            ItemKind::Import,
            false,
        ),
    ];

    let mut table = BTreeMap::new();
    let mut reachable = Vec::new();
    for (name, item) in items {
        reachable.push(name.clone());
        table.insert(name, item);
    }
    let opts = Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    // Verify ThinLTO partition facts match monolithic whole-program selection bit-for-bit.
    let offered_set: BTreeSet<&str> = reachable.iter().map(JsName::as_str).collect();
    let items_by_id = super::scan::build_items_by_id(&table);
    let drop_glue_by_ty: BTreeMap<TypeId, &str> = BTreeMap::new();
    let part = super::partition_facts::scan_partition_repr_facts(
        &table,
        &reachable,
        &offered_set,
        &items_by_id,
        &drop_glue_by_ty,
        &opts,
    );
    let rt = super::partition_facts::PartitionReprFacts::from_wire_bytes(&part.to_wire_bytes())
        .expect("wire round-trip");
    let (thin_plan, _) = super::partition_facts::solve_repr_plans_from_partition_facts(
        &[&rt],
        &BTreeSet::new(),
        &opts,
    );

    let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);
    assert_eq!(
        thin_plan, plan,
        "ThinLTO partition facts must agree identically with whole-program enum_repr"
    );

    let expected_null_niche = Some(&SpecializedEnumRepr::NullNiche {
        none_variant: VariantIdx(0),
        some_variant: VariantIdx(1),
    });
    assert_eq!(
        plan.decisions.get(&t_opt_f64),
        expected_null_niche,
        "marshaled #[js_export] struct field Option<f64> must select NullNiche"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_u32),
        expected_null_niche,
        "marshaled #[js_export] Vec<Option<u32>> element must select NullNiche"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_out),
        expected_null_niche,
        "marshaled JsExportOut Option<f64> must select NullNiche"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_nested_inner),
        expected_null_niche,
        "inner Option<f64> inside #[js_export] Option<Option<f64>> may select NullNiche"
    );
    let expected_sentinel_niche = Some(&SpecializedEnumRepr::SentinelNiche {
        none_variant: VariantIdx(0),
        some_variant: VariantIdx(1),
        some_field: FieldIdx(0),
    });
    assert_eq!(
        plan.decisions.get(&t_opt_nested_outer),
        expected_sentinel_niche,
        "marshaled #[js_export] outer Option<Option<f64>> selects SentinelNiche (inner NullNiche cannot inhabit $sn)"
    );
    assert!(
        !plan.decisions.contains_key(&t_user_enum),
        "SOUNDNESS: non-Option user enum in #[js_export] struct must stay Tag"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_host),
        expected_sentinel_niche,
        "marshaled #[js_export] Option<HostAny> selects SentinelNiche (never NullNiche)"
    );
    assert!(
        !plan.decisions.contains_key(&t_opt_ref_target),
        "SOUNDNESS: #[js_export] &Option<f64> must fail closed (Thin->Slot hazard)"
    );
    assert!(
        !plan.decisions.contains_key(&t_opt_raw_target),
        "SOUNDNESS: #[js_export] *const Option<f64> must fail closed"
    );
    assert!(
        !plan.decisions.contains_key(&t_opt_cb_target),
        "SOUNDNESS: #[js_export] JsCallback<Option<f64>> must fail closed"
    );
    assert!(
        !plan.decisions.contains_key(&t_opt_raw_export),
        "SOUNDNESS: raw BodySemantic::Ordinary exported Option<f64> must stay Tag"
    );
    assert!(
        !plan.decisions.contains_key(&t_opt_import),
        "SOUNDNESS: ItemKind::Import Option<f64> must stay Tag"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end #[js(nullable)] NullNiche positive + fail-closed negative + ThinLTO parity test"
)]
fn js_nullable_extern_option_selects_null_niche_and_fails_closed() {
    use mires_marker_abi::descriptor::{BindingRoot, Descriptor, JsOp, ReturnKind};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, Call, CallSemantic, Callee, FnBody,
        HostPayload, ItemId, Local, LocalId, LocalRole, Place, Signature, Terminator, Unwind,
    };
    use mires_object::jir::types::{
        AdtKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth,
        JsFacts, LayoutFacts, NominalAbi, PinnedBoundary, StructBoundaryKind, StructMeta,
        TypeDescriptor, TypeKind, VariantDescriptor, VariantIdx, WireEnumRepr,
    };
    use std::num::NonZeroU64;

    let mut interns = Interns::new();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_opt = interns.intern_str("Option");
    let s_wrap = interns.intern_str("OuterStruct");
    let s_jsval = interns.intern_str("JsValue");
    let s_ext = interns.intern_str("js_extern_fn");

    let mk_desc_bytes = |interns: &mut Interns, rk: ReturnKind, name: &str| {
        let encoded = Descriptor {
            op: JsOp::Call {
                root: BindingRoot::Global,
                return_kind: rk,
                variadic: false,
            },
            name: name.to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let body = encoded
            .strip_prefix(mires_marker_abi::descriptor::PREFIX)
            .expect("descriptor prefix");
        interns.intern_bytes(body.as_bytes())
    };
    let b_nullable = mk_desc_bytes(&mut interns, ReturnKind::Nullable, "getNullable");
    let b_plain = mk_desc_bytes(&mut interns, ReturnKind::Plain, "getPlain");
    let b_bad = interns.intern_bytes(b"not-a-valid-descriptor");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_i32 = TypeId(3);
    let t_u16 = TypeId(4);
    let t_u8 = TypeId(5);
    let t_i16 = TypeId(6);
    let t_jsval = TypeId(7);
    let t_opt_u32 = TypeId(10); // Positive: #[js(nullable)] -> Option<u32> => NullNiche
    let t_opt_i32 = TypeId(11); // Positive: #[js(nullable)] -> Option<i32> => NullNiche
    let t_opt_plain = TypeId(12); // Negative: ReturnKind::Plain -> Option<u16> => Tag
    let t_opt_bad = TypeId(13); // Negative: malformed descriptor -> Option<u8> => Tag
    let t_opt_inner = TypeId(14); // Negative: inner Option<i16> inside #[js(nullable)] Option<OuterStruct> => Tag
    let t_outer_struct = TypeId(15);
    let t_opt_outer_struct = TypeId(16); // Positive: outer Option<OuterStruct> => NullNiche, inner pinned!
    let t_opt_jsval = TypeId(17); // Negative: #[js(nullable)] Option<JsValue> => Tag (JsValue may be null)

    let nz1 = NonZeroU64::new(1).unwrap();
    let nz2 = NonZeroU64::new(2).unwrap();
    let nz4 = NonZeroU64::new(4).unwrap();
    interns.intern_type(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(t_unit),
    });
    for (id, signed, width, sz, al) in [
        (t_u32, false, IntWidth::W32, 4, nz4),
        (t_i32, true, IntWidth::W32, 4, nz4),
        (t_u16, false, IntWidth::W16, 2, nz2),
        (t_u8, false, IntWidth::W8, 1, nz1),
        (t_i16, true, IntWidth::W16, 2, nz2),
    ] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(sz, al),
            js: JsFacts::plain(id),
        });
    }
    interns.intern_type(TypeDescriptor {
        id: t_jsval,
        name: Some(s_jsval),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 500,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_jsval,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostAny,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(t_jsval),
    });
    let mk_opt = |id: TypeId, inner: TypeId| TypeDescriptor {
        id,
        name: Some(s_opt),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            args: vec![inner],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_some,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: inner,
                            offset: 4,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::Option,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(id)
        },
    };
    interns.intern_type(mk_opt(t_opt_u32, t_u32));
    interns.intern_type(mk_opt(t_opt_i32, t_i32));
    interns.intern_type(mk_opt(t_opt_plain, t_u16));
    interns.intern_type(mk_opt(t_opt_bad, t_u8));
    interns.intern_type(mk_opt(t_opt_inner, t_i16));
    interns.intern_type(TypeDescriptor {
        id: t_outer_struct,
        name: Some(s_wrap),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 77,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_wrap,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: t_opt_inner,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(t_outer_struct)
        },
    });
    interns.intern_type(mk_opt(t_opt_outer_struct, t_outer_struct));
    interns.intern_type(mk_opt(t_opt_jsval, t_jsval));

    let shared = Arc::new(interns);
    let mk_extern_caller = |name: &str, hash: u64, dest_ty: TypeId, bytes_id| {
        let jname = JsName::from(name);
        let id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: hash,
            },
            instantiation: 0,
        };
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: dest_ty,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Foreign {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 999,
                            },
                            symbol: s_ext,
                        },
                        arguments: Vec::new(),
                        destination: Place {
                            local: LocalId(1),
                            projection: Vec::new(),
                            ty: dest_ty,
                        },
                        target: Some(mires_object::jir::semantic::BlockId(1)),
                        unwind: Unwind::Continue,
                        semantic: CallSemantic::Host(HostPayload::Extern(bytes_id)),
                        track_caller: Default::default(),
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
        });
        let item = LinkItem {
            name: jname.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(
                    jname.clone(),
                    Some(id),
                ),
                body,
                mires_object::jir::origin::OriginTable::empty(StrId(0)),
                Arc::clone(&shared),
            ),
        };
        (jname, item)
    };

    let items = vec![
        mk_extern_caller("call_nullable_u32", 1, t_opt_u32, b_nullable),
        mk_extern_caller("call_nullable_i32", 2, t_opt_i32, b_nullable),
        mk_extern_caller("call_plain_u16", 3, t_opt_plain, b_plain),
        mk_extern_caller("call_bad_u8", 4, t_opt_bad, b_bad),
        mk_extern_caller("call_nullable_struct", 5, t_opt_outer_struct, b_nullable),
        mk_extern_caller("call_nullable_jsval", 6, t_opt_jsval, b_nullable),
    ];
    let mut table = BTreeMap::new();
    let mut reachable = Vec::new();
    for (name, item) in items {
        reachable.push(name.clone());
        table.insert(name, item);
    }
    let opts = Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let offered_set: BTreeSet<&str> = reachable.iter().map(JsName::as_str).collect();
    let items_by_id = super::scan::build_items_by_id(&table);
    let drop_glue_by_ty: BTreeMap<TypeId, &str> = BTreeMap::new();
    let part = super::partition_facts::scan_partition_repr_facts(
        &table,
        &reachable,
        &offered_set,
        &items_by_id,
        &drop_glue_by_ty,
        &opts,
    );
    let rt = super::partition_facts::PartitionReprFacts::from_wire_bytes(&part.to_wire_bytes())
        .expect("wire round-trip");
    let (thin_plan, _) = super::partition_facts::solve_repr_plans_from_partition_facts(
        &[&rt],
        &BTreeSet::new(),
        &opts,
    );
    let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);
    assert_eq!(
        thin_plan, plan,
        "ThinLTO partition facts must agree identically with whole-program enum_repr for #[js(nullable)]"
    );

    let expected_null_niche = Some(&SpecializedEnumRepr::NullNiche {
        none_variant: VariantIdx(0),
        some_variant: VariantIdx(1),
    });
    assert_eq!(
        plan.decisions.get(&t_opt_u32),
        expected_null_niche,
        "#[js(nullable)] Option<u32> must select NullNiche"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_i32),
        expected_null_niche,
        "#[js(nullable)] Option<i32> must select NullNiche"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_outer_struct),
        expected_null_niche,
        "#[js(nullable)] outer Option<OuterStruct> must select NullNiche"
    );
    assert!(
        !plan.decisions.contains_key(&t_opt_plain),
        "SOUNDNESS: ReturnKind::Plain Option<u16> must fail closed to Tag"
    );
    assert!(
        !plan.decisions.contains_key(&t_opt_bad),
        "SOUNDNESS: malformed extern descriptor Option<u8> must fail closed to Tag"
    );
    assert!(
        !plan.decisions.contains_key(&t_opt_inner),
        "SOUNDNESS: inner Option<i16> inside #[js(nullable)] Option<OuterStruct> must stay pinned to Tag"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_jsval),
        Some(&SpecializedEnumRepr::SentinelNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(0),
        }),
        "#[js(nullable)] Option<JsValue> selects SentinelNiche (never NullNiche, because JsValue may be null)"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers #[js(nullable)] Option<DomElement> SentinelNiche plus nested Option<Option<DomElement>>, raw export, and chunked fail-closed boundaries"
)]
fn nullable_extern_option_host_handle_sentinel_niche_and_fail_closed_boundaries() {
    use mires_marker_abi::descriptor::{Descriptor, JsOp, MemberRoot, ReturnKind};
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, Call, CallSemantic, Callee, FnBody,
        HostPayload, Local, LocalId, LocalRole, Place, Signature, Terminator, Unwind,
    };
    use mires_object::jir::types::{
        EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, PinnedBoundary,
        StructBoundaryKind, StructMeta, VariantDescriptor,
    };
    use std::num::NonZeroU64;

    let mut interns = Interns::new();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_opt = interns.intern_str("Option");
    let s_elem = interns.intern_str("DomElement");
    let s_ext = interns.intern_str("extern_offset_parent");

    let encoded = Descriptor {
        op: JsOp::Get {
            root: MemberRoot::Argument,
            return_kind: ReturnKind::Nullable,
        },
        name: "offsetParent".to_owned(),
        slots: BTreeMap::new(),
    }
    .encode();
    let ext_bytes = interns.intern_bytes(
        encoded
            .strip_prefix(mires_marker_abi::descriptor::PREFIX)
            .expect("descriptor prefix")
            .as_bytes(),
    );

    let nz4 = NonZeroU64::new(4).unwrap();
    let t_unit = TypeId(500);
    let t_host_elem = TypeId(501);
    let t_opt_elem = TypeId(502);
    let t_opt_elem_inner = TypeId(505);
    let t_opt_opt_elem = TypeId(503);
    let t_opt_elem_raw_export = TypeId(504);
    let t_internal_opt_opt_elem = TypeId(506);

    interns.intern_type(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(t_unit),
    });
    interns.intern_type(TypeDescriptor {
        id: t_host_elem,
        name: Some(s_elem),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 501,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_elem,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostAny,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(t_host_elem),
    });
    let mk_opt = |id: TypeId, inner: TypeId| TypeDescriptor {
        id,
        name: Some(s_opt),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            args: vec![inner],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_some,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: inner,
                            offset: 4,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::Option,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(id)
        },
    };
    interns.intern_type(mk_opt(t_opt_elem, t_host_elem));
    interns.intern_type(mk_opt(t_opt_elem_inner, t_host_elem));
    interns.intern_type(mk_opt(t_opt_opt_elem, t_opt_elem_inner));
    interns.intern_type(mk_opt(t_opt_elem_raw_export, t_host_elem));
    interns.intern_type(mk_opt(t_internal_opt_opt_elem, t_opt_elem));

    let shared = Arc::new(interns);
    let mk_extern_caller = |name: &str, hash: u64, dest_ty: TypeId| {
        let jname = JsName::from(name);
        let id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: hash,
            },
            instantiation: 0,
        };
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: dest_ty,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Foreign {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 999,
                            },
                            symbol: s_ext,
                        },
                        arguments: Vec::new(),
                        destination: Place {
                            local: LocalId(1),
                            projection: Vec::new(),
                            ty: dest_ty,
                        },
                        target: Some(mires_object::jir::semantic::BlockId(1)),
                        unwind: Unwind::Continue,
                        semantic: CallSemantic::Host(HostPayload::Extern(ext_bytes)),
                        track_caller: Default::default(),
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
        });
        let item = LinkItem {
            name: jname.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(
                    jname.clone(),
                    Some(id),
                ),
                body,
                mires_object::jir::origin::OriginTable::empty(StrId(0)),
                Arc::clone(&shared),
            ),
        };
        (jname, item)
    };

    let (n_nullable, i_nullable) = mk_extern_caller("nullable_dom_caller", 501, t_opt_elem);
    let (n_nested, i_nested) = mk_extern_caller("nullable_nested_dom_caller", 502, t_opt_opt_elem);
    let (n_internal_nested, i_internal_nested) = {
        let jname = JsName::from("internal_nested_opt_dom");
        let id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 504,
            },
            instantiation: 0,
        };
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: t_internal_opt_opt_elem,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
        });
        let item = LinkItem {
            name: jname.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "internal_nested_opt_dom".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(
                    jname.clone(),
                    Some(id),
                ),
                body,
                mires_object::jir::origin::OriginTable::empty(StrId(0)),
                Arc::clone(&shared),
            ),
        };
        (jname, item)
    };
    let (n_raw_exp, i_raw_exp) = {
        let jname = JsName::from("raw_export_opt_dom");
        let id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 503,
            },
            instantiation: 0,
        };
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: t_unit,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: t_opt_elem_raw_export,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![t_opt_elem_raw_export],
                result: t_unit,
                abi: AbiSignature::default(),
            },
        });
        let item = LinkItem {
            name: jname.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::exported("raw_export_opt_dom".into()),
            debug_path: "raw_export_opt_dom".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(
                    jname.clone(),
                    Some(id),
                ),
                body,
                mires_object::jir::origin::OriginTable::empty(StrId(0)),
                Arc::clone(&shared),
            ),
        };
        (jname, item)
    };

    let mut table = BTreeMap::new();
    let reachable = vec![
        n_nullable.clone(),
        n_nested.clone(),
        n_internal_nested.clone(),
        n_raw_exp.clone(),
    ];
    table.insert(n_nullable, i_nullable);
    table.insert(n_nested, i_nested);
    table.insert(n_internal_nested, i_internal_nested);
    table.insert(n_raw_exp.clone(), i_raw_exp);

    // Monolithic (sentinel available): `Option<DomElement>` -> SentinelNiche; nested
    // `Option<Option<DomElement>>` -> Tag (inner can inhabit `$sn`); raw export -> Tag.
    let opts = Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let mut table_mono = table.clone();
    let plan = specialize_table(
        &mut table_mono,
        &reachable,
        &reachable,
        &BTreeSet::new(),
        &opts,
    );
    assert_eq!(
        plan.decisions.get(&t_opt_elem),
        Some(&SpecializedEnumRepr::SentinelNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(0),
        }),
        "#[js(nullable)] Option<DomElement> must select SentinelNiche (never NullNiche)"
    );
    assert!(
        !plan.decisions.contains_key(&t_opt_elem_inner),
        "SOUNDNESS: inner Option<DomElement> inside #[js(nullable)] Option<Option<DomElement>> must stay pinned to Tag"
    );
    assert_eq!(
        plan.decisions.get(&t_opt_opt_elem),
        Some(&SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        }),
        "outer #[js(nullable)] Option<TaggedOption<DomElement>> may use NullNiche because its pinned Tag inner cannot be null"
    );
    assert_eq!(
        plan.decisions.get(&t_internal_opt_opt_elem),
        Some(&SpecializedEnumRepr::IntTag { fieldless: false }),
        "SOUNDNESS: internal Option<SentinelNiche Option<DomElement>> MUST NOT select NullNiche or SentinelNiche (inner inhabits both null and $sn)"
    );
    assert!(
        !plan.decisions.contains_key(&t_opt_elem_raw_export),
        "SOUNDNESS: raw Linkage::exported Option<DomElement> must stay Tag"
    );

    // Chunked ESM (`has_sentinel == false`): `Option<DomElement>` MUST fail closed to Tag!
    let mut table_chunked = table;
    table_chunked.get_mut(&n_raw_exp).unwrap().linkage =
        Linkage::exported("raw_export_opt_dom".into()).with_chunk("island".to_owned());
    let chunked_opts = opts.with_module(crate::opts::EsmConfig::default());
    let plan_chunked = specialize_table(
        &mut table_chunked,
        &reachable,
        &reachable,
        &BTreeSet::new(),
        &chunked_opts,
    );
    assert!(
        plan_chunked.sentinel_none.is_none(),
        "chunked ESM build must not allocate module-private sentinel"
    );
    assert!(
        !plan_chunked.decisions.contains_key(&t_opt_elem),
        "SOUNDNESS: chunked build (no module-private $sn) must fail closed to Tag for Option<DomElement>"
    );
}

#[test]
fn positional_keys_collapse_20_variant_closed_int_tag_enum_to_uniform_and_preserve_exported() {
    use crate::lower::js::value::{int_tag_shape, pad_uniform_int_tag_expr, IntTagShape, TAG};
    use mires_jsast::jsast;

    let mut interns = Interns::default();
    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_f64 = TypeId(3);
    let t_ast_closed = TypeId(4);
    let t_mut_ast_closed = TypeId(5);
    let t_ast_exported = TypeId(6);
    let t_ast_host = TypeId(7);

    interns.types.insert(unit_desc(t_unit));
    interns.types.insert(u32_desc(t_u32));
    interns.types.insert(TypeDescriptor {
        id: t_f64,
        name: None,
        kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_f64),
    });

    let mk_20_variant_ast = |interns: &mut Interns,
                             id: TypeId,
                             local_hash: u64,
                             boundary: PinnedBoundary|
     -> TypeDescriptor {
        let mut variants = IndexVec::new();
        for vi in 0u32..20 {
            let vname = interns.intern_str(&format!("NodeV{vi}"));
            let mut fields = IndexVec::new();
            if vi == 0 {
                // Unit variant.
            } else if vi == 1 {
                // Variant with a ZST field originally named `_0` before a non-ZST field.
                let k_zst = interns.intern_str("_0");
                let k_val = interns.intern_str("ident_name");
                fields.push(FieldDescriptor {
                    key: FieldKey::Name(k_zst),
                    ty: t_unit,
                    offset: 4,
                });
                fields.push(FieldDescriptor {
                    key: FieldKey::Name(k_val),
                    ty: t_u32,
                    offset: 4,
                });
            } else if vi == 2 {
                // Variant with an f64 payload at slot 0 (isolated to `_0$f` by float split).
                let k_num = interns.intern_str("float_val");
                let k_raw = interns.intern_str("raw_span");
                fields.push(FieldDescriptor {
                    key: FieldKey::Name(k_num),
                    ty: t_f64,
                    offset: 8,
                });
                fields.push(FieldDescriptor {
                    key: FieldKey::Name(k_raw),
                    ty: t_u32,
                    offset: 16,
                });
            } else {
                // 1..=4 uniquely named fields per variant (>40 distinct Rust field names total).
                let n_fields = ((vi - 3) % 4) + 1;
                for fi in 0..n_fields {
                    let fname = interns.intern_str(&format!("v{vi}_field_{fi}"));
                    fields.push(FieldDescriptor {
                        key: FieldKey::Name(fname),
                        ty: t_u32,
                        offset: 4 + u64::from(fi) * 4,
                    });
                }
            }
            variants.push(VariantDescriptor {
                name: vname,
                fields,
                logical_discr: i128::from(vi),
            });
        }
        let mut js = base_facts(id);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary,
                kind: AdtKind::Enum {
                    variants,
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
            js,
        }
    };

    let d_closed = mk_20_variant_ast(&mut interns, t_ast_closed, 901, PinnedBoundary::None);
    let d_exported = mk_20_variant_ast(&mut interns, t_ast_exported, 902, PinnedBoundary::None);
    let d_host = mk_20_variant_ast(&mut interns, t_ast_host, 903, PinnedBoundary::Host);
    interns.types.insert(d_closed);
    interns.types.insert(d_exported);
    interns.types.insert(d_host);

    let mut mut_ref_js = base_facts(t_mut_ast_closed);
    mut_ref_js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(TypeDescriptor {
        id: t_mut_ast_closed,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_ast_closed,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mut_ref_js,
    });

    let shared = Arc::new(interns);
    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut item_internal = dummy_item("use_closed_ast", Arc::clone(&shared), t_ast_closed, false);
    if let Some(Body::Function(f)) = item_internal.jir.body_mut() {
        f.item.definition.local_hash = 910;
    }
    let mut item_exported = dummy_item(
        "use_exported_ast",
        Arc::clone(&shared),
        t_ast_exported,
        true,
    );
    if let Some(Body::Function(f)) = item_exported.jir.body_mut() {
        f.item.definition.local_hash = 911;
    }
    let mut item_host = dummy_item("use_host_ast", Arc::clone(&shared), t_ast_host, false);
    if let Some(Body::Function(f)) = item_host.jir.body_mut() {
        f.item.definition.local_hash = 912;
    }
    let n_int = item_internal.name.clone();
    let n_exp = item_exported.name.clone();
    let n_host = item_host.name.clone();
    table.insert(n_int.clone(), item_internal);
    table.insert(n_exp.clone(), item_exported);
    table.insert(n_host.clone(), item_host);

    let reachable = vec![n_int.clone(), n_exp, n_host];
    let opts = crate::opts::Opts::for_profile(Profile::ReleaseSpeed);
    let plan = specialize_table(&mut table, &reachable, &reachable, &BTreeSet::new(), &opts);

    assert_eq!(
        plan.decisions.get(&t_ast_closed),
        Some(&SpecializedEnumRepr::IntTag { fieldless: false })
    );
    assert!(
        !plan.decisions.contains_key(&t_ast_exported),
        "exported enum must stay pinned to Tag"
    );
    assert!(
        !plan.decisions.contains_key(&t_ast_host),
        "host-boundary enum must stay pinned to Tag"
    );

    let rewritten = table[&n_int].jir.interns().expect("rewritten interns");
    let shape = int_tag_shape(&rewritten.types, rewritten, t_ast_closed);
    let Some(IntTagShape::Uniform(keys)) = shape else {
        panic!("20-variant closed IntTag enum must collapse to Uniform shape, got: {shape:?}");
    };
    // Max 4 non-ZST fields (`_0..=_3`) + 1 float-isolated `_0$f` = 5 payload keys (<= max_fields + 1).
    assert!(
        keys.len() <= 5,
        "expected <= max_fields + 1 payload keys, got {keys:?}"
    );
    assert!(
        keys.contains(&"_0".to_owned())
            && keys.contains(&"_1".to_owned())
            && keys.contains(&"_2".to_owned())
            && keys.contains(&"_3".to_owned()),
        "expected positional keys _0..=_3, got {keys:?}"
    );

    // Verify variant 1's ZST `_0` was shifted to `_z0` and does not collide with non-ZST `_0`.
    let v1_fields = &rewritten.types.variants(t_ast_closed)[1].fields;
    assert_eq!(
        crate::lower::js::value::key_name(rewritten, v1_fields[FieldIdx(0)].key).as_deref(),
        Some("_z0")
    );
    assert_eq!(
        crate::lower::js::value::key_name(rewritten, v1_fields[FieldIdx(1)].key).as_deref(),
        Some("_0")
    );

    // Verify literal padding produces identical key sequence across unit and payload variants.
    let lit_unit = pad_uniform_int_tag_expr(
        &rewritten.types,
        rewritten,
        t_ast_closed,
        jsast::object_of(vec![(TAG, jsast::num(0.0))]),
    );
    let lit_v6 = pad_uniform_int_tag_expr(
        &rewritten.types,
        rewritten,
        t_ast_closed,
        jsast::object_of(vec![
            (TAG, jsast::num(6.0)),
            ("_0", jsast::id("a")),
            ("_1", jsast::id("b")),
            ("_2", jsast::id("c")),
            ("_3", jsast::id("d")),
        ]),
    );
    let (jsast::Expr::Object(e0), jsast::Expr::Object(e6)) = (&lit_unit, &lit_v6) else {
        panic!("expected padded object literals");
    };
    let k0: Vec<&str> = e0.iter().map(|(k, _)| k.as_str()).collect();
    let k6: Vec<&str> = e6.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(k0, k6, "all 20 variants must share one exact key order");
    assert_eq!(k0.len(), 1 + keys.len());

    // Verify in-place overwrite (`*dst = val`) lowers to straight-line Uniform writes with zero
    // `delete` and zero `__rt.overwrite`.
    let ow_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 999,
        },
        instantiation: 0,
    };
    let ow_sig = Signature {
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
        arguments: vec![t_mut_ast_closed, t_ast_closed],
        result: t_unit,
    };
    let mut b = mires_jir_ssa::repr::FuncBuilder::new(ow_item, ow_sig.clone());
    let entry = mires_jir_ssa::repr::FuncBuilder::ENTRY;
    let p_dst = b.param(t_mut_ast_closed, mires_object::jir::OriginId(0));
    let p_val = b.param(t_ast_closed, mires_object::jir::OriginId(0));
    b.effect(
        entry,
        mires_jir_ssa::repr::OpKind::StoreThrough {
            ptr: p_dst,
            v: p_val,
        },
        mires_object::jir::OriginId(0),
    );
    b.terminate(entry, mires_jir_ssa::repr::RTerm::Return(None));
    let ow_func = b.finish();
    let verified = ow_func
        .into_verified::<mires_jir_ssa::repr::PreAbi>(&rewritten.types)
        .expect("overwrite func verifies")
        .into_abi_rewritten_unchanged();
    let ow_name = JsName::new("overwrite_20_variant_ast".to_owned());
    let ow_summary = mires_object::jir::summary::ItemSummary::synthetic_available(
        ow_name.clone(),
        Some(ow_item),
    );
    let ow_dummy_body = Body::Function(FnBody {
        item: ow_item,
        signature: ow_sig,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
    });
    let origins = mires_object::jir::origin::OriginTable::empty(StrId(0));
    let heap = crate::analysis::heap::HeapPlan::default();
    let items_idx = crate::lower::js::host::ItemIndex::default();
    let vtables_idx = crate::lower::js::unsize::VtableIndex::default();
    let plans = crate::lower::WholeProgramPlans {
        items: &items_idx,
        drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
        vtables: &vtables_idx,
        byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
        heap: &heap,
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let lower_in = crate::lower::LowerInput {
        name: &ow_name,
        body: crate::item::BodyRef::Decoded(&ow_dummy_body),
        origins: Some(&origins),
        interns: rewritten,
        table: &rewritten.types,
        summary: &ow_summary,
        opts: &opts,
        str_repr: crate::lower::StrWireRepr::HostUtf16,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        origin_object: None,
        plans: &plans,
        ascii: None,
    };
    let lowered = crate::lower::lower_func_probe(&lower_in, &verified).expect("lowers overwrite");
    let ow_js = jsast::stmt_to_string(&lowered.decl);
    assert!(
        !ow_js.contains("delete")
            && !ow_js.contains("__rt.overwrite")
            && !ow_js.contains("copy_from")
            && !ow_js.contains("switch"),
        "Uniform positional 20-variant overwrite must emit straight-line property copies with zero delete/overwrite/switch:\n{ow_js}"
    );
    assert!(
        ow_js.contains(".TAG") && ow_js.contains("._0") && ow_js.contains("._3"),
        "expected positional property assignments in overwrite JS:\n{ow_js}"
    );

    // Negative controls: exported and host-boundary 20-variant enums preserve original field names.
    for (label, ty) in [("exported", t_ast_exported), ("host", t_ast_host)] {
        let v3_f0 = rewritten.types.variants(ty)[3].fields[FieldIdx(0)].key;
        assert_eq!(
            crate::lower::js::value::key_name(rewritten, v3_f0).as_deref(),
            Some("v3_field_0"),
            "{label} enum must preserve original Rust field name"
        );
    }
}
