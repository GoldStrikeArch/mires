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

    assert_eq!(
        plan.decisions.get(&t_entry),
        Some(&SpecializedEnumRepr::IntTag { fieldless: false }),
        "internal payload enum behind opaque runtime/host_try/futurepromise/dead-branch must get IntTag"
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
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: t_u32,
                    offset: 4,
                }]),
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
    let s_f0 = interns.intern_str("f0");
    let s_f1 = interns.intern_str("f1");
    let s_p0 = interns.intern_str("_0");
    let t_u32 = TypeId(10);
    let t_payload = TypeId(11);
    let t_big = TypeId(12);
    interns.intern_type(u32_desc(t_u32));

    let payload_fields = vec![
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
    ];
    let mut payload_js = base_facts(t_payload);
    payload_js.is_indirect = true;
    payload_js.needs_clone = true;
    interns.intern_type(TypeDescriptor {
        id: t_payload,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 500,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_f0,
                fields: IndexVec::from(payload_fields),
                meta: StructMeta::default(),
            },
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
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_u32,
                                offset: 4,
                            }]),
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
