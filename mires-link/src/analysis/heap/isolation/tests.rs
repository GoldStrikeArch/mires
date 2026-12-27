use super::dyn_bytes::{func_has_unsized_dyn_byte_access, is_tier_a_byte_retype_cast};
use super::*;
use crate::item::{JsName, LinkItem};
use crate::opts::Opts;
use mires_jir_ssa::repr::{OpKind, RCallee, RTerm, Root, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{CallSemantic, CastKind, DefinitionId};
use mires_object::jir::types::{AdtKind, IntWidth, TypeId, TypeKind, TypeTable};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::{
    analyze_reachable_with_str_prov_and_pod_flat_ex, HeapAnalysisInput, TypedHeapMode,
};
use crate::item::{AllocatorProvider, ItemKind, LinkJir};
use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};
use mires_jir_ssa::repr::{Carrier, Op, RBlock, ValueDef};
use mires_object::index_vec::IndexVec;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{AbiSignature, Body, BodySemantic, FnBody, ItemId, Signature};
use mires_object::jir::types::{
    EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, JsFacts, JsShape, LayoutFacts,
    NominalAbi, PinnedBoundary, PointerForm, StructMeta, TypeDescriptor, VariantDescriptor,
    WireEnumRepr,
};
use mires_object::object::Linkage;

fn make_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
    let id = TypeId(id);
    let shape = if let TypeKind::Integer { signed, width } = kind {
        JsShape::Int(IntFacts { signed, width })
    } else {
        JsShape::Plain
    };
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
        js: JsFacts {
            is_indirect,
            needs_clone: is_indirect,
            shape,
            ..JsFacts::plain(id)
        },
    }
}

fn ptr_desc(id: u128, pointee: TypeId, form: PointerForm) -> TypeDescriptor {
    let mut d = make_desc(
        id,
        TypeKind::RawPointer {
            pointee,
            mutable: true,
        },
        4,
        false,
    );
    d.js.shape = JsShape::Pointer(form);
    d
}

#[test]
fn tier_a_byte_retype_allows_one_byte_to_u8_and_pod_flat_while_failing_closed_on_bool_retype() {
    let mut table = TypeTable::default();
    let u8_ty = TypeId(1);
    let i8_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let enum1_ty = TypeId(4);
    let ind_byte_ty = TypeId(5);
    let pod_ty = TypeId(6);
    let non_pod_ty = TypeId(7);
    let dyn_ty = TypeId(8);
    let slice_bool_ty = TypeId(9);
    let u32_ty = TypeId(10);

    table.insert(make_desc(
        u8_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    table.insert(make_desc(
        i8_ty.0,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    table.insert(make_desc(bool_ty.0, TypeKind::Bool, 1, false));
    table.insert(make_desc(
        u32_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));

    let mut enum1 = make_desc(
        enum1_ty.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 100,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: mires_object::jir::StrId(0),
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: mires_object::jir::StrId(0),
                        logical_discr: 1,
                        fields: IndexVec::new(),
                    },
                ]),
                meta: EnumMeta::default(),
            },
        },
        1,
        false,
    );
    enum1.js.shape = JsShape::Enum(WireEnumRepr::Number {
        width: IntWidth::W8,
        signed: false,
    });
    table.insert(enum1);

    table.insert(make_desc(
        ind_byte_ty.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 101,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: u8_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        1,
        true,
    ));

    table.insert(make_desc(
        pod_ty.0,
        TypeKind::Tuple(vec![u8_ty, u8_ty, u8_ty, u8_ty]),
        4,
        true,
    ));
    table.insert(make_desc(
        non_pod_ty.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 102,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    table.insert(TypeDescriptor {
        id: dyn_ty,
        name: None,
        kind: TypeKind::Dynamic {
            principal: None,
            auto: Vec::new(),
        },
        layout: LayoutFacts::unknown(false),
        js: JsFacts::plain(dyn_ty),
    });
    table.insert(TypeDescriptor {
        id: slice_bool_ty,
        name: None,
        kind: TypeKind::Slice(bool_ty),
        layout: LayoutFacts::unknown(false),
        js: JsFacts::plain(slice_bool_ty),
    });

    let p_u8 = TypeId(20);
    let p_i8 = TypeId(21);
    let p_bool = TypeId(22);
    let p_enum1 = TypeId(23);
    let p_ind_byte = TypeId(24);
    let p_pod = TypeId(25);
    let p_non_pod = TypeId(26);
    let p_dyn = TypeId(27);
    let p_slice_bool = TypeId(28);
    for (id, pt, form) in [
        (p_u8.0, u8_ty, PointerForm::Slot),
        (p_i8.0, i8_ty, PointerForm::Slot),
        (p_bool.0, bool_ty, PointerForm::Slot),
        (p_enum1.0, enum1_ty, PointerForm::Slot),
        (p_ind_byte.0, ind_byte_ty, PointerForm::Slot),
        (p_pod.0, pod_ty, PointerForm::Slot),
        (p_non_pod.0, non_pod_ty, PointerForm::Slot),
        (p_dyn.0, dyn_ty, PointerForm::FatDyn),
        (p_slice_bool.0, slice_bool_ty, PointerForm::FatSlice),
    ] {
        table.insert(ptr_desc(id, pt, form));
    }

    let mut layouts = BTreeMap::new();
    layouts.insert(
        pod_ty,
        PodFlatLayout {
            elem: PodFlatElem::U8,
            len: 4,
            depth: 1,
            fields: (0..4)
                .map(|offset| PodFlatFieldKind::ByteLeaf { offset })
                .collect(),
            nested_pod_flat: Vec::new(),
        },
    );
    let pod_flat = PodFlatPlan::from_layouts(layouts);

    // `Box<bool>::drop`, `Box<[bool]>::drop`, `Box<Enum1>::drop`, `Box<dyn Trait>::drop` cast
    // `*mut T -> *mut u8` (identity in `cast.rs`, never `__rt.retype`).
    for (from, to, label) in [
        (p_bool, p_u8, "*mut bool -> *mut u8"),
        (p_slice_bool, p_u8, "*mut [bool] -> *mut u8"),
        (p_enum1, p_u8, "*mut Enum1 -> *mut u8"),
        (p_dyn, p_u8, "*mut dyn Trait -> *mut u8"),
        (p_u8, p_i8, "*mut u8 -> *mut i8"),
        (p_u8, p_pod, "*mut u8 -> *mut PodFlat"),
        (p_pod, p_u8, "*mut PodFlat -> *mut u8"),
        (p_pod, p_i8, "*mut PodFlat -> *mut i8"),
    ] {
        assert!(
            !is_tier_a_byte_retype_cast(&table, Some(&pod_flat), CastKind::PtrToPtr, from, to),
            "{label} must NOT trigger byte retype cast"
        );
    }

    // Fail-closed: casts that actually emit `__rt.retype` / `__rt.unscale_1_ind` / `__rt.unscale`.
    for (from, to, label) in [
        (p_u8, p_bool, "*mut u8 -> *mut bool"),
        (p_u8, p_enum1, "*mut u8 -> *mut Enum1"),
        (p_u8, p_ind_byte, "*mut u8 -> *mut IndirectByteStruct"),
        (p_pod, p_bool, "*mut PodFlat -> *mut bool"),
        (p_pod, p_non_pod, "*mut PodFlat -> *mut NonPodStruct"),
    ] {
        assert!(
            is_tier_a_byte_retype_cast(&table, Some(&pod_flat), CastKind::PtrToPtr, from, to),
            "{label} MUST trigger byte retype cast fail-closed"
        );
    }
}

fn build_box_drop_interns() -> (Interns, TypeId, TypeId, TypeId, TypeId, TypeId, TypeId) {
    let mut interns = Interns::default();
    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let enum1_ty = TypeId(4);
    let slice_bool_ty = TypeId(5);
    let dyn_ty = TypeId(6);
    let p_u8 = TypeId(10);
    let p_enum1 = TypeId(11);
    let p_slice_bool = TypeId(12);
    let p_dyn = TypeId(13);
    let p_bool = TypeId(14);

    interns.types.insert(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, false).js,
    });
    interns.types.insert(make_desc(
        u8_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns
        .types
        .insert(make_desc(bool_ty.0, TypeKind::Bool, 1, false));
    let mut enum1 = make_desc(
        enum1_ty.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 200,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: mires_object::jir::StrId(0),
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: mires_object::jir::StrId(0),
                        logical_discr: 1,
                        fields: IndexVec::new(),
                    },
                ]),
                meta: EnumMeta::default(),
            },
        },
        1,
        false,
    );
    enum1.js.shape = JsShape::Enum(WireEnumRepr::Number {
        width: IntWidth::W8,
        signed: false,
    });
    interns.types.insert(enum1);
    interns.types.insert(TypeDescriptor {
        id: slice_bool_ty,
        name: None,
        kind: TypeKind::Slice(bool_ty),
        layout: LayoutFacts::unknown(false),
        js: JsFacts::plain(slice_bool_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: dyn_ty,
        name: None,
        kind: TypeKind::Dynamic {
            principal: None,
            auto: Vec::new(),
        },
        layout: LayoutFacts::unknown(false),
        js: JsFacts::plain(dyn_ty),
    });
    for (id, pt, form) in [
        (p_u8.0, u8_ty, PointerForm::Slot),
        (p_enum1.0, enum1_ty, PointerForm::Slot),
        (p_slice_bool.0, slice_bool_ty, PointerForm::FatSlice),
        (p_dyn.0, dyn_ty, PointerForm::FatDyn),
        (p_bool.0, bool_ty, PointerForm::Slot),
    ] {
        interns.types.insert(ptr_desc(id, pt, form));
    }
    (interns, unit_ty, p_u8, p_enum1, p_slice_bool, p_dyn, p_bool)
}

#[test]
fn box_drop_on_one_byte_enum_slice_bool_and_dyn_keeps_tier_a_and_native_vec() {
    let build_case = |retype_into_bool: bool| {
        let (mut interns, unit_ty, p_u8, p_enum1, p_slice_bool, p_dyn, p_bool) =
            build_box_drop_interns();
        let dealloc_str = interns.intern_str("mires_typed_dealloc_raw");
        let dealloc_item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 1,
            },
            instantiation: 0,
        };

        let mut values = IndexVec::new();
        let v_enum = values.push(ValueDef {
            ty: p_enum1,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        let v_slice = values.push(ValueDef {
            ty: p_slice_bool,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        let v_dyn = values.push(ValueDef {
            ty: p_dyn,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        let v_u8_a = values.push(ValueDef {
            ty: p_u8,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        let v_u8_b = values.push(ValueDef {
            ty: p_u8,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        let v_u8_c = values.push(ValueDef {
            ty: p_u8,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        let mut ops = vec![
            Op {
                result: Some(v_u8_a),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: v_enum,
                    from: p_enum1,
                    to: p_u8,
                },
            },
            Op {
                result: Some(v_u8_b),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: v_slice,
                    from: p_slice_bool,
                    to: p_u8,
                },
            },
            Op {
                result: Some(v_u8_c),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: v_dyn,
                    from: p_dyn,
                    to: p_u8,
                },
            },
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: dealloc_item,
                        link_name: dealloc_str,
                    },
                    args: vec![v_u8_a],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
                },
            },
        ];
        if retype_into_bool {
            let v_retyped = values.push(ValueDef {
                ty: p_bool,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            ops.push(Op {
                result: Some(v_retyped),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: v_u8_a,
                    from: p_u8,
                    to: p_bool,
                },
            });
        }

        let entry_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 10,
            },
            instantiation: 0,
        };
        let sig = Signature {
            arguments: vec![p_enum1, p_slice_bool, p_dyn],
            result: unit_ty,
            abi: AbiSignature::default(),
        };
        let mut blocks = IndexVec::new();
        blocks.push(RBlock {
            params: vec![v_enum, v_slice, v_dyn],
            plain_ops: ops,
            term: RTerm::Return(None),
        });
        let func = Func {
            item: entry_item,
            sig: sig.clone(),
            values,
            cells: IndexVec::new(),
            blocks,
        };

        let name = JsName::new("box_drop_root".to_owned());
        let body = Body::Function(FnBody {
            item: entry_item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let linkage = Linkage::rooted(name.clone());
        let summary =
            crate::jir::summary::ItemSummary::synthetic_available(name.clone(), Some(entry_item))
                .with_kind(ItemKind::Fn)
                .with_linkage(linkage.clone());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
            std::sync::Arc::new(interns),
        );
        let mut table = BTreeMap::new();
        table.insert(
            name.clone(),
            LinkItem {
                name: name.clone(),
                kind: ItemKind::Fn,
                crate_name: "alloc".to_owned(),
                debug_path: "alloc::boxed::Box::drop".to_owned(),
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Default,
                jir,
            },
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(name.clone(), Ok(func));
        let native_bodies: BTreeMap<JsName, crate::plan::native_types::NativeBody> =
            BTreeMap::new();
        let opts = Opts::default()
            .with_optimized()
            .with_roots(vec![name.as_str().to_owned()]);
        analyze_reachable_with_str_prov_and_pod_flat_ex(HeapAnalysisInput {
            table: &table,
            funcs: &funcs,
            native_bodies: &native_bodies,
            opts: &opts,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            fat_str: false,
            string_provenance_observed: false,
            pod_flat: None,
        })
    };

    let clean = build_case(false);
    assert!(
        clean.plan.typed_heap_enabled(),
        "Box<Enum1|bool|[bool]|dyn>::drop must keep typed_heap_enabled"
    );
    assert_eq!(clean.plan.typed_heap_mode(), TypedHeapMode::Unregistered);
    assert!(
        clean.plan.native_vec_enabled(),
        "Box<Enum1|bool|[bool]|dyn>::drop must keep native_vec_enabled"
    );

    let retyped = build_case(true);
    assert_ne!(
        retyped.plan.typed_heap_mode(),
        TypedHeapMode::Unregistered,
        "*mut u8 -> *mut bool with Top provenance must NOT stay Unregistered"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "four-case Tier-A isolation fixture test constructing full JIR tables inline"
)]
fn vec_from_raw_parts_and_non_mutating_expose_transmute_preserve_tier_a_and_fail_closed() {
    use crate::analysis::heap::HeapPlan;
    use mires_object::jir::semantic::ConstTree;

    #[derive(Clone, Copy)]
    enum Case {
        TierABoxNew,
        RawAlloc,
        NonMutatingExposeTransmute,
        DerefedTransmute,
    }

    let run_case = |case: Case| {
        let mut interns = Interns::new();
        let s_raw_tbl = interns.intern_str("RawTbl");
        let s_ptr_fld = interns.intern_str("ptr");
        let s_cap_fld = interns.intern_str("cap");
        let s_arc_inner = interns.intern_str("ArcInner");
        let s_strong = interns.intern_str("strong");
        let s_data = interns.intern_str("data");
        let s_alloc = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
        let s_dealloc = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");
        let s_box_new = interns.intern_str("alloc$alloc$mires_box_new$h1");
        let s_from_raw = interns.intern_str("alloc$vec$mires_vec_from_raw_parts$h1");

        let unit_ty = TypeId(1);
        let u8_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let ptr_u8 = TypeId(4);
        let raw_tbl_ty = TypeId(5);
        let ptr_raw_tbl = TypeId(6);
        let arc_inner_ty = TypeId(7);
        let ptr_arc_inner = TypeId(8);
        let raw_tbl_def = DefinitionId {
            crate_id: 50,
            local_hash: 100,
        };
        let arc_inner_def = DefinitionId {
            crate_id: 50,
            local_hash: 101,
        };

        let mut raw_tbl_desc = make_desc(
            raw_tbl_ty.0,
            TypeKind::Adt {
                def: raw_tbl_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_raw_tbl,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr_fld),
                            ty: ptr_u8,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_cap_fld),
                            ty: u32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        );
        raw_tbl_desc.name = Some(s_raw_tbl);

        let mut arc_inner_desc = make_desc(
            arc_inner_ty.0,
            TypeKind::Adt {
                def: arc_inner_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_arc_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_data),
                            ty: raw_tbl_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        );
        arc_inner_desc.name = Some(s_arc_inner);

        let mut ptr_u8_desc = make_desc(
            ptr_u8.0,
            TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: true,
            },
            4,
            false,
        );
        ptr_u8_desc.js.shape = JsShape::Pointer(PointerForm::Slot);

        let mut ptr_raw_tbl_desc = make_desc(
            ptr_raw_tbl.0,
            TypeKind::RawPointer {
                pointee: raw_tbl_ty,
                mutable: false,
            },
            4,
            false,
        );
        ptr_raw_tbl_desc.js.shape = JsShape::Pointer(PointerForm::Slot);

        let mut ptr_arc_inner_desc = make_desc(
            ptr_arc_inner.0,
            TypeKind::RawPointer {
                pointee: arc_inner_ty,
                mutable: false,
            },
            4,
            false,
        );
        ptr_arc_inner_desc.js.shape = JsShape::Pointer(PointerForm::Slot);

        let types = TypeTable::from_vec(vec![
            make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, false),
            make_desc(
                u8_ty.0,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                1,
                false,
            ),
            make_desc(
                u32_ty.0,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
                false,
            ),
            ptr_u8_desc,
            raw_tbl_desc,
            ptr_raw_tbl_desc,
            arc_inner_desc,
            ptr_arc_inner_desc,
        ]);
        interns.types = types;

        let vdef = |ty: TypeId| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };

        let mut ops = vec![
            // v0 = const 16u32, v1 = const 8u32
            Op {
                result: Some(ValueId(0)),
                origin: OriginId(0),
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: 16,
                    width: IntWidth::W32,
                }),
            },
            Op {
                result: Some(ValueId(1)),
                origin: OriginId(0),
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: 8,
                    width: IntWidth::W32,
                }),
            },
            // v2 = __rust_alloc(16, 8) -> *mut u8
            Op {
                result: Some(ValueId(2)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 1,
                        },
                        symbol: s_alloc,
                    },
                    args: vec![ValueId(0), ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
            // v3 = RawTbl { ptr: v2, cap: v0 }
            Op {
                result: Some(ValueId(3)),
                origin: OriginId(0),
                kind: OpKind::Aggregate {
                    ty: raw_tbl_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(2), ValueId(0)],
                },
            },
            // v4 = v3.ptr
            Op {
                result: Some(ValueId(4)),
                origin: OriginId(0),
                kind: OpKind::Field {
                    base: ValueId(3),
                    variant: None,
                    field: 0,
                },
            },
            // __rust_dealloc(v4, 16, 8)
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 2,
                        },
                        symbol: s_dealloc,
                    },
                    args: vec![ValueId(4), ValueId(0), ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
        ];
        let mut values = vec![
            vdef(u32_ty),
            vdef(u32_ty),
            vdef(ptr_u8),
            vdef(raw_tbl_ty),
            vdef(ptr_u8),
        ];

        match case {
            Case::TierABoxNew => {
                // v5 = BoxNew(v0) -> *mut u8, then NativeVecFromRawParts(v5, v0, v0)
                ops.push(Op {
                    result: Some(ValueId(5)),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 10,
                                },
                                instantiation: 0,
                            },
                            link_name: s_box_new,
                        },
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                    },
                });
                ops.push(Op {
                    result: Some(ValueId(6)),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 11,
                                },
                                instantiation: 0,
                            },
                            link_name: s_from_raw,
                        },
                        args: vec![ValueId(5), ValueId(0), ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecFromRawParts),
                    },
                });
                values.push(vdef(ptr_u8));
                values.push(vdef(unit_ty));
            }
            Case::RawAlloc => {
                // NativeVecFromRawParts(v2 [from __rust_alloc], v0, v0) => MUST fail closed
                ops.push(Op {
                    result: Some(ValueId(5)),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 11,
                                },
                                instantiation: 0,
                            },
                            link_name: s_from_raw,
                        },
                        args: vec![ValueId(2), ValueId(0), ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecFromRawParts),
                    },
                });
                values.push(vdef(unit_ty));
            }
            Case::NonMutatingExposeTransmute | Case::DerefedTransmute => {
                // v5 = ArcInner { strong: v0, data: v3 }, v6 = &raw const v5,
                // v7 = Transmute(*const ArcInner -> *const RawTbl)
                ops.push(Op {
                    result: Some(ValueId(5)),
                    origin: OriginId(0),
                    kind: OpKind::Aggregate {
                        ty: arc_inner_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(0), ValueId(3)],
                    },
                });
                ops.push(Op {
                    result: Some(ValueId(6)),
                    origin: OriginId(0),
                    kind: OpKind::RawView {
                        root: Root::Value(ValueId(5)),
                        path: Vec::new(),
                        mutable: false,
                    },
                });
                ops.push(Op {
                    result: Some(ValueId(7)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(6),
                        from: ptr_arc_inner,
                        to: ptr_raw_tbl,
                    },
                });
                values.push(vdef(arc_inner_ty));
                values.push(vdef(ptr_arc_inner));
                values.push(vdef(ptr_raw_tbl));
                if matches!(case, Case::NonMutatingExposeTransmute) {
                    // v8 = v7 as usize (pure PointerExposeProvenance)
                    ops.push(Op {
                        result: Some(ValueId(8)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(7),
                            from: ptr_raw_tbl,
                            to: u32_ty,
                        },
                    });
                    values.push(vdef(u32_ty));
                } else {
                    // v8 = *v7 (dereference of punned *const RawTbl => MUST fail closed)
                    ops.push(Op {
                        result: Some(ValueId(8)),
                        origin: OriginId(0),
                        kind: OpKind::Deref(ValueId(7)),
                    });
                    values.push(vdef(raw_tbl_ty));
                }
            }
        }

        let entry_item = ItemId {
            definition: DefinitionId {
                crate_id: 50,
                local_hash: 200,
            },
            instantiation: 0,
        };
        let sig = Signature {
            arguments: Vec::new(),
            result: unit_ty,
            abi: AbiSignature::default(),
        };
        let func = Func {
            item: entry_item,
            sig: sig.clone(),
            cells: IndexVec::new(),
            values: IndexVec::from(values),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: ops,
                term: RTerm::Return(None),
            }]),
        };

        let name = JsName::new("entry".to_owned());
        let body = Body::Function(FnBody {
            item: entry_item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let linkage = Linkage::rooted(name.clone());
        let summary =
            crate::jir::summary::ItemSummary::synthetic_available(name.clone(), Some(entry_item))
                .with_kind(ItemKind::Fn)
                .with_linkage(linkage.clone());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
            std::sync::Arc::new(interns.clone()),
        );
        let mut table = BTreeMap::new();
        table.insert(
            name.clone(),
            LinkItem {
                name: name.clone(),
                kind: ItemKind::Fn,
                crate_name: "app".to_owned(),
                debug_path: "app::entry".to_owned(),
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Default,
                jir,
            },
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(name.clone(), Ok(func));
        let native_bodies = BTreeMap::new();
        let opts = Opts::default()
            .with_optimized()
            .with_roots(vec![name.as_str().to_owned()]);
        let analysis = analyze_reachable_with_str_prov_and_pod_flat_ex(HeapAnalysisInput {
            table: &table,
            funcs: &funcs,
            native_bodies: &native_bodies,
            opts: &opts,
            byte_views: ByteViewPlan::RawByteDerefs,
            fat_str: false,
            string_provenance_observed: false,
            pod_flat: None,
        });
        (
            analysis,
            interns,
            raw_tbl_def,
            arc_inner_def,
            raw_tbl_ty,
            arc_inner_ty,
            u32_ty,
        )
    };

    let (tier_a, interns, raw_tbl_def, _arc_def, raw_tbl_ty, arc_inner_ty, u32_ty) =
        run_case(Case::TierABoxNew);
    assert!(
        tier_a.plan.typed_heap_enabled() && tier_a.plan.native_vec_enabled(),
        "Vec::from_raw_parts receiving BoxNew alongside isolated RawTbl must preserve Tier-A"
    );
    let (raw_fail, ..) = run_case(Case::RawAlloc);
    assert!(
        !raw_fail.plan.typed_heap_enabled() && !raw_fail.plan.native_vec_enabled(),
        "Vec::from_raw_parts receiving __rust_alloc must fail closed"
    );
    let (expose_ok, ..) = run_case(Case::NonMutatingExposeTransmute);
    assert!(
        expose_ok.plan.typed_heap_enabled(),
        "non-mutating Transmute + PointerExposeProvenance must preserve Tier-A"
    );
    let (deref_fail, ..) = run_case(Case::DerefedTransmute);
    assert!(
        !deref_fail.plan.typed_heap_enabled(),
        "dereferenced Transmute into isolated ADT must fail closed"
    );

    // Verify `ty_needs_field_box_tracking` distinguishes boxed, nested-boxed, and unboxed ADTs.
    let mut plan = HeapPlan::default()
        .with_no_boxes()
        .with_boxed_defs(TrackedSet::Exact(BTreeSet::from([raw_tbl_def])));
    assert!(plan.ty_needs_field_box_tracking(&interns.types, raw_tbl_ty));
    assert!(
        plan.ty_needs_field_box_tracking(&interns.types, arc_inner_ty),
        "parent containing boxed ADT by value must retain field tracking"
    );
    assert!(!plan.ty_needs_field_box_tracking(&interns.types, u32_ty));
    plan.boxed_defs = TrackedSet::empty();
    assert!(!plan.ty_needs_field_box_tracking(&interns.types, raw_tbl_ty));
    assert!(!plan.ty_needs_field_box_tracking(&interns.types, arc_inner_ty));
}

#[test]
fn unsized_dyn_byte_access_disables_tier_a_except_std_dealloc() {
    #[derive(Clone, Copy)]
    enum DynByteSink {
        CopyNonoverlapping,
        UserDeallocate,
        TypedDeallocRaw,
        StdGlobalDeallocateManaged,
        ForeignRustDealloc,
    }

    let run_case = |sink: DynByteSink| {
        let (mut interns, unit_ty, p_u8, _p_enum1, _p_slice_bool, p_dyn, _p_bool) =
            build_box_drop_interns();
        let s_copy = interns.intern_str("copy_nonoverlapping");
        let s_user_dealloc = interns.intern_str("my_crate$deallocate$h1");
        let s_typed_dealloc = interns.intern_str("mires_typed_dealloc_raw");
        let s_std_dealloc = interns.intern_str("alloc$alloc$deallocate_managed$h1");
        let s_rust_dealloc = interns.intern_str("__rust_dealloc");
        let callee_item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 7,
            },
            instantiation: 0,
        };

        let mut values = IndexVec::new();
        let v_dyn = values.push(ValueDef {
            ty: p_dyn,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        let v_dst = values.push(ValueDef {
            ty: p_u8,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        let v_erased = values.push(ValueDef {
            ty: p_u8,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });

        let sink_op = match sink {
            DynByteSink::CopyNonoverlapping => Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Intrinsic {
                    name: s_copy,
                    types: Vec::new(),
                    fallback: None,
                    args: vec![v_erased, v_dst],
                    track_caller: CallerLocation::None,
                },
            },
            DynByteSink::UserDeallocate => Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_item,
                        link_name: s_user_dealloc,
                    },
                    args: vec![v_erased],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
            DynByteSink::TypedDeallocRaw => Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_item,
                        link_name: s_typed_dealloc,
                    },
                    args: vec![v_erased],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
                },
            },
            DynByteSink::StdGlobalDeallocateManaged => Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_item,
                        link_name: s_std_dealloc,
                    },
                    args: vec![v_erased],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
            DynByteSink::ForeignRustDealloc => Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: callee_item.definition,
                        symbol: s_rust_dealloc,
                    },
                    args: vec![v_erased],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
        };

        let ops = vec![
            Op {
                result: Some(v_erased),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: v_dyn,
                    from: p_dyn,
                    to: p_u8,
                },
            },
            sink_op,
        ];

        let entry_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            instantiation: 0,
        };
        let sig = Signature {
            arguments: vec![p_dyn, p_u8],
            result: unit_ty,
            abi: AbiSignature::default(),
        };
        let func = Func {
            item: entry_item,
            sig: sig.clone(),
            values,
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![v_dyn, v_dst],
                plain_ops: ops,
                term: RTerm::Return(None),
            }]),
        };

        let direct_flag = func_has_unsized_dyn_byte_access(&func, &interns.types, &interns);

        // Place the item inside `alloc::sync::Arc` to verify `in_rc_or_sync` items are NOT
        // exempted from unsized-dyn byte-access detection (regression: `Arc::<dyn T>::from(Box<dyn T>)`).
        let name = JsName::new("alloc$sync$Arc$from_box_in$h1".to_owned());
        let body = Body::Function(FnBody {
            item: entry_item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let linkage = Linkage::rooted(name.clone());
        let summary =
            crate::jir::summary::ItemSummary::synthetic_available(name.clone(), Some(entry_item))
                .with_kind(ItemKind::Fn)
                .with_linkage(linkage.clone());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
            std::sync::Arc::new(interns),
        );
        let mut table = BTreeMap::new();
        table.insert(
            name.clone(),
            LinkItem {
                name: name.clone(),
                kind: ItemKind::Fn,
                crate_name: "alloc".to_owned(),
                debug_path: "alloc::sync::Arc::from_box_in".to_owned(),
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Default,
                jir,
            },
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(name.clone(), Ok(func));
        let native_bodies: BTreeMap<JsName, crate::plan::native_types::NativeBody> =
            BTreeMap::new();
        let opts = Opts::default()
            .with_optimized()
            .with_roots(vec![name.as_str().to_owned()]);
        let analysis = analyze_reachable_with_str_prov_and_pod_flat_ex(HeapAnalysisInput {
            table: &table,
            funcs: &funcs,
            native_bodies: &native_bodies,
            opts: &opts,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            fat_str: false,
            string_provenance_observed: false,
            pod_flat: None,
        });
        (direct_flag, analysis)
    };

    let (copy_flag, copy_res) = run_case(DynByteSink::CopyNonoverlapping);
    assert!(copy_flag, "dyn -> *const u8 copy_nonoverlapping must trip");
    assert!(
        !copy_res.plan.typed_heap_enabled(),
        "Arc::from_box_in copy_nonoverlapping on dyn -> *const u8 must disable Tier-A"
    );
    assert_eq!(copy_res.plan.typed_heap_mode(), TypedHeapMode::Off);

    let (user_flag, user_res) = run_case(DynByteSink::UserDeallocate);
    assert!(
        user_flag,
        "user function named `deallocate` must NOT be exempted"
    );
    assert!(!user_res.plan.typed_heap_enabled());

    for (label, sink) in [
        ("TypedDeallocRaw", DynByteSink::TypedDeallocRaw),
        (
            "StdGlobalDeallocateManaged",
            DynByteSink::StdGlobalDeallocateManaged,
        ),
        ("ForeignRustDealloc", DynByteSink::ForeignRustDealloc),
    ] {
        let (flag, res) = run_case(sink);
        assert!(!flag, "{label} must NOT trip unsized-dyn byte access");
        assert!(res.plan.typed_heap_enabled(), "{label} must keep Tier-A");
        assert_eq!(res.plan.typed_heap_mode(), TypedHeapMode::Unregistered);
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end synthetic fixture for const-folded two-arg needs_realloc Tier-A isolation"
)]
fn dead_shrink_behind_two_arg_const_false_needs_realloc_keeps_tier_a() {
    use crate::analysis::heap::HeapAnalysis;
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, SwitchCase};
    use mires_object::jir::semantic::ConstTree;
    use std::num::NonZeroU64;

    let run_case = |const_false: bool| -> HeapAnalysis {
        let mut interns = Interns::new();
        let s_needs = interns.intern_str("alloc$vec$in_place_collect$needs_realloc");
        let s_realloc = interns.intern_str("__rust_realloc");

        let unit_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let u8_ty = TypeId(4);
        let u32_ty = TypeId(5);
        let ptr_u8 = TypeId(6);
        let ptr_u32 = TypeId(7);

        interns.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(vec![]),
            layout: LayoutFacts::sized(0, NonZeroU64::new(1).expect("align")),
            js: JsFacts::plain(unit_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).expect("align")),
            js: JsFacts::plain(bool_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("align")),
            js: JsFacts::plain(usize_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: u8_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).expect("align")),
            js: JsFacts::plain(u8_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("align")),
            js: JsFacts::plain(u32_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: ptr_u8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("align")),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(ptr_u8)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: ptr_u32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("align")),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(ptr_u32)
            },
        });

        let needs_item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 700,
            },
            instantiation: 0,
        };
        let caller_item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 701,
            },
            instantiation: 0,
        };

        // 1. 2-arg `needs_realloc(src_cap, dst_cap) -> bool`:
        //    When `const_false == true`: ignores runtime params, switches on const `1` and returns
        //    `false` (matching `alloc::vec::in_place_collect::needs_realloc` for same-size T -> U).
        //    When `const_false == false`: switches on runtime `src_cap` -> NOT constant (must fail closed!).
        let needs_sig = Signature {
            arguments: vec![usize_ty, usize_ty],
            result: bool_ty,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut nb = FuncBuilder::new(needs_item, needs_sig.clone());
        let ne = FuncBuilder::ENTRY;
        let p_src = nb.param(usize_ty, OriginId(0));
        let _p_dst = nb.param(usize_ty, OriginId(0));
        let bb_ret_false = nb.block();
        let bb_ret_true = nb.block();
        let scrut = if const_false {
            nb.op(
                ne,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                bool_ty,
                OriginId(0),
            )
        } else {
            p_src
        };
        nb.terminate(
            ne,
            RTerm::Switch {
                scrut,
                scrut_ty: if const_false { bool_ty } else { usize_ty },
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: bb_ret_false,
                        args: vec![],
                    },
                }],
                default: BlockTarget {
                    block: bb_ret_true,
                    args: vec![],
                },
            },
        );
        let c_false = nb.op(
            bb_ret_false,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            bool_ty,
            OriginId(0),
        );
        nb.terminate(bb_ret_false, RTerm::Return(Some(c_false)));
        let c_true = nb.op(
            bb_ret_true,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            bool_ty,
            OriginId(0),
        );
        nb.terminate(bb_ret_true, RTerm::Return(Some(c_true)));
        let needs_func = nb.finish();

        // 2. Caller: `if needs_realloc(cap, cap) { let q = __rust_realloc(p); let _ = q as *mut u32; }`
        let caller_sig = Signature {
            arguments: vec![ptr_u8, usize_ty],
            result: unit_ty,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut cb = FuncBuilder::new(caller_item, caller_sig.clone());
        let ce = FuncBuilder::ENTRY;
        let p_buf = cb.param(ptr_u8, OriginId(0));
        let p_cap = cb.param(usize_ty, OriginId(0));
        let bb_shrink = cb.block();
        let bb_done = cb.block();
        let cond = cb.op(
            ce,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: needs_item,
                    link_name: s_needs,
                },
                args: vec![p_cap, p_cap],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            bool_ty,
            OriginId(0),
        );
        cb.terminate(
            ce,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget {
                        block: bb_done,
                        args: vec![],
                    },
                }],
                default: BlockTarget {
                    block: bb_shrink,
                    args: vec![],
                },
            },
        );
        let shrunk = cb.op(
            bb_shrink,
            OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 702,
                    },
                    symbol: s_realloc,
                },
                args: vec![p_buf],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            ptr_u8,
            OriginId(0),
        );
        let _retyped = cb.op(
            bb_shrink,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: shrunk,
                from: ptr_u8,
                to: ptr_u32,
            },
            ptr_u32,
            OriginId(0),
        );
        cb.terminate(bb_shrink, RTerm::Return(None));
        cb.terminate(bb_done, RTerm::Return(None));
        let caller_func = cb.finish();

        let shared_interns = std::sync::Arc::new(interns);
        let mk_item = |name: &str, item: ItemId, sig: Signature, rooted: bool| -> LinkItem {
            let js_name = JsName::new(name.to_owned());
            let linkage = if rooted {
                Linkage::rooted(js_name.clone())
            } else {
                Linkage::internal()
            };
            let body = Body::Function(FnBody {
                item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: sig,
            });
            let summary =
                crate::jir::summary::ItemSummary::synthetic_available(js_name.clone(), Some(item))
                    .with_kind(ItemKind::Fn)
                    .with_linkage(linkage.clone());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
                shared_interns.clone(),
            );
            LinkItem {
                name: js_name,
                kind: ItemKind::Fn,
                crate_name: "alloc".to_owned(),
                debug_path: name.to_owned(),
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Default,
                jir,
            }
        };

        let n_needs = JsName::new("alloc$vec$in_place_collect$needs_realloc".to_owned());
        let n_caller = JsName::new("alloc$vec$in_place_collect$collect".to_owned());
        let mut table = BTreeMap::new();
        let mut caller_item_entry = mk_item(n_caller.as_str(), caller_item, caller_sig, true);
        caller_item_entry.refs.insert(n_needs.clone());
        table.insert(n_caller.clone(), caller_item_entry);
        table.insert(
            n_needs.clone(),
            mk_item(n_needs.as_str(), needs_item, needs_sig, false),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(n_caller.clone(), Ok(caller_func));
        funcs.insert(n_needs, Ok(needs_func));
        let native_bodies = BTreeMap::new();
        let opts = Opts::default()
            .with_optimized()
            .with_roots(vec![n_caller.as_str().to_owned()]);
        analyze_reachable_with_str_prov_and_pod_flat_ex(HeapAnalysisInput {
            table: &table,
            funcs: &funcs,
            native_bodies: &native_bodies,
            opts: &opts,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            fat_str: false,
            string_provenance_observed: false,
            pod_flat: None,
        })
    };

    let dead = run_case(true);
    assert!(
        dead.plan.typed_heap_enabled(),
        "dead __rust_realloc + byte retype behind 2-arg const-false needs_realloc must keep Tier-A"
    );
    assert_eq!(dead.plan.typed_heap_mode(), TypedHeapMode::Unregistered);

    let live = run_case(false);
    assert!(
        !live.plan.typed_heap_enabled(),
        "live param-dependent needs_realloc MUST fail closed and disable Unregistered Tier-A"
    );
    assert_eq!(live.plan.typed_heap_mode(), TypedHeapMode::BlkRegistered);
}
