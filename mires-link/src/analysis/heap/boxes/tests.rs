use super::field_refs::field_slot_key_of;
use super::*;
use mires_jir_ssa::repr::{BlockTarget, Func, FuncBuilder, OpKind, Proj, RCallee, RTerm, Root};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, BinaryOp, CallSemantic, CastKind, ConstTree, ItemId, Signature, StandardOperation,
};
use mires_object::jir::types::{
    FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape,
    LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta,
    TransparentField, TypeDescriptor,
};

fn mk_desc(
    id: TypeId,
    kind: TypeKind,
    size: u64,
    is_indirect: bool,
    pointer_form: Option<PointerForm>,
) -> TypeDescriptor {
    let shape = if let Some(pf) = pointer_form {
        JsShape::Pointer(pf)
    } else if let TypeKind::Integer { signed, width } = kind {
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

#[test]
fn ptr_offset_from_intrinsics_record_observed_slot_ptrs_and_boxed_refs() {
    for intr_name in ["ptr_offset_from", "ptr_offset_from_unsigned"] {
        let mut interns = Interns::new();
        let o0 = OriginId(0);
        let i32_ty = TypeId(1);
        let isize_ty = TypeId(2);
        let raw_i32_ty = TypeId(3);
        let adt_ty = TypeId(4);
        let ref_adt_ty = TypeId(5);
        let adt_def = DefinitionId {
            crate_id: 1,
            local_hash: 42,
        };
        let adt_name = interns.intern_str("BoxedPair");

        interns.types.insert(mk_desc(
            i32_ty,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            isize_ty,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            raw_i32_ty,
            TypeKind::RawPointer {
                mutable: false,
                pointee: i32_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_desc(
            adt_ty,
            TypeKind::Adt {
                def: adt_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: adt_name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
            None,
        ));
        interns.types.insert(mk_desc(
            ref_adt_ty,
            TypeKind::Reference {
                mutable: false,
                pointee: adt_ty,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));

        let intr_sym = interns.intern_str(intr_name);
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let args = vec![raw_i32_ty, raw_i32_ty, ref_adt_ty, ref_adt_ty];
        let sig = Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
            arguments: args,
            result: isize_ty,
        };
        let mut fb = FuncBuilder::new(item, sig);
        let p1 = fb.param(raw_i32_ty, o0);
        let p2 = fb.param(raw_i32_ty, o0);
        let r1 = fb.param(ref_adt_ty, o0);
        let r2 = fb.param(ref_adt_ty, o0);
        let diff = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: intr_sym,
                types: vec![i32_ty],
                args: vec![p1, p2],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            isize_ty,
            o0,
        );
        let _ref_diff = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: intr_sym,
                types: vec![adt_ty],
                args: vec![r1, r2],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            isize_ty,
            o0,
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(diff)));
        let func = fb.finish();

        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        let expected_slot_key = field_slot_key_of(&interns.types, i32_ty);
        assert!(
            acc.observed_slot_ptrs.contains(&expected_slot_key),
            "`{intr_name}` on `*const i32` must record `observed_slot_ptrs`"
        );
        assert!(
            acc.boxed.boxed_defs.contains(&adt_def),
            "`{intr_name}` on `&BoxedPair` must mark `BoxedPair` as boxed"
        );
    }
}

fn mk_struct_desc(
    id: TypeId,
    def: DefinitionId,
    name: mires_object::jir::interns::StrId,
    fields: Vec<FieldDescriptor>,
    size: u64,
    is_indirect: bool,
    meta: StructMeta,
) -> TypeDescriptor {
    let mut fvec = IndexVec::new();
    for f in fields {
        fvec.push(f);
    }
    mk_desc(
        id,
        TypeKind::Adt {
            def,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name,
                fields: fvec,
                meta,
            },
        },
        size,
        is_indirect,
        None,
    )
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "parameterized test covering six in-place RawView soundness modes"
)]
fn raw_view_direct_slot_in_place_access_elides_slot_and_fails_closed_on_intervening_mutation() {
    #[derive(Clone, Copy)]
    enum Mode {
        SameBlockRead,
        SameBlockWrite,
        SameBlockAtomic,
        InterveningStoreThrough,
        CrossBlockRead,
        EscapeExposeProvenance,
    }

    let run = |mode: Mode| -> BoxScanAcc {
        let mut interns = Interns::new();
        let o0 = OriginId(0);
        let u32_ty = TypeId(1);
        let unit_ty = TypeId(2);
        let const_u32_ty = TypeId(3);
        let mut_u32_ty = TypeId(4);
        let ref_mut_u32_ty = TypeId(5);
        let container_ty = TypeId(6);
        let ref_container_ty = TypeId(7);
        let mut_container_ty = TypeId(8);
        let container_def = DefinitionId {
            crate_id: 2,
            local_hash: 101,
        };
        let s_container = interns.intern_str("CellHolder");
        let s_val = interns.intern_str("val");
        let s_other = interns.intern_str("other");
        let s_atomic_load = interns.intern_str("atomic_load_relaxed");

        interns.types.insert(mk_desc(
            u32_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            unit_ty,
            TypeKind::Tuple(Vec::new()),
            0,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            const_u32_ty,
            TypeKind::RawPointer {
                mutable: false,
                pointee: u32_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_desc(
            mut_u32_ty,
            TypeKind::RawPointer {
                mutable: true,
                pointee: u32_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_desc(
            ref_mut_u32_ty,
            TypeKind::Reference {
                mutable: true,
                pointee: u32_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_struct_desc(
            container_ty,
            container_def,
            s_container,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_val),
                    ty: u32_ty,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_other),
                    ty: u32_ty,
                    offset: 4,
                },
            ],
            8,
            true,
            StructMeta::default(),
        ));
        interns.types.insert(mk_desc(
            ref_container_ty,
            TypeKind::Reference {
                mutable: false,
                pointee: container_ty,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_desc(
            mut_container_ty,
            TypeKind::RawPointer {
                mutable: true,
                pointee: container_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));

        let item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let args = vec![ref_container_ty, mut_container_ty, container_ty];
        let sig = Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
            arguments: args,
            result: u32_ty,
        };
        let mut fb = FuncBuilder::new(item, sig);
        let p_ref = fb.param(ref_container_ty, o0);
        let p_mut = fb.param(mut_container_ty, o0);
        let p_new = fb.param(container_ty, o0);
        let raw_f = fb.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Value(p_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: u32_ty,
                    },
                ],
                mutable: false,
            },
            const_u32_ty,
            o0,
        );
        let raw_mut = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_f,
                from: const_u32_ty,
                to: mut_u32_ty,
            },
            mut_u32_ty,
            o0,
        );
        match mode {
            Mode::SameBlockRead => {
                let loaded = fb.op(FuncBuilder::ENTRY, OpKind::Deref(raw_mut), u32_ty, o0);
                fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(loaded)));
            }
            Mode::SameBlockWrite => {
                let reborrow = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Value(raw_mut),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    ref_mut_u32_ty,
                    o0,
                );
                let c7 = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 7,
                        width: IntWidth::W32,
                    }),
                    u32_ty,
                    o0,
                );
                fb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::StoreThrough {
                        ptr: reborrow,
                        v: c7,
                    },
                    o0,
                );
                fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c7)));
            }
            Mode::SameBlockAtomic => {
                let loaded = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: s_atomic_load,
                        types: vec![u32_ty],
                        args: vec![raw_mut],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    u32_ty,
                    o0,
                );
                fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(loaded)));
            }
            Mode::InterveningStoreThrough => {
                fb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::StoreThrough {
                        ptr: p_mut,
                        v: p_new,
                    },
                    o0,
                );
                let loaded = fb.op(FuncBuilder::ENTRY, OpKind::Deref(raw_mut), u32_ty, o0);
                fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(loaded)));
            }
            Mode::CrossBlockRead => {
                let bb1 = fb.block();
                let p_bb1 = fb.block_param(bb1, mut_u32_ty, o0);
                fb.terminate(
                    FuncBuilder::ENTRY,
                    RTerm::Goto(BlockTarget {
                        block: bb1,
                        args: vec![raw_mut],
                    }),
                );
                let loaded = fb.op(bb1, OpKind::Deref(p_bb1), u32_ty, o0);
                fb.terminate(bb1, RTerm::Return(Some(loaded)));
            }
            Mode::EscapeExposeProvenance => {
                let addr = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: raw_mut,
                        from: mut_u32_ty,
                        to: u32_ty,
                    },
                    u32_ty,
                    o0,
                );
                fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(addr)));
            }
        }
        let func = fb.finish();
        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        acc
    };

    let u32_key = FieldSlotKey::Int(IntWidth::W32, false);
    let container_def = DefinitionId {
        crate_id: 2,
        local_hash: 101,
    };

    for (label, mode) in [
        ("SameBlockRead", Mode::SameBlockRead),
        ("SameBlockWrite", Mode::SameBlockWrite),
        ("SameBlockAtomic", Mode::SameBlockAtomic),
    ] {
        let acc = run(mode);
        assert!(
            acc.ref_to_raw_slot_ptrs.is_empty(),
            "{label}: in-place direct field access must not poison ref_to_raw_slot_ptrs"
        );
        assert!(
            acc.field_slot_containers.is_empty(),
            "{label}: in-place direct field access must not poison field_slot_containers"
        );
        assert!(
            acc.raw_field_projected.boxed_defs.is_empty(),
            "{label}: same-block mutation-free RawView must not mark raw_field_projected"
        );
    }

    for (label, mode) in [
        ("InterveningStoreThrough", Mode::InterveningStoreThrough),
        ("CrossBlockRead", Mode::CrossBlockRead),
    ] {
        let acc = run(mode);
        assert!(
            acc.ref_to_raw_slot_ptrs.is_empty(),
            "{label}: address-free in-place read still does not observe slot identity"
        );
        assert!(
            acc.raw_field_projected.boxed_defs.contains(&container_def),
            "{label}: intervening mutation or cross-block use MUST retain raw_field_projected"
        );
    }

    let escaped = run(Mode::EscapeExposeProvenance);
    assert!(
        escaped.ref_to_raw_slot_ptrs.contains(&u32_key),
        "PointerExposeProvenance must record ref_to_raw_slot_ptrs"
    );
    assert!(
        escaped
            .field_slot_containers
            .get(&u32_key)
            .is_some_and(|s| s.boxed_defs.contains(&container_def)),
        "PointerExposeProvenance must record container in field_slot_containers"
    );
    assert!(
        escaped
            .raw_field_projected
            .boxed_defs
            .contains(&container_def),
        "PointerExposeProvenance must retain raw_field_projected"
    );
}

#[test]
fn single_elem_identity_array_transmute_does_not_box_and_mismatched_elem_fails_closed() {
    let mut interns = Interns::new();
    let o0 = OriginId(0);
    let peer_def = DefinitionId {
        crate_id: 3,
        local_hash: 77,
    };
    let mu_def = DefinitionId {
        crate_id: 3,
        local_hash: 78,
    };
    let s_peer = interns.intern_str("Peer");
    let s_mu = interns.intern_str("MaybeUninit");
    let s_f0 = interns.intern_str("f0");
    let u32_ty = TypeId(1);
    let peer_ty = TypeId(2);
    let ref_peer_ty = TypeId(3);
    let raw_peer_ty = TypeId(4);
    let mu_ref_peer_ty = TypeId(5);
    let arr_mu_ref_ty = TypeId(6);
    let arr_raw_peer_ty = TypeId(7);

    interns.types.insert(mk_desc(
        u32_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        None,
    ));
    interns.types.insert(mk_struct_desc(
        peer_ty,
        peer_def,
        s_peer,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: u32_ty,
            offset: 0,
        }],
        4,
        true,
        StructMeta::default(),
    ));
    interns.types.insert(mk_desc(
        ref_peer_ty,
        TypeKind::Reference {
            mutable: false,
            pointee: peer_ty,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    interns.types.insert(mk_desc(
        raw_peer_ty,
        TypeKind::RawPointer {
            mutable: false,
            pointee: peer_ty,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    let mut mu_desc = mk_desc(
        mu_ref_peer_ty,
        TypeKind::Adt {
            def: mu_def,
            args: vec![ref_peer_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: s_mu,
                fields: IndexVec::from_iter([FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: ref_peer_ty,
                    offset: 0,
                }]),
                opaque: false,
            },
        },
        4,
        false,
        Some(PointerForm::Thin),
    );
    mu_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: ref_peer_ty,
    });
    mu_desc.js.peeled = ref_peer_ty;
    interns.types.insert(mu_desc);
    interns.types.insert(mk_desc(
        arr_mu_ref_ty,
        TypeKind::Array {
            element: mu_ref_peer_ty,
            length: 1,
        },
        4,
        true,
        None,
    ));
    interns.types.insert(mk_desc(
        arr_raw_peer_ty,
        TypeKind::Array {
            element: raw_peer_ty,
            length: 1,
        },
        4,
        true,
        None,
    ));

    let run = |to_ty: TypeId| -> BoxScanAcc {
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 3,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let sig = Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![ref_peer_ty],
            result: to_ty,
        };
        let mut fb = FuncBuilder::new(item, sig);
        let p = fb.param(ref_peer_ty, o0);
        let arr = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p,
                from: ref_peer_ty,
                to: to_ty,
            },
            to_ty,
            o0,
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(arr)));
        let func = fb.finish();
        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        acc
    };

    let clean = run(arr_mu_ref_ty);
    assert!(
        clean.boxed.boxed_defs.is_empty() && clean.needs_weakmap_box.is_empty(),
        "&Peer -> [MaybeUninit<&Peer>; 1] must not mark Peer as boxed"
    );

    let raw_arr = run(arr_raw_peer_ty);
    assert!(
        raw_arr.boxed.boxed_defs.contains(&peer_def),
        "&Peer -> [*const Peer; 1] must fail closed and mark Peer as boxed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "parameterized test covering global/custom allocator and non-dealloc dyn raw casts"
)]
fn raw_dyn_global_dealloc_does_not_set_dyn_unref_and_custom_alloc_fails_closed() {
    #[derive(Clone, Copy)]
    enum DeallocCase {
        TypedDeallocRaw,
        ManagedDeallocGlobal,
        ManagedDeallocCustom,
        NonDeallocCall,
    }

    let run = |case: DeallocCase| -> (BoxScanAcc, DefinitionId, DefinitionId) {
        let mut interns = Interns::new();
        let o0 = OriginId(0);
        let u8_ty = TypeId(1);
        let unit_ty = TypeId(2);
        let str_def = DefinitionId {
            crate_id: 4,
            local_hash: 10,
        };
        let boxed_def = DefinitionId {
            crate_id: 4,
            local_hash: 11,
        };
        let box_def = DefinitionId {
            crate_id: 4,
            local_hash: 12,
        };
        let global_def = DefinitionId {
            crate_id: 4,
            local_hash: 13,
        };
        let custom_def = DefinitionId {
            crate_id: 4,
            local_hash: 14,
        };
        let trait_def = DefinitionId {
            crate_id: 4,
            local_hash: 15,
        };
        let str_ty = TypeId(3);
        let boxed_ty = TypeId(4);
        let ref_mut_str_ty = TypeId(5);
        let dyn_ty = TypeId(6);
        let ref_mut_dyn_ty = TypeId(7);
        let mut_dyn_ty = TypeId(8);
        let mut_u8_ty = TypeId(9);
        let global_ty = TypeId(10);
        let custom_ty = TypeId(11);
        let ref_global_ty = TypeId(12);
        let ref_custom_ty = TypeId(13);
        let box_concrete_ty = TypeId(14);
        let box_dyn_ty = TypeId(15);
        let mut_boxed_ty = TypeId(16);

        let s_str = interns.intern_str("MyString");
        let s_boxed = interns.intern_str("BoxedVal");
        let s_box = interns.intern_str("Box");
        let s_global = interns.intern_str("alloc::alloc::Global");
        let s_custom = interns.intern_str("app::CustomAlloc");
        let s_f0 = interns.intern_str("f0");
        let s_dealloc_managed = interns.intern_str("alloc$alloc$impl_9_deallocate_managed$h1");
        let s_typed_dealloc = interns.intern_str("alloc$alloc$mires_typed_dealloc_raw$h1");
        let s_evil = interns.intern_str("app$observe_raw_u8");

        interns.types.insert(mk_desc(
            u8_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            unit_ty,
            TypeKind::Tuple(Vec::new()),
            0,
            false,
            None,
        ));
        interns.types.insert(mk_struct_desc(
            str_ty,
            str_def,
            s_str,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: u8_ty,
                offset: 0,
            }],
            4,
            true,
            StructMeta::default(),
        ));
        interns.types.insert(mk_struct_desc(
            boxed_ty,
            boxed_def,
            s_boxed,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: u8_ty,
                offset: 0,
            }],
            4,
            true,
            StructMeta::default(),
        ));
        interns.types.insert(mk_desc(
            ref_mut_str_ty,
            TypeKind::Reference {
                mutable: true,
                pointee: str_ty,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_desc(
            dyn_ty,
            TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    trait_def,
                )),
                auto: Vec::new(),
            },
            0,
            true,
            None,
        ));
        interns.types.insert(mk_desc(
            ref_mut_dyn_ty,
            TypeKind::Reference {
                mutable: true,
                pointee: dyn_ty,
            },
            8,
            false,
            Some(PointerForm::FatDyn),
        ));
        interns.types.insert(mk_desc(
            mut_dyn_ty,
            TypeKind::RawPointer {
                mutable: true,
                pointee: dyn_ty,
            },
            8,
            false,
            Some(PointerForm::FatDyn),
        ));
        interns.types.insert(mk_desc(
            mut_u8_ty,
            TypeKind::RawPointer {
                mutable: true,
                pointee: u8_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_desc(
            mut_boxed_ty,
            TypeKind::RawPointer {
                mutable: true,
                pointee: boxed_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        let mut g_desc = mk_struct_desc(
            global_ty,
            global_def,
            s_global,
            Vec::new(),
            0,
            false,
            StructMeta::default(),
        );
        g_desc.name = Some(s_global);
        interns.types.insert(g_desc);
        let mut c_desc = mk_struct_desc(
            custom_ty,
            custom_def,
            s_custom,
            Vec::new(),
            0,
            false,
            StructMeta::default(),
        );
        c_desc.name = Some(s_custom);
        interns.types.insert(c_desc);
        interns.types.insert(mk_desc(
            ref_global_ty,
            TypeKind::Reference {
                mutable: false,
                pointee: global_ty,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_desc(
            ref_custom_ty,
            TypeKind::Reference {
                mutable: false,
                pointee: custom_ty,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_struct_desc(
            box_concrete_ty,
            box_def,
            s_box,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: mut_boxed_ty,
                offset: 0,
            }],
            4,
            false,
            StructMeta {
                candidate: StructCandidate::Box(HeapAllocator::Global),
                ..StructMeta::default()
            },
        ));
        interns.types.insert(mk_struct_desc(
            box_dyn_ty,
            box_def,
            s_box,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: mut_dyn_ty,
                offset: 0,
            }],
            8,
            false,
            StructMeta {
                candidate: StructCandidate::Box(HeapAllocator::Global),
                ..StructMeta::default()
            },
        ));

        let item = ItemId {
            definition: DefinitionId {
                crate_id: 4,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let args = vec![
            ref_mut_str_ty,
            box_concrete_ty,
            mut_dyn_ty,
            ref_global_ty,
            ref_custom_ty,
        ];
        let sig = Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
            arguments: args,
            result: unit_ty,
        };
        let mut fb = FuncBuilder::new(item, sig);
        let p_str = fb.param(ref_mut_str_ty, o0);
        let p_box = fb.param(box_concrete_ty, o0);
        let p_dyn = fb.param(mut_dyn_ty, o0);
        let p_global = fb.param(ref_global_ty, o0);
        let p_custom = fb.param(ref_custom_ty, o0);
        // Unsize `&mut MyString -> &mut dyn Trait` (non-raw) and `Box<BoxedVal> -> Box<dyn Trait>` (raw).
        let _u_str = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_str,
                from: ref_mut_str_ty,
                to: ref_mut_dyn_ty,
            },
            ref_mut_dyn_ty,
            o0,
        );
        let _u_box = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_box,
                from: box_concrete_ty,
                to: box_dyn_ty,
            },
            box_dyn_ty,
            o0,
        );
        let raw_u8 = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_dyn,
                from: mut_dyn_ty,
                to: mut_u8_ty,
            },
            mut_u8_ty,
            o0,
        );
        let dummy_callee = ItemId {
            definition: DefinitionId {
                crate_id: 4,
                local_hash: 99,
            },
            instantiation: 0,
        };
        match case {
            DeallocCase::TypedDeallocRaw => {
                fb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: dummy_callee,
                            link_name: s_typed_dealloc,
                        },
                        args: vec![raw_u8],
                        semantic: CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
                        track_caller: CallerLocation::None,
                    },
                    o0,
                );
            }
            DeallocCase::ManagedDeallocGlobal => {
                fb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: dummy_callee,
                            link_name: s_dealloc_managed,
                        },
                        args: vec![p_global, raw_u8],
                        semantic: CallSemantic::Standard(StandardOperation::ManagedDealloc),
                        track_caller: CallerLocation::None,
                    },
                    o0,
                );
            }
            DeallocCase::ManagedDeallocCustom => {
                fb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: dummy_callee,
                            link_name: s_dealloc_managed,
                        },
                        args: vec![p_custom, raw_u8],
                        semantic: CallSemantic::Standard(StandardOperation::ManagedDealloc),
                        track_caller: CallerLocation::None,
                    },
                    o0,
                );
            }
            DeallocCase::NonDeallocCall => {
                fb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: dummy_callee,
                            link_name: s_evil,
                        },
                        args: vec![raw_u8],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    o0,
                );
            }
        }
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = fb.finish();
        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        (acc, str_def, boxed_def)
    };

    for (label, case) in [
        ("TypedDeallocRaw", DeallocCase::TypedDeallocRaw),
        ("ManagedDeallocGlobal", DeallocCase::ManagedDeallocGlobal),
    ] {
        let (acc, str_def, boxed_def) = run(case);
        assert!(
            !acc.has_any_dyn_unref(),
            "{label}: dealloc-only `*mut dyn -> *mut u8` must not set dyn_unref"
        );
        let unreg = acc.clone().finalize(BoxFinalizeCtx {
            typed_heap_enabled: true,
            raw_alloc_reach: RawAllocReach::None,
            byte_views: ByteViewPlan::proxy_free_elide_scalar(),
            has_fallback_fn: false,
        });
        assert!(
            !unreg.boxed_defs.contains(&str_def) && !unreg.boxed_defs.contains(&boxed_def),
            "{label}: Unregistered mode must leave both &mut dyn and Box<dyn> unboxed"
        );
        // Under BlkRegistered (`typed_heap_enabled = false`), raw `Box<BoxedVal> -> Box<dyn>`
        // must still retain `BoxedVal` via `copy_one_boxed` for `_blk` recovery on drop, while
        // non-raw `&mut MyString -> &mut dyn` remains unboxed.
        let blk = acc.finalize(BoxFinalizeCtx {
            typed_heap_enabled: false,
            raw_alloc_reach: RawAllocReach::General,
            byte_views: ByteViewPlan::proxy_free_elide_scalar(),
            has_fallback_fn: false,
        });
        assert!(
            blk.boxed_defs.contains(&boxed_def),
            "{label}: BlkRegistered must keep raw-unsized BoxedVal boxed for _blk recovery"
        );
        assert!(
            !blk.boxed_defs.contains(&str_def),
            "{label}: BlkRegistered must not box non-raw &mut MyString without real dyn_unref"
        );
    }

    for (label, case) in [
        ("ManagedDeallocCustom", DeallocCase::ManagedDeallocCustom),
        ("NonDeallocCall", DeallocCase::NonDeallocCall),
    ] {
        let (acc, str_def, _) = run(case);
        assert!(
            acc.has_any_dyn_unref(),
            "{label}: custom allocator or non-dealloc call MUST fail closed and set dyn_unref"
        );
        let fin = acc.finalize(BoxFinalizeCtx {
            typed_heap_enabled: true,
            raw_alloc_reach: RawAllocReach::None,
            byte_views: ByteViewPlan::proxy_free_elide_scalar(),
            has_fallback_fn: false,
        });
        assert!(
            fin.boxed_defs.contains(&str_def),
            "{label}: real dyn_unref must box dyn_unsized MyString"
        );
    }
}

#[test]
fn rc_only_prunes_identity_free_plain_struct_while_keeping_plain_box_only_false() {
    let plain_vec_def = DefinitionId {
        crate_id: 5,
        local_hash: 1,
    };
    let weakmap_vec_def = DefinitionId {
        crate_id: 5,
        local_hash: 2,
    };
    let rc_inner_def = DefinitionId {
        crate_id: 5,
        local_hash: 3,
    };

    let mut acc = BoxScanAcc::default();
    acc.boxed.boxed_defs.insert(plain_vec_def);
    acc.boxed.boxed_defs.insert(weakmap_vec_def);
    acc.needs_weakmap_box.insert(weakmap_vec_def);
    acc.tail_adts.boxed_defs.insert(rc_inner_def);
    acc.needs_weakmap_box.insert(rc_inner_def);

    let fin = acc.finalize(BoxFinalizeCtx {
        typed_heap_enabled: true,
        raw_alloc_reach: RawAllocReach::RcSyncOnly,
        byte_views: ByteViewPlan::proxy_free_elide_scalar(),
        has_fallback_fn: false,
    });
    assert!(
        !fin.boxed_defs.contains(&plain_vec_def),
        "identity-free plain struct must be pruned under RawAllocReach::RcOnly"
    );
    assert!(
        fin.boxed_defs.contains(&weakmap_vec_def),
        "WeakMap-observed ADT must stay in boxed_defs under RawAllocReach::RcOnly"
    );
    assert!(
        fin.boxed_defs.contains(&rc_inner_def),
        "unsized-tail RcInner ADT must stay in boxed_defs under RawAllocReach::RcOnly"
    );
    assert!(
        !fin.plain_box_only,
        "plain_box_only must remain false whenever raw_alloc_reachable is true"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "parameterized test covering eight slice-decay and pointer-offset soundness cases"
)]
fn buffer_derived_slice_decay_and_offset_avoid_weakmap_and_unknown_or_ref_offset_fails_closed() {
    #[derive(Clone, Copy)]
    enum Case {
        SliceDecayAndOffset,
        NativeVecAsPtrOffset,
        StdIntoIterBufOffset,
        UserFakeIntoIterOffset,
        ParamRawPtrOffset,
        RefToRawPtrOffset,
        SliceDecayThenPtrEq,
        CrossTypePtrCast,
    }

    let run = |case: Case| -> (BoxScanAcc, DefinitionId) {
        let mut interns = Interns::new();
        let o0 = OriginId(0);
        let alloc_crate = 8081u64;
        let user_crate = 9999u64;
        let elem_def = DefinitionId {
            crate_id: alloc_crate,
            local_hash: 400,
        };
        let other_def = DefinitionId {
            crate_id: user_crate,
            local_hash: 401,
        };
        let std_into_iter_def = DefinitionId {
            crate_id: alloc_crate,
            local_hash: 402,
        };
        let fake_into_iter_def = DefinitionId {
            crate_id: user_crate,
            local_hash: 403,
        };
        let usize_ty = TypeId(1);
        let elem_ty = TypeId(2);
        let other_ty = TypeId(3);
        let ref_elem_ty = TypeId(4);
        let ptr_elem_ty = TypeId(5);
        let ptr_other_ty = TypeId(6);
        let slice_elem_ty = TypeId(7);
        let ptr_slice_elem_ty = TypeId(8);
        let std_into_iter_ty = TypeId(9);
        let fake_into_iter_ty = TypeId(10);
        let bool_ty = TypeId(11);

        let s_vec = interns.intern_str("Vec");
        let s_other = interns.intern_str("Other");
        let s_into_iter = interns.intern_str("IntoIter");
        let s_buf = interns.intern_str("buf");
        let s_cap = interns.intern_str("cap");
        let s_pos = interns.intern_str("pos");
        let s_end = interns.intern_str("end");
        let s_as_ptr = interns.intern_str("alloc$vec$as_ptr");

        interns.types.insert(mk_desc(
            usize_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns
            .types
            .insert(mk_desc(bool_ty, TypeKind::Bool, 1, false, None));
        // `elem_ty` doubles as both the target ADT and the `Vec<_, Global>` crate anchor.
        interns.types.insert(mk_struct_desc(
            elem_ty,
            elem_def,
            s_vec,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_cap),
                ty: usize_ty,
                offset: 0,
            }],
            4,
            true,
            StructMeta {
                candidate: StructCandidate::Vec(HeapAllocator::Global),
                ..StructMeta::default()
            },
        ));
        interns.types.insert(mk_struct_desc(
            other_ty,
            other_def,
            s_other,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_cap),
                ty: usize_ty,
                offset: 0,
            }],
            4,
            true,
            StructMeta::default(),
        ));
        interns.types.insert(mk_desc(
            ref_elem_ty,
            TypeKind::Reference {
                mutable: false,
                pointee: elem_ty,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_desc(
            ptr_elem_ty,
            TypeKind::RawPointer {
                mutable: false,
                pointee: elem_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_desc(
            ptr_other_ty,
            TypeKind::RawPointer {
                mutable: false,
                pointee: other_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_desc(
            slice_elem_ty,
            TypeKind::Slice(elem_ty),
            0,
            true,
            None,
        ));
        interns.types.insert(mk_desc(
            ptr_slice_elem_ty,
            TypeKind::RawPointer {
                mutable: false,
                pointee: slice_elem_ty,
            },
            8,
            false,
            Some(PointerForm::FatSlice),
        ));
        let into_iter_fields = || {
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_buf),
                    ty: ptr_elem_ty,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_cap),
                    ty: usize_ty,
                    offset: 4,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_pos),
                    ty: usize_ty,
                    offset: 8,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_end),
                    ty: usize_ty,
                    offset: 12,
                },
            ]
        };
        interns.types.insert(mk_struct_desc(
            std_into_iter_ty,
            std_into_iter_def,
            s_into_iter,
            into_iter_fields(),
            16,
            true,
            StructMeta::default(),
        ));
        interns.types.insert(mk_struct_desc(
            fake_into_iter_ty,
            fake_into_iter_def,
            s_into_iter,
            into_iter_fields(),
            16,
            true,
            StructMeta::default(),
        ));

        let item = ItemId {
            definition: DefinitionId {
                crate_id: user_crate,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let args = vec![
            ptr_slice_elem_ty,
            ref_elem_ty,
            ptr_elem_ty,
            std_into_iter_ty,
            fake_into_iter_ty,
            usize_ty,
        ];
        let sig = Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
            arguments: args,
            result: usize_ty,
        };
        let mut fb = FuncBuilder::new(item, sig);
        let p_slice = fb.param(ptr_slice_elem_ty, o0);
        let p_ref = fb.param(ref_elem_ty, o0);
        let p_raw = fb.param(ptr_elem_ty, o0);
        let p_std_ii = fb.param(std_into_iter_ty, o0);
        let p_fake_ii = fb.param(fake_into_iter_ty, o0);
        let p_idx = fb.param(usize_ty, o0);

        match case {
            Case::SliceDecayAndOffset => {
                let ep = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p_slice,
                        from: ptr_slice_elem_ty,
                        to: ptr_elem_ty,
                    },
                    ptr_elem_ty,
                    o0,
                );
                let _off = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ep,
                        r: p_idx,
                        ty: ptr_elem_ty,
                    },
                    ptr_elem_ty,
                    o0,
                );
            }
            Case::NativeVecAsPtrOffset => {
                let dummy = ItemId {
                    definition: DefinitionId {
                        crate_id: alloc_crate,
                        local_hash: 999,
                    },
                    instantiation: 0,
                };
                let vp = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: dummy,
                            link_name: s_as_ptr,
                        },
                        args: vec![p_ref],
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecAsPtr),
                        track_caller: CallerLocation::None,
                    },
                    ptr_elem_ty,
                    o0,
                );
                let _off = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: vp,
                        r: p_idx,
                        ty: ptr_elem_ty,
                    },
                    ptr_elem_ty,
                    o0,
                );
            }
            Case::StdIntoIterBufOffset => {
                let bp = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Field {
                        base: p_std_ii,
                        variant: None,
                        field: 0,
                    },
                    ptr_elem_ty,
                    o0,
                );
                let _off = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: bp,
                        r: p_idx,
                        ty: ptr_elem_ty,
                    },
                    ptr_elem_ty,
                    o0,
                );
            }
            Case::UserFakeIntoIterOffset => {
                let bp = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Field {
                        base: p_fake_ii,
                        variant: None,
                        field: 0,
                    },
                    ptr_elem_ty,
                    o0,
                );
                let _off = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: bp,
                        r: p_idx,
                        ty: ptr_elem_ty,
                    },
                    ptr_elem_ty,
                    o0,
                );
            }
            Case::ParamRawPtrOffset => {
                let _off = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: p_raw,
                        r: p_idx,
                        ty: ptr_elem_ty,
                    },
                    ptr_elem_ty,
                    o0,
                );
            }
            Case::RefToRawPtrOffset => {
                let raw = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p_ref,
                        from: ref_elem_ty,
                        to: ptr_elem_ty,
                    },
                    ptr_elem_ty,
                    o0,
                );
                let _off = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: raw,
                        r: p_idx,
                        ty: ptr_elem_ty,
                    },
                    ptr_elem_ty,
                    o0,
                );
            }
            Case::SliceDecayThenPtrEq => {
                let ep = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p_slice,
                        from: ptr_slice_elem_ty,
                        to: ptr_elem_ty,
                    },
                    ptr_elem_ty,
                    o0,
                );
                let _eq = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: ep,
                        r: ep,
                        ty: ptr_elem_ty,
                    },
                    bool_ty,
                    o0,
                );
            }
            Case::CrossTypePtrCast => {
                let _other = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p_raw,
                        from: ptr_elem_ty,
                        to: ptr_other_ty,
                    },
                    ptr_other_ty,
                    o0,
                );
            }
        }
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p_idx)));
        let func = fb.finish();
        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        (acc, elem_def)
    };

    for (label, case) in [
        ("SliceDecayAndOffset", Case::SliceDecayAndOffset),
        ("NativeVecAsPtrOffset", Case::NativeVecAsPtrOffset),
        ("StdIntoIterBufOffset", Case::StdIntoIterBufOffset),
    ] {
        let (acc, elem_def) = run(case);
        assert!(
            !acc.needs_weakmap_box.contains(&elem_def),
            "{label}: buffer-derived pointer decay/offset must not mark elem in needs_weakmap_box"
        );
    }

    for (label, case) in [
        ("UserFakeIntoIterOffset", Case::UserFakeIntoIterOffset),
        ("ParamRawPtrOffset", Case::ParamRawPtrOffset),
        ("RefToRawPtrOffset", Case::RefToRawPtrOffset),
        ("SliceDecayThenPtrEq", Case::SliceDecayThenPtrEq),
        ("CrossTypePtrCast", Case::CrossTypePtrCast),
    ] {
        let (acc, elem_def) = run(case);
        assert!(
            acc.needs_weakmap_box.contains(&elem_def),
            "{label}: non-buffer offset, ptr equality, or cross-type cast MUST mark needs_weakmap_box"
        );
    }
}

struct SplitAtFromRefFixture {
    interns: Interns,
    enum_def: DefinitionId,
    usize_ty: TypeId,
    bool_ty: TypeId,
    ref_enum_ty: TypeId,
    mut_ref_enum_ty: TypeId,
    ptr_enum_ty: TypeId,
    mut_ptr_enum_ty: TypeId,
    ref_slice_ty: TypeId,
    mut_ref_slice_ty: TypeId,
    ptr_slice_ty: TypeId,
    mut_ptr_slice_ty: TypeId,
}

fn build_split_at_from_ref_fixture() -> SplitAtFromRefFixture {
    use mires_object::jir::types::{EnumMeta, EnumTagLayout, VariantDescriptor};

    let mut interns = Interns::new();
    let usize_ty = TypeId(1);
    let bool_ty = TypeId(2);
    let enum_ty = TypeId(3);
    let ref_enum_ty = TypeId(4);
    let mut_ref_enum_ty = TypeId(5);
    let ptr_enum_ty = TypeId(6);
    let mut_ptr_enum_ty = TypeId(7);
    let slice_enum_ty = TypeId(8);
    let ref_slice_ty = TypeId(9);
    let mut_ref_slice_ty = TypeId(10);
    let ptr_slice_ty = TypeId(11);
    let mut_ptr_slice_ty = TypeId(12);
    let enum_def = DefinitionId {
        crate_id: 9,
        local_hash: 77,
    };
    let s_text = interns.intern_str("Text");
    let s_elem = interns.intern_str("Element");
    let s_f0 = interns.intern_str("_0");

    interns.types.insert(mk_desc(
        usize_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        None,
    ));
    interns
        .types
        .insert(mk_desc(bool_ty, TypeKind::Bool, 1, false, None));
    interns.types.insert(mk_desc(
        enum_ty,
        TypeKind::Adt {
            def: enum_def,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_text,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_elem,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: usize_ty,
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
        8,
        true,
        None,
    ));
    interns.types.insert(mk_desc(
        ref_enum_ty,
        TypeKind::Reference {
            mutable: false,
            pointee: enum_ty,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    interns.types.insert(mk_desc(
        mut_ref_enum_ty,
        TypeKind::Reference {
            mutable: true,
            pointee: enum_ty,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    interns.types.insert(mk_desc(
        ptr_enum_ty,
        TypeKind::RawPointer {
            mutable: false,
            pointee: enum_ty,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(mk_desc(
        mut_ptr_enum_ty,
        TypeKind::RawPointer {
            mutable: true,
            pointee: enum_ty,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(TypeDescriptor {
        id: slice_enum_ty,
        name: None,
        kind: TypeKind::Slice(enum_ty),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::Plain,
            ..JsFacts::plain(slice_enum_ty)
        },
    });
    interns.types.insert(mk_desc(
        ref_slice_ty,
        TypeKind::Reference {
            mutable: false,
            pointee: slice_enum_ty,
        },
        8,
        false,
        Some(PointerForm::FatSlice),
    ));
    interns.types.insert(mk_desc(
        mut_ref_slice_ty,
        TypeKind::Reference {
            mutable: true,
            pointee: slice_enum_ty,
        },
        8,
        false,
        Some(PointerForm::FatSlice),
    ));
    interns.types.insert(mk_desc(
        ptr_slice_ty,
        TypeKind::RawPointer {
            mutable: false,
            pointee: slice_enum_ty,
        },
        8,
        false,
        Some(PointerForm::FatSlice),
    ));
    interns.types.insert(mk_desc(
        mut_ptr_slice_ty,
        TypeKind::RawPointer {
            mutable: true,
            pointee: slice_enum_ty,
        },
        8,
        false,
        Some(PointerForm::FatSlice),
    ));
    SplitAtFromRefFixture {
        interns,
        enum_def,
        usize_ty,
        bool_ty,
        ref_enum_ty,
        mut_ref_enum_ty,
        ptr_enum_ty,
        mut_ptr_enum_ty,
        ref_slice_ty,
        mut_ref_slice_ty,
        ptr_slice_ty,
        mut_ptr_slice_ty,
    }
}

#[test]
fn slice_split_at_and_split_at_mut_avoid_weakmap_and_keep_plain_box_only() {
    for mutable in [false, true] {
        let f = build_split_at_from_ref_fixture();
        let o0 = OriginId(0);
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            instantiation: u128::from(mutable),
        };
        let (in_slice_ty, raw_slice_ty, raw_elem_ty) = if mutable {
            (f.mut_ref_slice_ty, f.mut_ptr_slice_ty, f.mut_ptr_enum_ty)
        } else {
            (f.ref_slice_ty, f.ptr_slice_ty, f.ptr_enum_ty)
        };
        let args = vec![in_slice_ty, f.usize_ty];
        let sig = Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
            arguments: args,
            result: f.usize_ty,
        };
        let mut fb = FuncBuilder::new(item, sig);
        let p_slice = fb.param(in_slice_ty, o0);
        let p_mid = fb.param(f.usize_ty, o0);
        let one = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            f.usize_ty,
            o0,
        );
        let raw_slice = fb.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Value(p_slice),
                path: vec![Proj::Deref],
                mutable,
            },
            raw_slice_ty,
            o0,
        );
        let ptr = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_slice,
                from: raw_slice_ty,
                to: raw_elem_ty,
            },
            raw_elem_ty,
            o0,
        );
        let _left = fb.op(
            FuncBuilder::ENTRY,
            OpKind::SliceView { ptr, len: p_mid },
            raw_slice_ty,
            o0,
        );
        let right_ptr = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: ptr,
                r: p_mid,
                ty: raw_elem_ty,
            },
            raw_elem_ty,
            o0,
        );
        let _right = fb.op(
            FuncBuilder::ENTRY,
            OpKind::SliceView {
                ptr: right_ptr,
                len: one,
            },
            raw_slice_ty,
            o0,
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p_mid)));
        let func = fb.finish();
        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &f.interns.types, &f.interns, false, &mut acc);
        assert!(
            !acc.needs_weakmap_box.contains(&f.enum_def),
            "split_at(mutable={mutable}) must not mark indirect enum in needs_weakmap_box"
        );
        let fin = acc.finalize(BoxFinalizeCtx {
            typed_heap_enabled: true,
            raw_alloc_reach: RawAllocReach::None,
            byte_views: ByteViewPlan::proxy_free_elide_scalar(),
            has_fallback_fn: false,
        });
        assert!(
            fin.plain_box_only,
            "split_at(mutable={mutable}) must preserve plain_box_only = true"
        );
    }
}

#[test]
fn slice_from_ref_avoids_weakmap_and_mutable_or_escaping_raw_views_fail_closed() {
    #[derive(Clone, Copy)]
    enum Case {
        FromRefRawView,
        FromRefPointerCoercion,
        FromMutRawView,
        EscapingRawView,
        FromRefThenPtrEq,
    }

    let run = |case: Case| -> (BoxScanAcc, DefinitionId) {
        let f = build_split_at_from_ref_fixture();
        let o0 = OriginId(0);
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 2,
            },
            instantiation: 0,
        };
        let args = vec![f.ref_enum_ty, f.mut_ref_enum_ty, f.usize_ty];
        let sig = Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
            arguments: args,
            result: f.usize_ty,
        };
        let mut fb = FuncBuilder::new(item, sig);
        let p_ref = fb.param(f.ref_enum_ty, o0);
        let p_mut_ref = fb.param(f.mut_ref_enum_ty, o0);
        let p_out = fb.param(f.usize_ty, o0);
        let one = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            f.usize_ty,
            o0,
        );

        match case {
            Case::FromRefRawView => {
                let raw = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p_ref),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    f.ptr_enum_ty,
                    o0,
                );
                let _slice = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::SliceView { ptr: raw, len: one },
                    f.ptr_slice_ty,
                    o0,
                );
            }
            Case::FromRefPointerCoercion => {
                let raw = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: p_ref,
                        from: f.ref_enum_ty,
                        to: f.ptr_enum_ty,
                    },
                    f.ptr_enum_ty,
                    o0,
                );
                let _slice = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::SliceView { ptr: raw, len: one },
                    f.ptr_slice_ty,
                    o0,
                );
            }
            Case::FromMutRawView => {
                let raw = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p_mut_ref),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    f.mut_ptr_enum_ty,
                    o0,
                );
                let _slice = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::SliceView { ptr: raw, len: one },
                    f.mut_ptr_slice_ty,
                    o0,
                );
            }
            Case::EscapingRawView => {
                let raw = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p_ref),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    f.ptr_enum_ty,
                    o0,
                );
                let _ = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: raw,
                        from: f.ptr_enum_ty,
                        to: f.usize_ty,
                    },
                    f.usize_ty,
                    o0,
                );
            }
            Case::FromRefThenPtrEq => {
                let raw = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p_ref),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    f.ptr_enum_ty,
                    o0,
                );
                let _slice = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::SliceView { ptr: raw, len: one },
                    f.ptr_slice_ty,
                    o0,
                );
                let _eq = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: raw,
                        r: raw,
                        ty: f.ptr_enum_ty,
                    },
                    f.bool_ty,
                    o0,
                );
            }
        }

        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p_out)));
        let func = fb.finish();
        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &f.interns.types, &f.interns, false, &mut acc);
        (acc, f.enum_def)
    };

    for (label, case) in [
        ("FromRefRawView", Case::FromRefRawView),
        ("FromRefPointerCoercion", Case::FromRefPointerCoercion),
    ] {
        let (acc, enum_def) = run(case);
        assert!(
            !acc.needs_weakmap_box.contains(&enum_def),
            "{label}: immutable slice::from_ref must not mark indirect enum in needs_weakmap_box"
        );
        let fin = acc.finalize(BoxFinalizeCtx {
            typed_heap_enabled: true,
            raw_alloc_reach: RawAllocReach::None,
            byte_views: ByteViewPlan::proxy_free_elide_scalar(),
            has_fallback_fn: false,
        });
        assert!(
            fin.plain_box_only,
            "{label}: Tier A finalize must keep plain_box_only = true"
        );
    }

    for (label, case) in [
        ("FromMutRawView", Case::FromMutRawView),
        ("EscapingRawView", Case::EscapingRawView),
        ("FromRefThenPtrEq", Case::FromRefThenPtrEq),
    ] {
        let (acc, enum_def) = run(case);
        assert!(
            acc.needs_weakmap_box.contains(&enum_def),
            "{label}: mutable, escaping, or ptr-compared raw view MUST mark needs_weakmap_box"
        );
        let fin = acc.finalize(BoxFinalizeCtx {
            typed_heap_enabled: true,
            raw_alloc_reach: RawAllocReach::None,
            byte_views: ByteViewPlan::proxy_free_elide_scalar(),
            has_fallback_fn: false,
        });
        assert!(
            !fin.plain_box_only,
            "{label}: Tier A finalize must fail closed (plain_box_only = false)"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "multi-case test verifying RefCell raw-to-ref reborrow and fmt placeholder isolation"
)]
fn refcell_same_block_raw_to_ref_view_and_fmt_placeholder_isolation() {
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, Proj, RTerm, Root};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{
        AbiSignature, CastKind, ConstTree, DefinitionId, DirectItemRef, ItemId, Signature,
    };
    use mires_object::jir::types::{
        AdtKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey,
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
        SigAbi, SigDescriptor, StructCandidate, StructMeta, TransparentField, TypeDescriptor,
        TypeId, TypeKind, VariantDescriptor,
    };
    use std::num::NonZeroU64;

    const CORE_CRATE: u64 = 1;
    const USER_CRATE: u64 = 9;
    let o0 = OriginId(0);

    let mut interns = Interns::new();
    let s_refcell = interns.intern_str("RefCell");
    let s_outer = interns.intern_str("Outer");
    let s_inner = interns.intern_str("Inner");
    let s_uc = interns.intern_str("UnsafeCell");
    let s_borrow = interns.intern_str("borrow");
    let s_value = interns.intern_str("value");
    let s_cell = interns.intern_str("cell");
    let s_flag = interns.intern_str("flag");
    let s_placeholder = interns.intern_str("Placeholder");
    let s_count = interns.intern_str("Count");
    let s_formatter = interns.intern_str("formatter");
    let s_fmt_fn = interns.intern_str("inner_fmt");
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_usize = TypeId(3);
    let t_inner = TypeId(4);
    let t_uc_inner = TypeId(5);
    let t_refcell_inner = TypeId(6);
    let t_outer = TypeId(7);
    let t_ref_refcell_inner = TypeId(8);
    let t_raw_uc_inner = TypeId(9);
    let t_raw_inner = TypeId(10);
    let t_ref_inner = TypeId(11);
    let t_uc_u32 = TypeId(12);
    let t_refcell_u32 = TypeId(13);
    let t_ref_refcell_u32 = TypeId(14);
    let t_raw_uc_u32 = TypeId(15);
    let t_raw_u32 = TypeId(16);
    let t_ref_u32 = TypeId(17);
    let t_raw_unit = TypeId(18);
    let t_fn_ptr = TypeId(19);
    let t_fndef_fmt = TypeId(20);
    let t_core_arg_type = TypeId(21);
    let t_user_arg_type = TypeId(22);
    let t_core_result = TypeId(23);

    let inner_def = DefinitionId {
        crate_id: USER_CRATE,
        local_hash: 10,
    };
    let refcell_def = DefinitionId {
        crate_id: CORE_CRATE,
        local_hash: 11,
    };
    let uc_def = DefinitionId {
        crate_id: CORE_CRATE,
        local_hash: 12,
    };
    let outer_def = DefinitionId {
        crate_id: USER_CRATE,
        local_hash: 13,
    };

    let ptr_layout = LayoutFacts::sized(4, NonZeroU64::new(4).expect("align"));
    let ptr_js = |id, form| JsFacts {
        shape: JsShape::Pointer(form),
        ..JsFacts::plain(id)
    };

    interns.intern_type(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(vec![]),
        layout: LayoutFacts::sized(0, NonZeroU64::new(1).expect("align")),
        js: JsFacts::plain(t_unit),
    });
    interns.intern_type(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(t_u32)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_usize,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(t_usize)
        },
    });
    let mut inner_fields = IndexVec::new();
    inner_fields.push(FieldDescriptor {
        key: FieldKey::Name(s_flag),
        ty: t_u32,
        offset: 0,
    });
    interns.intern_type(TypeDescriptor {
        id: t_inner,
        name: Some(s_inner),
        kind: TypeKind::Adt {
            def: inner_def,
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_inner,
                fields: inner_fields,
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(t_inner)
        },
    });
    let mut uc_inner_fields = IndexVec::new();
    uc_inner_fields.push(FieldDescriptor {
        key: FieldKey::Transparent,
        ty: t_inner,
        offset: 0,
    });
    interns.intern_type(TypeDescriptor {
        id: t_uc_inner,
        name: Some(s_uc),
        kind: TypeKind::Adt {
            def: uc_def,
            args: vec![t_inner],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_uc,
                fields: uc_inner_fields,
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: t_inner,
            }),
            peeled: t_inner,
            ..JsFacts::plain(t_uc_inner)
        },
    });
    let mut rc_inner_fields = IndexVec::new();
    rc_inner_fields.push(FieldDescriptor {
        key: FieldKey::Name(s_borrow),
        ty: t_usize,
        offset: 0,
    });
    rc_inner_fields.push(FieldDescriptor {
        key: FieldKey::Name(s_value),
        ty: t_uc_inner,
        offset: 4,
    });
    interns.intern_type(TypeDescriptor {
        id: t_refcell_inner,
        name: Some(s_refcell),
        kind: TypeKind::Adt {
            def: refcell_def,
            args: vec![t_inner],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_refcell,
                fields: rc_inner_fields,
                meta: StructMeta {
                    candidate: StructCandidate::RefCell,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(t_refcell_inner)
        },
    });
    let mut outer_fields = IndexVec::new();
    outer_fields.push(FieldDescriptor {
        key: FieldKey::Name(s_cell),
        ty: t_refcell_inner,
        offset: 0,
    });
    interns.intern_type(TypeDescriptor {
        id: t_outer,
        name: Some(s_outer),
        kind: TypeKind::Adt {
            def: outer_def,
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_outer,
                fields: outer_fields,
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(t_outer)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_refcell_inner,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_refcell_inner,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_refcell_inner, PointerForm::Thin),
    });
    interns.intern_type(TypeDescriptor {
        id: t_raw_uc_inner,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_uc_inner,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_raw_uc_inner, PointerForm::Slot),
    });
    interns.intern_type(TypeDescriptor {
        id: t_raw_inner,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_inner,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_raw_inner, PointerForm::Slot),
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_inner,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_inner,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_inner, PointerForm::Thin),
    });

    let mut uc_u32_fields = IndexVec::new();
    uc_u32_fields.push(FieldDescriptor {
        key: FieldKey::Transparent,
        ty: t_u32,
        offset: 0,
    });
    interns.intern_type(TypeDescriptor {
        id: t_uc_u32,
        name: Some(s_uc),
        kind: TypeKind::Adt {
            def: uc_def,
            args: vec![t_u32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_uc,
                fields: uc_u32_fields,
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: t_u32,
            }),
            peeled: t_u32,
            ..JsFacts::plain(t_uc_u32)
        },
    });
    let mut rc_u32_fields = IndexVec::new();
    rc_u32_fields.push(FieldDescriptor {
        key: FieldKey::Name(s_borrow),
        ty: t_usize,
        offset: 0,
    });
    rc_u32_fields.push(FieldDescriptor {
        key: FieldKey::Name(s_value),
        ty: t_uc_u32,
        offset: 4,
    });
    interns.intern_type(TypeDescriptor {
        id: t_refcell_u32,
        name: Some(s_refcell),
        kind: TypeKind::Adt {
            def: refcell_def,
            args: vec![t_u32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_refcell,
                fields: rc_u32_fields,
                meta: StructMeta {
                    candidate: StructCandidate::RefCell,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(t_refcell_u32)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_refcell_u32,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_refcell_u32,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_refcell_u32, PointerForm::Thin),
    });
    interns.intern_type(TypeDescriptor {
        id: t_raw_uc_u32,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_uc_u32,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_raw_uc_u32, PointerForm::Slot),
    });
    interns.intern_type(TypeDescriptor {
        id: t_raw_u32,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_u32,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_raw_u32, PointerForm::Slot),
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_u32,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_u32,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_u32, PointerForm::Slot),
    });
    interns.intern_type(TypeDescriptor {
        id: t_raw_unit,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_unit,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_raw_unit, PointerForm::Thin),
    });
    interns.intern_type(TypeDescriptor {
        id: t_core_result,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: CORE_CRATE,
                local_hash: 87,
            },
            args: vec![t_unit, t_unit],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_err,
                        logical_discr: 1,
                        fields: IndexVec::new(),
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: Some(mires_object::jir::types::VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta {
                    structural_eq: false,
                    boundary_kind: EnumBoundaryKind::Result,
                },
            },
        },
        layout: LayoutFacts::sized(1, NonZeroU64::new(1).expect("align")),
        js: JsFacts::plain(t_core_result),
    });
    let sig_id = interns.intern_sig(SigDescriptor {
        inputs: vec![t_raw_unit],
        output: t_core_result,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    interns.intern_type(TypeDescriptor {
        id: t_fn_ptr,
        name: None,
        kind: TypeKind::FnPtr { sig: sig_id },
        layout: ptr_layout,
        js: JsFacts::plain(t_fn_ptr),
    });
    interns.intern_type(TypeDescriptor {
        id: t_fndef_fmt,
        name: None,
        kind: TypeKind::FnDef {
            def: DefinitionId {
                crate_id: USER_CRATE,
                local_hash: 50,
            },
            sig: sig_id,
            instance: Some(DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: USER_CRATE,
                        local_hash: 50,
                    },
                    instantiation: 0,
                },
                link_name: s_fmt_fn,
            }),
        },
        layout: LayoutFacts::sized(0, NonZeroU64::new(1).expect("align")),
        js: JsFacts::plain(t_fndef_fmt),
    });
    let mk_placeholder_enum = |id: TypeId, crate_id: u64| {
        let mut ph_fields = IndexVec::new();
        ph_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_value),
            ty: t_raw_unit,
            offset: 0,
        });
        ph_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_formatter),
            ty: t_fn_ptr,
            offset: 4,
        });
        let mut count_fields = IndexVec::new();
        count_fields.push(FieldDescriptor {
            key: FieldKey::Index(0),
            ty: t_u32,
            offset: 0,
        });
        let mut variants = IndexVec::new();
        variants.push(VariantDescriptor {
            name: s_placeholder,
            logical_discr: 0,
            fields: ph_fields,
        });
        variants.push(VariantDescriptor {
            name: s_count,
            logical_discr: 1,
            fields: count_fields,
        });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id,
                    local_hash: 88,
                },
                args: vec![],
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
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("align")),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(id)
            },
        }
    };
    interns.intern_type(mk_placeholder_enum(t_core_arg_type, CORE_CRATE));
    interns.intern_type(mk_placeholder_enum(t_user_arg_type, USER_CRATE));

    // 1. Safe `RefCell<Inner>` same-block `RawView([Deref, Field(value)])` -> `Cast` -> `&*p`
    //    must NOT mark `RefCell` into `raw_field_projected_defs` or `needs_weakmap_box`!
    let mk_refcell_scan = |indirect: bool, expose_reborrow: bool, escape_raw: bool| -> BoxScanAcc {
        let (rc_ref_ty, uc_ty, raw_uc_ty, raw_val_ty, ref_val_ty, val_ty) = if indirect {
            (
                t_ref_refcell_inner,
                t_uc_inner,
                t_raw_uc_inner,
                t_raw_inner,
                t_ref_inner,
                t_inner,
            )
        } else {
            (
                t_ref_refcell_u32,
                t_uc_u32,
                t_raw_uc_u32,
                t_raw_u32,
                t_ref_u32,
                t_u32,
            )
        };
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: CORE_CRATE,
                    local_hash: 100,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![rc_ref_ty],
                result: if escape_raw { raw_val_ty } else { t_usize },
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p_rc = fb.param(rc_ref_ty, o0);
        let raw_uc = fb.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Value(p_rc),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 1,
                        ty: uc_ty,
                    },
                ],
                mutable: false,
            },
            raw_uc_ty,
            o0,
        );
        let raw_val = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_uc,
                from: raw_uc_ty,
                to: raw_val_ty,
            },
            raw_val_ty,
            o0,
        );
        if escape_raw {
            fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(raw_val)));
        } else {
            let reborrow = fb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(raw_val),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                ref_val_ty,
                o0,
            );
            let out = if expose_reborrow {
                let raw2 = fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: reborrow,
                        from: ref_val_ty,
                        to: raw_val_ty,
                    },
                    raw_val_ty,
                    o0,
                );
                fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: raw2,
                        from: raw_val_ty,
                        to: t_usize,
                    },
                    t_usize,
                    o0,
                )
            } else {
                let _loaded = fb.op(FuncBuilder::ENTRY, OpKind::Deref(reborrow), val_ty, o0);
                fb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                    t_usize,
                    o0,
                )
            };
            fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        }
        let func = fb.finish();
        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        acc
    };

    let acc_ind_ok = mk_refcell_scan(true, false, false);
    assert!(
        !acc_ind_ok
            .raw_field_projected
            .boxed_defs
            .contains(&refcell_def)
            && !acc_ind_ok.needs_weakmap_box.contains(&refcell_def),
        "safe RefCell<Inner> same-block raw-to-ref view must NOT box RefCell"
    );
    let acc_dir_ok = mk_refcell_scan(false, false, false);
    assert!(
        !acc_dir_ok
            .raw_field_projected
            .boxed_defs
            .contains(&refcell_def)
            && !acc_dir_ok.needs_weakmap_box.contains(&refcell_def),
        "safe RefCell<u32> same-block raw-to-ref view must NOT box RefCell"
    );
    let mk_fin_ctx = || super::BoxFinalizeCtx {
        typed_heap_enabled: true,
        raw_alloc_reach: super::super::RawAllocReach::None,
        byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
        has_fallback_fn: false,
    };
    let fin_dir_ok = acc_dir_ok.finalize(mk_fin_ctx());
    assert!(
        !fin_dir_ok.boxed_defs.contains(&refcell_def),
        "safe RefCell<u32> same-block raw-to-ref view must NOT box RefCell after finalize"
    );
    let acc_dir_expose = mk_refcell_scan(false, true, false);
    let fin_dir_expose = acc_dir_expose.finalize(mk_fin_ctx());
    assert!(
        fin_dir_expose.boxed_defs.contains(&refcell_def),
        "RefCell<u32> reborrow feeding PointerExposeProvenance MUST fail closed and box RefCell"
    );
    let acc_ind_escape = mk_refcell_scan(true, false, true);
    assert!(
        acc_ind_escape
            .raw_field_projected
            .boxed_defs
            .contains(&refcell_def),
        "RefCell::as_ptr escaping raw field pointer MUST fail closed into raw_field_projected"
    );

    // 2. `HeapPlan::ty_needs_field_box_tracking` excludes `RefCell` borrow flag and checks `T`:
    let empty_plan = super::super::HeapPlan::default()
        .with_boxed_defs(super::super::TrackedSet::empty())
        .with_boxed_non_adt_keys(super::super::TrackedSet::empty());
    assert!(
        !empty_plan.ty_needs_field_box_tracking(&interns.types, t_outer),
        "Outer containing unboxed RefCell<Inner> must NOT need field box tracking"
    );
    let inner_boxed_plan = super::super::HeapPlan::default()
        .with_boxed_defs(super::super::TrackedSet::from_parts(
            false,
            BTreeSet::from([inner_def]),
        ))
        .with_boxed_non_adt_keys(super::super::TrackedSet::empty());
    assert!(
        inner_boxed_plan.ty_needs_field_box_tracking(&interns.types, t_outer),
        "Outer containing RefCell<BoxedInner> MUST still need field box tracking"
    );

    // 3. `core::fmt::rt::ArgumentType::Placeholder` erasure isolation vs fake user `Placeholder`.
    let scan_fmt_erasure = |placeholder_ty: TypeId| -> BoxScanAcc {
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: 200,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_inner],
                result: placeholder_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p_inner = fb.param(t_ref_inner, o0);
        let raw_inner = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_inner,
                from: t_ref_inner,
                to: t_raw_inner,
            },
            t_raw_inner,
            o0,
        );
        let raw_unit = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_inner,
                from: t_raw_inner,
                to: t_raw_unit,
            },
            t_raw_unit,
            o0,
        );
        let fn_def = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            t_fndef_fmt,
            o0,
        );
        let fn_ptr = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: fn_def,
                from: t_fndef_fmt,
                to: t_fn_ptr,
            },
            t_fn_ptr,
            o0,
        );
        let ph = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: placeholder_ty,
                variant: 0,
                active_field: None,
                fields: vec![raw_unit, fn_ptr],
            },
            placeholder_ty,
            o0,
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ph)));
        let func = fb.finish();
        let mut acc = BoxScanAcc::default();
        // Simulate an unrelated `*const ()` observation elsewhere in the crate:
        acc.observed_zst_ptrs.insert(ZstKey::Unit);
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        acc
    };

    let core_fin = scan_fmt_erasure(t_core_arg_type).finalize(BoxFinalizeCtx {
        typed_heap_enabled: true,
        raw_alloc_reach: RawAllocReach::None,
        byte_views: ByteViewPlan::proxy_free_elide_scalar(),
        has_fallback_fn: false,
    });
    assert!(
        !core_fin.boxed_defs.contains(&inner_def),
        "core::fmt::rt::ArgumentType::Placeholder erasure must NOT pollute ZstKey::Unit and box Inner"
    );

    let user_fin = scan_fmt_erasure(t_user_arg_type).finalize(BoxFinalizeCtx {
        typed_heap_enabled: true,
        raw_alloc_reach: RawAllocReach::None,
        byte_views: ByteViewPlan::proxy_free_elide_scalar(),
        has_fallback_fn: false,
    });
    assert!(
        user_fin.boxed_defs.contains(&inner_def),
        "fake user-crate Placeholder enum MUST fail closed and propagate ZstKey::Unit to Inner"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "positive and fail-closed regression test for 2-step direct-ref and scalar Placeholder erasures"
)]
fn fmt_placeholder_direct_ref_and_scalar_erasure_does_not_poison_boxed_defs() {
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, Proj, RCallee, RTerm, Root};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, CastKind, ConstTree, DirectItemRef, ItemId, Signature,
    };
    use mires_object::jir::types::{
        AdtKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth,
        JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, SigAbi,
        SigDescriptor, StructMeta, TypeDescriptor, TypeKind, VariantDescriptor,
    };
    use std::num::NonZeroU64;

    const CORE_CRATE: u64 = 1;
    const USER_CRATE: u64 = 2;

    let mut interns = Interns::new();
    let s_frag = interns.intern_str("Fragment");
    let s_node = interns.intern_str("NodeData");
    let s_f_frag = interns.intern_str("frag");
    let s_f_off = interns.intern_str("offset");
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_placeholder = interns.intern_str("Placeholder");
    let s_count = interns.intern_str("Count");
    let s_value = interns.intern_str("value");
    let s_formatter = interns.intern_str("formatter");
    let s_fmt_fn = interns.intern_str("ref_frag_display_fmt");
    let s_sink_fn = interns.intern_str("observe_field_ref");

    let nz1 = NonZeroU64::new(1).expect("align");
    let nz4 = NonZeroU64::new(4).expect("align");
    let ptr_layout = LayoutFacts::sized(4, nz4);
    let ptr_js = |id: TypeId, form: PointerForm| JsFacts {
        shape: JsShape::Pointer(form),
        ..JsFacts::plain(id)
    };

    let t_unit = TypeId(1);
    let t_usize = TypeId(2);
    let t_frag = TypeId(3);
    let t_ref_frag = TypeId(4);
    let t_ref_ref_frag = TypeId(5);
    let t_raw_ref_frag = TypeId(6);
    let t_ref_usize = TypeId(7);
    let t_raw_usize = TypeId(8);
    let t_raw_unit = TypeId(9);
    let t_node = TypeId(10);
    let t_ref_node = TypeId(11);
    let t_core_result = TypeId(12);
    let t_fn_ptr = TypeId(13);
    let t_fndef_fmt = TypeId(14);
    let t_core_arg_type = TypeId(15);
    let t_user_arg_type = TypeId(16);

    let frag_def = DefinitionId {
        crate_id: USER_CRATE,
        local_hash: 10,
    };
    let node_def = DefinitionId {
        crate_id: USER_CRATE,
        local_hash: 11,
    };

    interns.intern_type(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, nz1),
        js: JsFacts::plain(t_unit),
    });
    interns.intern_type(TypeDescriptor {
        id: t_usize,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: ptr_layout,
        js: JsFacts::plain(t_usize),
    });
    let mut frag_fields = IndexVec::new();
    frag_fields.push(FieldDescriptor {
        key: FieldKey::Name(s_f_off),
        ty: t_usize,
        offset: 0,
    });
    interns.intern_type(TypeDescriptor {
        id: t_frag,
        name: Some(s_frag),
        kind: TypeKind::Adt {
            def: frag_def,
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_frag,
                fields: frag_fields,
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_frag)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_frag,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_frag,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_frag, PointerForm::Thin),
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_ref_frag,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_ref_frag,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_ref_frag, PointerForm::Slot),
    });
    interns.intern_type(TypeDescriptor {
        id: t_raw_ref_frag,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_ref_frag,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_raw_ref_frag, PointerForm::Slot),
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_usize,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_usize,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_usize, PointerForm::Slot),
    });
    interns.intern_type(TypeDescriptor {
        id: t_raw_usize,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_usize,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_raw_usize, PointerForm::Slot),
    });
    interns.intern_type(TypeDescriptor {
        id: t_raw_unit,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_unit,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_raw_unit, PointerForm::Thin),
    });
    let mut node_fields = IndexVec::new();
    node_fields.push(FieldDescriptor {
        key: FieldKey::Name(s_f_frag),
        ty: t_ref_frag,
        offset: 0,
    });
    node_fields.push(FieldDescriptor {
        key: FieldKey::Name(s_f_off),
        ty: t_usize,
        offset: 4,
    });
    interns.intern_type(TypeDescriptor {
        id: t_node,
        name: Some(s_node),
        kind: TypeKind::Adt {
            def: node_def,
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node,
                fields: node_fields,
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_node)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_node,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_node,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_node, PointerForm::Thin),
    });
    interns.intern_type(TypeDescriptor {
        id: t_core_result,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: CORE_CRATE,
                local_hash: 99,
            },
            args: vec![t_unit, t_unit],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_err,
                        logical_discr: 1,
                        fields: IndexVec::new(),
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: Some(mires_object::jir::types::VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta {
                    structural_eq: false,
                    boundary_kind: EnumBoundaryKind::Result,
                },
            },
        },
        layout: LayoutFacts::sized(1, nz1),
        js: JsFacts::plain(t_core_result),
    });
    let sig_id = interns.intern_sig(SigDescriptor {
        inputs: vec![t_raw_unit],
        output: t_core_result,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    interns.intern_type(TypeDescriptor {
        id: t_fn_ptr,
        name: None,
        kind: TypeKind::FnPtr { sig: sig_id },
        layout: ptr_layout,
        js: JsFacts::plain(t_fn_ptr),
    });
    interns.intern_type(TypeDescriptor {
        id: t_fndef_fmt,
        name: None,
        kind: TypeKind::FnDef {
            def: DefinitionId {
                crate_id: USER_CRATE,
                local_hash: 50,
            },
            sig: sig_id,
            instance: Some(DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: USER_CRATE,
                        local_hash: 50,
                    },
                    instantiation: 0,
                },
                link_name: s_fmt_fn,
            }),
        },
        layout: LayoutFacts::sized(0, nz1),
        js: JsFacts::plain(t_fndef_fmt),
    });
    let mk_placeholder_enum = |id: TypeId, crate_id: u64| {
        let mut ph_fields = IndexVec::new();
        ph_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_value),
            ty: t_raw_unit,
            offset: 0,
        });
        ph_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_formatter),
            ty: t_fn_ptr,
            offset: 4,
        });
        let mut count_fields = IndexVec::new();
        count_fields.push(FieldDescriptor {
            key: FieldKey::Index(0),
            ty: t_usize,
            offset: 0,
        });
        let mut variants = IndexVec::new();
        variants.push(VariantDescriptor {
            name: s_placeholder,
            logical_discr: 0,
            fields: ph_fields,
        });
        variants.push(VariantDescriptor {
            name: s_count,
            logical_discr: 1,
            fields: count_fields,
        });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id,
                    local_hash: 88,
                },
                args: vec![],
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
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts::plain(id),
        }
    };
    interns.intern_type(mk_placeholder_enum(t_core_arg_type, CORE_CRATE));
    interns.intern_type(mk_placeholder_enum(t_user_arg_type, USER_CRATE));

    #[derive(Clone, Copy)]
    enum Mode {
        CorePlaceholderCast,
        CorePlaceholderRawView,
        FakeUserPlaceholder,
        EscapingDirectErasure,
    }

    let run = |mode: Mode| -> (BoxScanAcc, super::FinalizedBoxes) {
        let o0 = OriginId(0);
        let ret_ty = match mode {
            Mode::EscapingDirectErasure => t_raw_unit,
            Mode::FakeUserPlaceholder => t_user_arg_type,
            Mode::CorePlaceholderCast | Mode::CorePlaceholderRawView => t_core_arg_type,
        };
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: 201,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_node, t_ref_ref_frag, t_ref_usize],
                result: ret_ty,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_node = fb.param(t_ref_node, o0);
        let p_rr_frag = fb.param(t_ref_ref_frag, o0);
        let p_r_usize = fb.param(t_ref_usize, o0);

        // Borrow `&node.frag` and `&node.offset` and pass to an unknown callee so `node_def`
        // appears in `field_slot_containers[PtrOther]` and `field_slot_containers[Int]`.
        let b_frag = fb.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_node),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t_ref_frag,
                    },
                ],
                mutable: false,
            },
            t_ref_ref_frag,
            o0,
        );
        let b_off = fb.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_node),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 1,
                        ty: t_usize,
                    },
                ],
                mutable: false,
            },
            t_ref_usize,
            o0,
        );
        fb.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: USER_CRATE,
                            local_hash: 202,
                        },
                        instantiation: 0,
                    },
                    link_name: s_sink_fn,
                },
                args: vec![b_frag, b_off],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            o0,
        );

        // 2-step `NonNull::from_ref(&self).cast::<()>()` on `&&Fragment` and `&usize`.
        let raw_ref_frag = match mode {
            Mode::CorePlaceholderRawView => fb.op(
                e,
                OpKind::RawView {
                    root: Root::Value(p_rr_frag),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_raw_ref_frag,
                o0,
            ),
            Mode::CorePlaceholderCast | Mode::FakeUserPlaceholder | Mode::EscapingDirectErasure => {
                fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: p_rr_frag,
                        from: t_ref_ref_frag,
                        to: t_raw_ref_frag,
                    },
                    t_raw_ref_frag,
                    o0,
                )
            }
        };
        let erased_frag = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_ref_frag,
                from: t_raw_ref_frag,
                to: t_raw_unit,
            },
            t_raw_unit,
            o0,
        );
        let raw_usize = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_r_usize,
                from: t_ref_usize,
                to: t_raw_usize,
            },
            t_raw_usize,
            o0,
        );
        let erased_usize = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_usize,
                from: t_raw_usize,
                to: t_raw_unit,
            },
            t_raw_unit,
            o0,
        );

        match mode {
            Mode::EscapingDirectErasure => {
                fb.terminate(e, RTerm::Return(Some(erased_frag)));
            }
            Mode::CorePlaceholderCast
            | Mode::CorePlaceholderRawView
            | Mode::FakeUserPlaceholder => {
                let ph_ty = if matches!(mode, Mode::FakeUserPlaceholder) {
                    t_user_arg_type
                } else {
                    t_core_arg_type
                };
                let fn_def = fb.op(e, OpKind::Const(ConstTree::Unit), t_fndef_fmt, o0);
                let fn_ptr = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: fn_def,
                        from: t_fndef_fmt,
                        to: t_fn_ptr,
                    },
                    t_fn_ptr,
                    o0,
                );
                let _ph_usize = fb.op(
                    e,
                    OpKind::Aggregate {
                        ty: ph_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![erased_usize, fn_ptr],
                    },
                    ph_ty,
                    o0,
                );
                let ph_frag = fb.op(
                    e,
                    OpKind::Aggregate {
                        ty: ph_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![erased_frag, fn_ptr],
                    },
                    ph_ty,
                    o0,
                );
                fb.terminate(e, RTerm::Return(Some(ph_frag)));
            }
        }

        let func = fb.finish();
        let mut acc = BoxScanAcc::default();
        // Simulate an unrelated `*const ()` observation elsewhere in the crate.
        acc.observed_zst_ptrs.insert(ZstKey::Unit);
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        let plan = acc.clone().finalize(BoxFinalizeCtx {
            typed_heap_enabled: true,
            raw_alloc_reach: RawAllocReach::None,
            byte_views: ByteViewPlan::proxy_free_elide_scalar(),
            has_fallback_fn: false,
        });
        (acc, plan)
    };

    for (label, mode) in [
        ("PointerCoercion", Mode::CorePlaceholderCast),
        ("RawView(&raw const *x)", Mode::CorePlaceholderRawView),
    ] {
        let (acc, plan) = run(mode);
        assert!(
            acc.ref_to_raw_slot_ptrs.is_empty() && acc.slot_to_zst_edges.is_empty(),
            "{label} core Placeholder direct-ref/scalar erasure must NOT record slot raw-ptr/ZST edges: ref_to_raw={:?}, zst_edges={:?}",
            acc.ref_to_raw_slot_ptrs,
            acc.slot_to_zst_edges
        );
        assert!(
            !plan.boxed_defs.contains(&node_def) && !plan.boxed_defs.contains(&frag_def),
            "{label} core Placeholder direct-ref/scalar erasure must NOT box NodeData or Fragment"
        );
    }

    let (_fake_acc, fake_plan) = run(Mode::FakeUserPlaceholder);
    assert!(
        fake_plan.boxed_defs.contains(&node_def),
        "fake user-crate Placeholder for &&Fragment MUST fail closed and box NodeData"
    );

    let (esc_acc, esc_plan) = run(Mode::EscapingDirectErasure);
    assert!(
        !esc_acc.slot_to_zst_edges.is_empty() && esc_plan.boxed_defs.contains(&node_def),
        "escaping non-Placeholder 2-step &&Fragment -> *const () erasure MUST fail closed and box NodeData"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers per-principal dyn_unref isolation, DynUpcast propagation, safe immutable downcast_ref, and fail-closed hazards"
)]
fn per_principal_dyn_unref_and_safe_immut_downcast_ref() {
    #[derive(Clone, Copy)]
    enum Mode {
        UnrefTraitA,
        SafeImmutDowncastAny,
        FailMutDowncastAny,
        FailOffsetDowncastAny,
        FailOpaqueDynUnref,
    }

    let run = |mode: Mode| {
        let mut interns = Interns::new();
        let o0 = OriginId(0);
        let u32_ty = TypeId(1);
        let u8_ty = TypeId(2);
        let raw_u8_ty = TypeId(3);
        let impl_a_ty = TypeId(10);
        let impl_b_ty = TypeId(11);
        let impl_sub_ty = TypeId(12);
        let impl_any_ty = TypeId(13);
        let ref_a_ty = TypeId(20);
        let ref_b_ty = TypeId(21);
        let ref_sub_ty = TypeId(22);
        let ref_any_ty = TypeId(23);
        let raw_any_const_ty = TypeId(24);
        let raw_any_mut_ty = TypeId(25);
        let dyn_a_ty = TypeId(30);
        let dyn_b_ty = TypeId(31);
        let dyn_sub_ty = TypeId(32);
        let dyn_any_ty = TypeId(33);
        let dyn_opaque_ty = TypeId(34);
        let ref_dyn_a_ty = TypeId(40);
        let ref_dyn_b_ty = TypeId(41);
        let ref_dyn_sub_ty = TypeId(42);
        let ref_dyn_any_ty = TypeId(43);
        let ref_dyn_opaque_ty = TypeId(44);
        let raw_dyn_a_ty = TypeId(50);
        let raw_dyn_any_const_ty = TypeId(51);
        let raw_dyn_any_mut_ty = TypeId(52);
        let raw_dyn_opaque_ty = TypeId(53);
        let isize_ty = TypeId(60);

        let def_impl_a = DefinitionId {
            crate_id: 2,
            local_hash: 1,
        };
        let def_impl_b = DefinitionId {
            crate_id: 2,
            local_hash: 2,
        };
        let def_impl_sub = DefinitionId {
            crate_id: 2,
            local_hash: 3,
        };
        let def_impl_any = DefinitionId {
            crate_id: 2,
            local_hash: 4,
        };
        let def_trait_a = DefinitionId {
            crate_id: 2,
            local_hash: 100,
        };
        let def_trait_b = DefinitionId {
            crate_id: 2,
            local_hash: 101,
        };
        let def_trait_sub = DefinitionId {
            crate_id: 2,
            local_hash: 102,
        };
        let def_trait_any = DefinitionId {
            crate_id: 2,
            local_hash: 103,
        };

        interns.types.insert(mk_desc(
            u32_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            u8_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            isize_ty,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            raw_u8_ty,
            TypeKind::RawPointer {
                mutable: true,
                pointee: u8_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));

        for (ty, def, name_str) in [
            (impl_a_ty, def_impl_a, "ImplA"),
            (impl_b_ty, def_impl_b, "ImplB"),
            (impl_sub_ty, def_impl_sub, "ImplSub"),
            (impl_any_ty, def_impl_any, "ImplAny"),
        ] {
            let s = interns.intern_str(name_str);
            let s_v = interns.intern_str("v");
            interns.types.insert(mk_desc(
                ty,
                TypeKind::Adt {
                    def,
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: s,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_v),
                            ty: u32_ty,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                },
                4,
                true,
                None,
            ));
            interns.types.get_mut(ty).unwrap().name = Some(s);
        }

        for (rty, pt) in [
            (ref_a_ty, impl_a_ty),
            (ref_b_ty, impl_b_ty),
            (ref_sub_ty, impl_sub_ty),
            (ref_any_ty, impl_any_ty),
        ] {
            interns.types.insert(mk_desc(
                rty,
                TypeKind::Reference {
                    mutable: false,
                    pointee: pt,
                },
                4,
                false,
                Some(PointerForm::Thin),
            ));
        }
        interns.types.insert(mk_desc(
            raw_any_const_ty,
            TypeKind::RawPointer {
                mutable: false,
                pointee: impl_any_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_desc(
            raw_any_mut_ty,
            TypeKind::RawPointer {
                mutable: true,
                pointee: impl_any_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));

        for (dty, principal) in [
            (dyn_a_ty, Some(def_trait_a)),
            (dyn_b_ty, Some(def_trait_b)),
            (dyn_sub_ty, Some(def_trait_sub)),
            (dyn_any_ty, Some(def_trait_any)),
            (dyn_opaque_ty, None),
        ] {
            let mut d = mk_desc(
                dty,
                TypeKind::Dynamic {
                    principal: principal.map(mires_object::jir::semantic::TraitRefKey::non_generic),
                    auto: Vec::new(),
                },
                0,
                true,
                None,
            );
            d.layout = LayoutFacts {
                shape: mires_object::jir::types::LayoutShape::Unsized {
                    prefix_size: 0,
                    align: std::num::NonZeroU64::new(1).unwrap(),
                },
                drop: mires_object::jir::types::DropKind::None,
            };
            interns.types.insert(d);
        }
        for (rty, dty) in [
            (ref_dyn_a_ty, dyn_a_ty),
            (ref_dyn_b_ty, dyn_b_ty),
            (ref_dyn_sub_ty, dyn_sub_ty),
            (ref_dyn_any_ty, dyn_any_ty),
            (ref_dyn_opaque_ty, dyn_opaque_ty),
        ] {
            interns.types.insert(mk_desc(
                rty,
                TypeKind::Reference {
                    mutable: false,
                    pointee: dty,
                },
                8,
                false,
                Some(PointerForm::FatDyn),
            ));
        }
        for (rty, dty, mutable) in [
            (raw_dyn_a_ty, dyn_a_ty, false),
            (raw_dyn_any_const_ty, dyn_any_ty, false),
            (raw_dyn_any_mut_ty, dyn_any_ty, true),
            (raw_dyn_opaque_ty, dyn_opaque_ty, false),
        ] {
            interns.types.insert(mk_desc(
                rty,
                TypeKind::RawPointer {
                    mutable,
                    pointee: dty,
                },
                8,
                false,
                Some(PointerForm::FatDyn),
            ));
        }

        let fn_item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 500,
            },
            instantiation: 0,
        };
        let mut fb = FuncBuilder::new(
            fn_item,
            Signature {
                arguments: Vec::new(),
                result: u32_ty,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_a = fb.param(ref_a_ty, o0);
        let p_b = fb.param(ref_b_ty, o0);
        let p_sub = fb.param(ref_sub_ty, o0);
        let p_any = fb.param(ref_any_ty, o0);

        let d_a = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_a,
                from: ref_a_ty,
                to: ref_dyn_a_ty,
            },
            ref_dyn_a_ty,
            o0,
        );
        let _d_b = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_b,
                from: ref_b_ty,
                to: ref_dyn_b_ty,
            },
            ref_dyn_b_ty,
            o0,
        );
        let d_sub = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_sub,
                from: ref_sub_ty,
                to: ref_dyn_sub_ty,
            },
            ref_dyn_sub_ty,
            o0,
        );
        let _upcast_sub_to_a = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::DynUpcast { slot: Some(3) },
                v: d_sub,
                from: ref_dyn_sub_ty,
                to: ref_dyn_a_ty,
            },
            ref_dyn_a_ty,
            o0,
        );
        let d_any = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_any,
                from: ref_any_ty,
                to: ref_dyn_any_ty,
            },
            ref_dyn_any_ty,
            o0,
        );

        match mode {
            Mode::UnrefTraitA => {
                let raw_a = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: d_a,
                        from: ref_dyn_a_ty,
                        to: raw_dyn_a_ty,
                    },
                    raw_dyn_a_ty,
                    o0,
                );
                let _erased = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw_a,
                        from: raw_dyn_a_ty,
                        to: raw_u8_ty,
                    },
                    raw_u8_ty,
                    o0,
                );
            }
            Mode::SafeImmutDowncastAny => {
                let raw_any = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: d_any,
                        from: ref_dyn_any_ty,
                        to: raw_dyn_any_const_ty,
                    },
                    raw_dyn_any_const_ty,
                    o0,
                );
                let raw_conc = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw_any,
                        from: raw_dyn_any_const_ty,
                        to: raw_any_const_ty,
                    },
                    raw_any_const_ty,
                    o0,
                );
                let _reborrow = fb.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(raw_conc),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    ref_any_ty,
                    o0,
                );
            }
            Mode::FailMutDowncastAny => {
                let raw_any = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: d_any,
                        from: ref_dyn_any_ty,
                        to: raw_dyn_any_const_ty,
                    },
                    raw_dyn_any_const_ty,
                    o0,
                );
                let _raw_mut = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw_any,
                        from: raw_dyn_any_const_ty,
                        to: raw_any_mut_ty,
                    },
                    raw_any_mut_ty,
                    o0,
                );
            }
            Mode::FailOffsetDowncastAny => {
                let raw_any = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: d_any,
                        from: ref_dyn_any_ty,
                        to: raw_dyn_any_const_ty,
                    },
                    raw_dyn_any_const_ty,
                    o0,
                );
                let raw_conc = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw_any,
                        from: raw_dyn_any_const_ty,
                        to: raw_any_const_ty,
                    },
                    raw_any_const_ty,
                    o0,
                );
                let c1 = fb.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    isize_ty,
                    o0,
                );
                let _off = fb.op(
                    e,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: raw_conc,
                        r: c1,
                        ty: raw_any_const_ty,
                    },
                    raw_any_const_ty,
                    o0,
                );
            }
            Mode::FailOpaqueDynUnref => {
                let d_op = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: p_a,
                        from: ref_a_ty,
                        to: ref_dyn_opaque_ty,
                    },
                    ref_dyn_opaque_ty,
                    o0,
                );
                let raw_op = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: d_op,
                        from: ref_dyn_opaque_ty,
                        to: raw_dyn_opaque_ty,
                    },
                    raw_dyn_opaque_ty,
                    o0,
                );
                let _erased = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw_op,
                        from: raw_dyn_opaque_ty,
                        to: raw_u8_ty,
                    },
                    raw_u8_ty,
                    o0,
                );
            }
        }
        fb.terminate(e, RTerm::Return(None));
        let func = fb.finish();
        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        let plan = acc.clone().finalize(BoxFinalizeCtx {
            typed_heap_enabled: true,
            raw_alloc_reach: RawAllocReach::None,
            byte_views: ByteViewPlan::proxy_free_elide_scalar(),
            has_fallback_fn: false,
        });
        (
            acc,
            plan,
            (def_impl_a, def_impl_b, def_impl_sub, def_impl_any),
            (dyn_a_ty, dyn_any_ty),
        )
    };

    // 1. Per-principal isolation + supertrait upcast closure:
    let (acc_a, plan_a, (def_a, def_b, def_sub, def_any), (dyn_a, _)) = run(Mode::UnrefTraitA);
    assert!(acc_a.dyn_unref_principals.contains(&dyn_a));
    assert!(!acc_a.any_opaque_dyn_unref);
    assert!(
        plan_a.boxed_defs.contains(&def_a),
        "ImplA must be boxed when dyn TraitA is unref'd"
    );
    assert!(
        plan_a.boxed_defs.contains(&def_sub),
        "ImplSub (upcast dyn SubTrait -> dyn TraitA) must be boxed via upcast closure"
    );
    assert!(
        !plan_a.boxed_defs.contains(&def_b),
        "unrelated ImplB (dyn TraitB) must remain UNBOXED"
    );
    assert!(
        !plan_a.boxed_defs.contains(&def_any),
        "unrelated ImplAny (dyn Any) must remain UNBOXED"
    );

    // 2. Safe immutable dyn Any::downcast_ref:
    let (acc_safe, plan_safe, (def_a, def_b, def_sub, def_any), _) =
        run(Mode::SafeImmutDowncastAny);
    assert!(
        !acc_safe.has_any_dyn_unref(),
        "safe immutable dyn Any::downcast_ref must NOT trigger dyn_unref"
    );
    assert!(
        !plan_safe.boxed_defs.contains(&def_a)
            && !plan_safe.boxed_defs.contains(&def_b)
            && !plan_safe.boxed_defs.contains(&def_sub)
            && !plan_safe.boxed_defs.contains(&def_any),
        "safe immutable downcast_ref must leave ALL dyn types unboxed"
    );

    // 3. Fail-closed negative: mutable downcast or pointer offset on downcasted pointer:
    for (label, mode) in [
        ("mutable downcast", Mode::FailMutDowncastAny),
        ("offset on downcast", Mode::FailOffsetDowncastAny),
    ] {
        let (acc_fail, plan_fail, (_, def_b, _, def_any), (_, dyn_any)) = run(mode);
        assert!(
            acc_fail.dyn_unref_principals.contains(&dyn_any),
            "{label} MUST fail closed and record dyn Any principal"
        );
        assert!(
            plan_fail.boxed_defs.contains(&def_any),
            "{label} MUST box ImplAny"
        );
        assert!(
            !plan_fail.boxed_defs.contains(&def_b),
            "{label} must still leave unrelated ImplB unboxed"
        );
    }

    // 4. Fail-closed negative: principal-less opaque dyn_unref boxes everything:
    let (acc_op, plan_op, (def_a, def_b, def_sub, def_any), _) = run(Mode::FailOpaqueDynUnref);
    assert!(acc_op.any_opaque_dyn_unref);
    assert!(
        plan_op.boxed_defs.contains(&def_a)
            && plan_op.boxed_defs.contains(&def_b)
            && plan_op.boxed_defs.contains(&def_sub)
            && plan_op.boxed_defs.contains(&def_any),
        "opaque principal-less dyn_unref MUST fail closed and box all dyn_unsized defs"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers StrictEqOnly and SoleAdtMapKey from_ref identity-only tracking plus Deref and Offset fail-closed checks"
)]
fn identity_only_from_ref_keeps_boxed_defs_empty_and_plain_box_only_false() {
    #[derive(Clone, Copy)]
    enum Mode {
        StrictPtrEq,
        SoleAdtMapKey,
        FailDeref,
        FailEscapeCall,
        FailExposeAddr,
        FailOffset,
    }

    let run = |mode: Mode| {
        let mut interns = Interns::new();
        let o0 = OriginId(0);
        let u32_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let isize_ty = TypeId(3);
        let schema_ty = TypeId(10);
        let ref_schema_ty = TypeId(11);
        let raw_schema_ty = TypeId(12);
        let map_ty = TypeId(13);
        let ref_map_ty = TypeId(14);
        let schema_def = DefinitionId {
            crate_id: 3,
            local_hash: 1,
        };
        let map_def = DefinitionId {
            crate_id: 3,
            local_hash: 2,
        };
        let schema_name = interns.intern_str("Schema");
        let map_name = interns.intern_str("HashMap");
        let map_get_name = interns.intern_str("hash_map_get");

        interns.types.insert(mk_desc(
            u32_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns
            .types
            .insert(mk_desc(bool_ty, TypeKind::Bool, 1, false, None));
        interns.types.insert(mk_desc(
            isize_ty,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        let s_id = interns.intern_str("id");
        interns.types.insert(mk_desc(
            schema_ty,
            TypeKind::Adt {
                def: schema_def,
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: schema_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_id),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
            },
            4,
            true,
            None,
        ));
        interns.types.get_mut(schema_ty).unwrap().name = Some(schema_name);
        interns.types.insert(mk_desc(
            ref_schema_ty,
            TypeKind::Reference {
                mutable: false,
                pointee: schema_ty,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_desc(
            raw_schema_ty,
            TypeKind::RawPointer {
                mutable: false,
                pointee: schema_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_desc(
            map_ty,
            TypeKind::Adt {
                def: map_def,
                args: vec![raw_schema_ty, u32_ty],
                kind: AdtKind::Struct {
                    name: map_name,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: mires_object::jir::types::StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
            },
            8,
            true,
            None,
        ));
        interns.types.get_mut(map_ty).unwrap().name = Some(map_name);
        interns.types.insert(mk_desc(
            ref_map_ty,
            TypeKind::Reference {
                mutable: false,
                pointee: map_ty,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));

        let fn_item = ItemId {
            definition: DefinitionId {
                crate_id: 3,
                local_hash: 99,
            },
            instantiation: 0,
        };
        let mut fb = FuncBuilder::new(
            fn_item,
            Signature {
                arguments: Vec::new(),
                result: bool_ty,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_a = fb.param(ref_schema_ty, o0);
        let p_b = fb.param(ref_schema_ty, o0);
        let p_map = fb.param(ref_map_ty, o0);

        let raw_a = fb.op(
            e,
            OpKind::RawView {
                root: Root::Value(p_a),
                path: vec![Proj::Deref],
                mutable: false,
            },
            raw_schema_ty,
            o0,
        );
        match mode {
            Mode::StrictPtrEq => {
                let raw_b = fb.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(p_b),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    raw_schema_ty,
                    o0,
                );
                let _eq = fb.op(
                    e,
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: raw_a,
                        r: raw_b,
                        ty: raw_schema_ty,
                    },
                    bool_ty,
                    o0,
                );
            }
            Mode::SoleAdtMapKey => {
                let _res = fb.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 3,
                                    local_hash: 200,
                                },
                                instantiation: 0,
                            },
                            link_name: map_get_name,
                        },
                        args: vec![p_map, raw_a],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    bool_ty,
                    o0,
                );
            }
            Mode::FailDeref => {
                let _d = fb.op(e, OpKind::Deref(raw_a), schema_ty, o0);
            }
            Mode::FailEscapeCall => {
                fb.effect(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 3,
                                    local_hash: 201,
                                },
                                instantiation: 0,
                            },
                            link_name: map_get_name,
                        },
                        args: vec![raw_a],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    o0,
                );
            }
            Mode::FailExposeAddr => {
                let _addr = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: raw_a,
                        from: raw_schema_ty,
                        to: u32_ty,
                    },
                    u32_ty,
                    o0,
                );
            }
            Mode::FailOffset => {
                let c1 = fb.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    isize_ty,
                    o0,
                );
                let _off = fb.op(
                    e,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: raw_a,
                        r: c1,
                        ty: raw_schema_ty,
                    },
                    raw_schema_ty,
                    o0,
                );
            }
        }
        fb.terminate(e, RTerm::Return(None));
        let func = fb.finish();
        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        let plan = acc.clone().finalize(BoxFinalizeCtx {
            typed_heap_enabled: true,
            raw_alloc_reach: RawAllocReach::None,
            byte_views: ByteViewPlan::proxy_free_elide_scalar(),
            has_fallback_fn: false,
        });
        (acc, plan, schema_def)
    };

    for (label, mode) in [
        ("strict ptr::eq", Mode::StrictPtrEq),
        ("sole-ADT HashMap key", Mode::SoleAdtMapKey),
    ] {
        let (acc, plan, schema_def) = run(mode);
        assert!(
            acc.has_identity_only_raw_ptrs,
            "{label}: must record has_identity_only_raw_ptrs"
        );
        assert!(
            !plan.boxed_defs.contains(&schema_def),
            "{label}: Schema must NOT be added to boxed_defs"
        );
        assert!(
            !plan.plain_box_only,
            "{label}: plain_box_only MUST stay false so __rt.box preserves _boxed identity caching"
        );
    }

    for (label, mode) in [
        ("deref of RawView", Mode::FailDeref),
        ("escaping direct call on RawView", Mode::FailEscapeCall),
    ] {
        let (acc, _plan, schema_def) = run(mode);
        assert!(
            !acc.has_identity_only_raw_ptrs
                && (acc.boxed.boxed_defs.contains(&schema_def)
                    || acc.copy_one_boxed.boxed_defs.contains(&schema_def)),
            "{label}: MUST reject identity-only classification and record Schema in acc.boxed/copy_one_boxed"
        );
    }

    for (label, mode) in [
        ("exposed pointer address cast", Mode::FailExposeAddr),
        ("offset of RawView", Mode::FailOffset),
    ] {
        let (_acc, plan, schema_def) = run(mode);
        assert!(
            plan.boxed_defs.contains(&schema_def),
            "{label}: MUST fail closed and add Schema to boxed_defs"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies 1-level pointee splitting of FieldSlotKey::Ptr* and fail-closed PtrOpaque wildcard matching"
)]
fn field_slot_key_splits_ptr_by_pointee_and_ptr_opaque_fails_closed() {
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, Proj, RTerm, Root};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, CastKind, ItemId, Signature};
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, PointerForm, StructMeta, TypeDescriptor, TypeKind,
    };
    use std::num::NonZeroU64;

    let mut interns = Interns::new();
    let o0 = OriginId(0);
    let nz4 = NonZeroU64::new(4).unwrap();
    let mk_desc =
        |id: TypeId, kind: TypeKind, size: u64, indirect: bool, ptr_form: Option<PointerForm>| {
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: if size == 0 {
                    LayoutFacts::zst()
                } else {
                    LayoutFacts::sized(size, nz4)
                },
                js: JsFacts {
                    is_indirect: indirect,
                    needs_clone: indirect,
                    shape: ptr_form.map_or(JsShape::Plain, JsShape::Pointer),
                    ..JsFacts::plain(id)
                },
            }
        };

    let unit_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let a_ty = TypeId(3);
    let b_ty = TypeId(4);
    let opaque_ty = TypeId(5);
    let ref_a_ty = TypeId(6);
    let raw_a_ty = TypeId(7);
    let ref_b_ty = TypeId(8);
    let ref_u32_ty = TypeId(9);
    let raw_opaque_ty = TypeId(10);
    let box_a_ty = TypeId(11);
    let box_b_ty = TypeId(12);
    let box_u32_ty = TypeId(13);
    let ref_box_a_ty = TypeId(14);
    let ref_box_b_ty = TypeId(15);
    let ref_box_u32_ty = TypeId(16);
    let raw_ref_a_ty = TypeId(17);
    let raw_ref_b_ty = TypeId(18);
    let raw_ref_u32_ty = TypeId(19);

    let def_a = DefinitionId {
        crate_id: 9,
        local_hash: 1,
    };
    let def_b = DefinitionId {
        crate_id: 9,
        local_hash: 2,
    };
    let def_box_a = DefinitionId {
        crate_id: 9,
        local_hash: 3,
    };
    let def_box_b = DefinitionId {
        crate_id: 9,
        local_hash: 4,
    };
    let def_box_u32 = DefinitionId {
        crate_id: 9,
        local_hash: 5,
    };

    let s_a = interns.intern_str("A");
    let s_b = interns.intern_str("B");
    let s_ba = interns.intern_str("BoxA");
    let s_bb = interns.intern_str("BoxB");
    let s_bu = interns.intern_str("BoxU32");
    let s_f = interns.intern_str("f");

    interns
        .types
        .insert(mk_desc(unit_ty, TypeKind::Tuple(vec![]), 0, false, None));
    interns.types.insert(mk_desc(
        u32_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        None,
    ));
    let mk_struct = |id: TypeId, def: DefinitionId, name, field_ty: TypeId| {
        let mut fields = IndexVec::new();
        fields.push(FieldDescriptor {
            key: FieldKey::Name(s_f),
            ty: field_ty,
            offset: 0,
        });
        mk_desc(
            id,
            TypeKind::Adt {
                def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields,
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
            None,
        )
    };
    interns.types.insert(mk_struct(a_ty, def_a, s_a, u32_ty));
    interns.types.insert(mk_struct(b_ty, def_b, s_b, u32_ty));
    interns
        .types
        .insert(mk_desc(opaque_ty, TypeKind::Opaque, 0, false, None));
    interns.types.insert(mk_desc(
        ref_a_ty,
        TypeKind::Reference {
            pointee: a_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    interns.types.insert(mk_desc(
        raw_a_ty,
        TypeKind::RawPointer {
            pointee: a_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(mk_desc(
        ref_b_ty,
        TypeKind::Reference {
            pointee: b_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    interns.types.insert(mk_desc(
        ref_u32_ty,
        TypeKind::Reference {
            pointee: u32_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(mk_desc(
        raw_opaque_ty,
        TypeKind::RawPointer {
            pointee: opaque_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns
        .types
        .insert(mk_struct(box_a_ty, def_box_a, s_ba, ref_a_ty));
    interns
        .types
        .insert(mk_struct(box_b_ty, def_box_b, s_bb, ref_b_ty));
    interns
        .types
        .insert(mk_struct(box_u32_ty, def_box_u32, s_bu, ref_u32_ty));
    interns.types.insert(mk_desc(
        ref_box_a_ty,
        TypeKind::Reference {
            pointee: box_a_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    interns.types.insert(mk_desc(
        ref_box_b_ty,
        TypeKind::Reference {
            pointee: box_b_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    interns.types.insert(mk_desc(
        ref_box_u32_ty,
        TypeKind::Reference {
            pointee: box_u32_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    interns.types.insert(mk_desc(
        raw_ref_a_ty,
        TypeKind::RawPointer {
            pointee: ref_a_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(mk_desc(
        raw_ref_b_ty,
        TypeKind::RawPointer {
            pointee: ref_b_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(mk_desc(
        raw_ref_u32_ty,
        TypeKind::RawPointer {
            pointee: ref_u32_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));

    // Build a function that takes `&BoxA`, `&BoxB`, `&BoxU32` (recording all 3 field-slot
    // containers) and exposes a raw pointer ONLY to `BoxA.f` (`&&A` -> `*const &A`).
    let build_base_acc = || -> BoxScanAcc {
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 100,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ref_box_a_ty, ref_box_b_ty, ref_box_u32_ty],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_ba = fb.param(ref_box_a_ty, o0);
        let p_bb = fb.param(ref_box_b_ty, o0);
        let p_bu = fb.param(ref_box_u32_ty, o0);

        let _r_a = fb.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_ba),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: ref_a_ty,
                    },
                ],
                mutable: false,
            },
            raw_a_ty,
            o0,
        );
        let _r_b = fb.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_bb),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: ref_b_ty,
                    },
                ],
                mutable: false,
            },
            ref_b_ty,
            o0,
        );
        let _r_u = fb.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_bu),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: ref_u32_ty,
                    },
                ],
                mutable: false,
            },
            ref_u32_ty,
            o0,
        );
        // Take non-observed raw views of `BoxB.f` and `BoxU32.f` as well (recording
        // `PtrAdt(def_b)` and `PtrInt(W32, false)` in `ref_to_raw_slot_ptrs`), while ONLY
        // exposing `BoxA.f`'s address (`PtrAdt(def_a)` in `observed_slot_ptrs`).
        let _raw_fb = fb.op(
            e,
            OpKind::RawView {
                root: Root::Value(p_bb),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: ref_b_ty,
                    },
                ],
                mutable: false,
            },
            raw_ref_b_ty,
            o0,
        );
        let _raw_fu = fb.op(
            e,
            OpKind::RawView {
                root: Root::Value(p_bu),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: ref_u32_ty,
                    },
                ],
                mutable: false,
            },
            raw_ref_u32_ty,
            o0,
        );
        // Observe `FieldSlotKey::PtrAdt(def_a)` via a raw pointer `*const (&A)` to `BoxA.f`.
        let raw_fa = fb.op(
            e,
            OpKind::RawView {
                root: Root::Value(p_ba),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: ref_a_ty,
                    },
                ],
                mutable: false,
            },
            raw_ref_a_ty,
            o0,
        );
        let _addr = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: raw_fa,
                from: raw_ref_a_ty,
                to: u32_ty,
            },
            u32_ty,
            o0,
        );
        fb.terminate(e, RTerm::Return(None));
        let func = fb.finish();
        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        acc
    };

    let mk_ctx = || BoxFinalizeCtx {
        typed_heap_enabled: true,
        raw_alloc_reach: RawAllocReach::None,
        byte_views: ByteViewPlan::proxy_free_elide_scalar(),
        has_fallback_fn: false,
    };

    // 1. Positive isolation: observing `PtrAdt(def_a)` boxes ONLY `BoxA`, leaving `BoxB` and
    //    `BoxU32` completely unboxed!
    let base = build_base_acc();
    let plan_iso = base.clone().finalize(mk_ctx());
    assert!(
        plan_iso.boxed_defs.contains(&def_box_a),
        "BoxA holding &A MUST be boxed when PtrAdt(def_a) is observed"
    );
    assert!(
        !plan_iso.boxed_defs.contains(&def_box_b),
        "BoxB holding &B must NOT be poisoned by PtrAdt(def_a)"
    );
    assert!(
        !plan_iso.boxed_defs.contains(&def_box_u32),
        "BoxU32 holding &u32 must NOT be poisoned by PtrAdt(def_a)"
    );

    // 2. Fail-closed: directly observing `PtrOpaque` must wildcard-match EVERY `Ptr*` container.
    let mut acc_opaque = base.clone();
    acc_opaque
        .observed_slot_ptrs
        .insert(FieldSlotKey::PtrOpaque);
    let plan_opaque = acc_opaque.finalize(mk_ctx());
    assert!(
        plan_opaque.boxed_defs.contains(&def_box_a)
            && plan_opaque.boxed_defs.contains(&def_box_b)
            && plan_opaque.boxed_defs.contains(&def_box_u32),
        "PtrOpaque observed MUST fail closed and box all Ptr* containers: {:?}",
        plan_opaque.boxed_defs
    );

    // 3. Fail-closed: `slot_ptr_edges` containing `(PtrOpaque, PtrAdt(def_a))` with `PtrAdt(def_a)`
    //    observed propagates backward to `PtrOpaque` and wildcard-boxes `BoxB` and `BoxU32`.
    let mut acc_edge = base;
    acc_edge.slot_ptr_edges.insert((
        FieldSlotKey::PtrOpaque,
        FieldSlotKey::PtrAdt(def_a, super::SlotArgKey::None),
    ));
    let plan_edge = acc_edge.finalize(mk_ctx());
    assert!(
        plan_edge.boxed_defs.contains(&def_box_b) && plan_edge.boxed_defs.contains(&def_box_u32),
        "slot_ptr_edges(PtrOpaque, PtrAdt(def_a)) with observed PtrAdt(def_a) MUST fail closed and box BoxB & BoxU32"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies CallSemantic::RawParts, OpKind::NativeMap direct key, and narrowed sole_adt_only embedding checks"
)]
fn identity_only_raw_parts_native_map_and_narrowed_sole_adt_only() {
    use mires_jir_ssa::repr::{
        FuncBuilder, NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp, NativeMapStorage,
        OpKind, Proj, RCallee, RTerm, Root,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{AbiSignature, CallSemantic, ItemId, Signature};
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, PointerForm, StructBoundaryKind, StructMeta, TypeDescriptor, TypeKind,
    };
    use std::num::NonZeroU64;

    let mut interns = Interns::new();
    let o0 = OriginId(0);
    let nz4 = NonZeroU64::new(4).unwrap();
    let mk_desc =
        |id: TypeId, kind: TypeKind, size: u64, indirect: bool, ptr_form: Option<PointerForm>| {
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, nz4),
                js: JsFacts {
                    is_indirect: indirect,
                    needs_clone: indirect,
                    shape: ptr_form.map_or(JsShape::Plain, JsShape::Pointer),
                    ..JsFacts::plain(id)
                },
            }
        };

    let u32_ty = TypeId(1);
    let bool_ty = TypeId(2);
    let schema_ty = TypeId(3);
    let ref_schema_ty = TypeId(4);
    let raw_schema_ty = TypeId(5);
    let map_ty = TypeId(6);
    let ref_map_ty = TypeId(7);
    let other_ty = TypeId(8);
    let wrap_ty = TypeId(9);

    let schema_def = DefinitionId {
        crate_id: 7,
        local_hash: 1,
    };
    let map_def = DefinitionId {
        crate_id: 7,
        local_hash: 2,
    };
    let other_def = DefinitionId {
        crate_id: 7,
        local_hash: 3,
    };
    let wrap_def = DefinitionId {
        crate_id: 7,
        local_hash: 4,
    };
    let dyn_ty = TypeId(99);

    let s_schema = interns.intern_str("Schema");
    let s_map = interns.intern_str("HashMap");
    let s_other = interns.intern_str("Other");
    let s_wrap = interns.intern_str("Wrap");
    let s_f = interns.intern_str("f");
    let s_entry_fn = interns.intern_str("hashmap_entry");

    interns.types.insert(mk_desc(
        u32_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        None,
    ));
    interns
        .types
        .insert(mk_desc(bool_ty, TypeKind::Bool, 1, false, None));
    let mk_struct = |id: TypeId, def: DefinitionId, name, fty: TypeId| {
        let mut fields = IndexVec::new();
        fields.push(FieldDescriptor {
            key: FieldKey::Name(s_f),
            ty: fty,
            offset: 0,
        });
        mk_desc(
            id,
            TypeKind::Adt {
                def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields,
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
            None,
        )
    };
    interns
        .types
        .insert(mk_struct(schema_ty, schema_def, s_schema, u32_ty));
    interns
        .types
        .insert(mk_struct(other_ty, other_def, s_other, u32_ty));
    interns
        .types
        .insert(mk_struct(wrap_ty, wrap_def, s_wrap, schema_ty));
    interns.types.insert(mk_desc(
        ref_schema_ty,
        TypeKind::Reference {
            pointee: schema_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    interns.types.insert(mk_desc(
        raw_schema_ty,
        TypeKind::RawPointer {
            pointee: schema_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(mk_desc(
        map_ty,
        TypeKind::Adt {
            def: map_def,
            args: vec![raw_schema_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_map,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
        None,
    ));
    interns.types.insert(mk_desc(
        ref_map_ty,
        TypeKind::Reference {
            pointee: map_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));

    #[derive(Clone, Copy)]
    enum Mode {
        RawPartsEntry,
        NativeMapDirectKey,
        FailNativeMapValSlot,
    }
    let scan_mode = |mode: Mode| -> BoxScanAcc {
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ref_schema_ty, ref_map_ty, u32_ty],
                result: bool_ty,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_s = fb.param(ref_schema_ty, o0);
        let p_m = fb.param(ref_map_ty, o0);
        let p_k = fb.param(u32_ty, o0);
        let raw_s = fb.op(
            e,
            OpKind::RawView {
                root: Root::Value(p_s),
                path: vec![Proj::Deref],
                mutable: false,
            },
            raw_schema_ty,
            o0,
        );
        match mode {
            Mode::RawPartsEntry => {
                let _ = fb.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 7,
                                    local_hash: 100,
                                },
                                instantiation: 0,
                            },
                            link_name: s_entry_fn,
                        },
                        args: vec![p_m, raw_s],
                        semantic: CallSemantic::RawParts,
                        track_caller: CallerLocation::None,
                    },
                    bool_ty,
                    o0,
                );
            }
            Mode::NativeMapDirectKey => {
                let _ = fb.op(
                    e,
                    OpKind::NativeMap(Box::new(NativeMapOp {
                        meta: NativeMapMeta {
                            map_ty,
                            key_ty: raw_schema_ty,
                            storage: NativeMapStorage::JsSet,
                            checks_hash_capacity: false,
                        },
                        action: NativeMapAction::Has {
                            map: p_m,
                            key: NativeMapKey::Direct {
                                val: raw_s,
                                is_bool: false,
                            },
                        },
                    })),
                    bool_ty,
                    o0,
                );
            }
            Mode::FailNativeMapValSlot => {
                fb.effect(
                    e,
                    OpKind::NativeMap(Box::new(NativeMapOp {
                        meta: NativeMapMeta {
                            map_ty,
                            key_ty: u32_ty,
                            storage: NativeMapStorage::JsMap {
                                val_ty: raw_schema_ty,
                                unboxed_values: false,
                                preserve_key: false,
                                is_btree_str: false,
                            },
                            checks_hash_capacity: false,
                        },
                        action: NativeMapAction::Insert {
                            map: p_m,
                            key: NativeMapKey::Direct {
                                val: p_k,
                                is_bool: false,
                            },
                            val: raw_s,
                        },
                    })),
                    o0,
                );
            }
        }
        fb.terminate(e, RTerm::Return(None));
        let func = fb.finish();
        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        acc
    };

    let mk_ctx = || BoxFinalizeCtx {
        typed_heap_enabled: true,
        raw_alloc_reach: RawAllocReach::None,
        byte_views: ByteViewPlan::proxy_free_elide_scalar(),
        has_fallback_fn: false,
    };

    // 1. Positive: `CallSemantic::RawParts` and `OpKind::NativeMap` direct key classify as
    //    `identity_map_key_ptrs` and stay unboxed with `plain_box_only == false`.
    for (label, mode) in [
        ("CallSemantic::RawParts", Mode::RawPartsEntry),
        ("OpKind::NativeMap direct key", Mode::NativeMapDirectKey),
    ] {
        let acc = scan_mode(mode);
        let plan = acc.clone().finalize(mk_ctx());
        assert!(
            acc.identity_map_key_ptrs.boxed_defs.contains(&schema_def),
            "{label}: must classify Schema into identity_map_key_ptrs"
        );
        assert!(
            !plan.boxed_defs.contains(&schema_def),
            "{label}: Schema must stay unboxed"
        );
        assert!(
            !plan.plain_box_only,
            "{label}: plain_box_only MUST stay false for _boxed identity caching"
        );
    }

    // 2. Negative: `OpKind::NativeMap` using raw ptr as VALUE slot MUST fail closed.
    let acc_val = scan_mode(Mode::FailNativeMapValSlot);
    assert!(
        !acc_val
            .identity_map_key_ptrs
            .boxed_defs
            .contains(&schema_def)
            && (acc_val.boxed.boxed_defs.contains(&schema_def)
                || acc_val.copy_one_boxed.boxed_defs.contains(&schema_def)),
        "NativeMap value-slot raw ptr MUST fail closed and box Schema"
    );

    // 3. Narrowed `sole_adt_only`: unrelated `dyn_unref_principals` + unrelated non-embedding
    //    boxed `Other` must NOT force `Schema` into `boxed_defs` (still keeps `plain_box_only=false`).
    let mut acc_unrelated = scan_mode(Mode::RawPartsEntry);
    acc_unrelated.dyn_unref_principals.insert(dyn_ty);
    acc_unrelated.needs_weakmap_box.insert(other_def);
    acc_unrelated.boxed.record(
        &interns.types,
        None,
        other_ty,
        &mut acc_unrelated.adt_inline_embeds,
    );
    let plan_unrelated = acc_unrelated.finalize(mk_ctx());
    assert!(
        plan_unrelated.boxed_defs.contains(&other_def),
        "Other must remain boxed so narrowed sole_adt_only is exercised against a non-empty boxed_defs"
    );
    assert!(
        !plan_unrelated.boxed_defs.contains(&schema_def),
        "unrelated dyn_unref_principals and non-embedding boxed Other must not box Schema"
    );
    assert!(
        !plan_unrelated.plain_box_only,
        "elided identity_map_key_ptrs MUST keep plain_box_only = false"
    );

    // 4. Fail-closed `sole_adt_only`: when a boxed `Wrap { f: Schema }` inline-embeds `Schema`,
    //    `Schema` MUST merge into `boxed_defs`!
    let mut acc_embed = scan_mode(Mode::RawPartsEntry);
    acc_embed.needs_weakmap_box.insert(wrap_def);
    acc_embed.boxed.record(
        &interns.types,
        None,
        wrap_ty,
        &mut acc_embed.adt_inline_embeds,
    );
    let plan_embed = acc_embed.finalize(mk_ctx());
    assert!(
        plan_embed.boxed_defs.contains(&schema_def),
        "boxed Wrap inline-embedding Schema MUST force Schema into boxed_defs"
    );

    // 5. Fail-closed `sole_adt_only`: `Schema` in `needs_weakmap_box` MUST merge into `boxed_defs`.
    let mut acc_wm = scan_mode(Mode::RawPartsEntry);
    acc_wm.needs_weakmap_box.insert(schema_def);
    let plan_wm = acc_wm.finalize(mk_ctx());
    assert!(
        plan_wm.boxed_defs.contains(&schema_def),
        "Schema in needs_weakmap_box MUST force Schema into boxed_defs"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "builds generic PtrAdt wrapper TypeTable fixture and verifies 2-level isolation + PtrOpaque fail-closed"
)]
fn ptr_adt_generic_wrapper_slot_keys_isolate_distinct_payload_types() {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, PointerForm, StructMeta, TypeDescriptor, TypeKind,
    };
    use std::num::NonZeroU64;

    let mut interns = Interns::new();
    let nz4 = NonZeroU64::new(4).unwrap();
    let nz8 = NonZeroU64::new(8).unwrap();
    let s_rc_inner = interns.intern_str("RcInner");
    let s_refcell = interns.intern_str("RefCell");
    let s_cell = interns.intern_str("Cell");
    let s_node_a = interns.intern_str("NodeA");
    let s_node_b = interns.intern_str("NodeB");
    let s_holder_a = interns.intern_str("HolderA");
    let s_holder_b = interns.intern_str("HolderB");
    let s_holder_cell_a = interns.intern_str("HolderCellA");
    let s_holder_cell_b = interns.intern_str("HolderCellB");

    let def_rc_inner = DefinitionId {
        crate_id: 2,
        local_hash: 10,
    };
    let def_refcell = DefinitionId {
        crate_id: 2,
        local_hash: 11,
    };
    let def_cell = DefinitionId {
        crate_id: 2,
        local_hash: 12,
    };
    let def_a = DefinitionId {
        crate_id: 9,
        local_hash: 1,
    };
    let def_b = DefinitionId {
        crate_id: 9,
        local_hash: 2,
    };
    let def_holder_a = DefinitionId {
        crate_id: 9,
        local_hash: 101,
    };
    let def_holder_b = DefinitionId {
        crate_id: 9,
        local_hash: 102,
    };
    let def_holder_cell_a = DefinitionId {
        crate_id: 9,
        local_hash: 103,
    };
    let def_holder_cell_b = DefinitionId {
        crate_id: 9,
        local_hash: 104,
    };

    let t_u32 = TypeId(1);
    let t_i32 = TypeId(2);
    let t_a = TypeId(3);
    let t_b = TypeId(4);
    let t_rc_a = TypeId(5);
    let t_rc_b = TypeId(6);
    let t_refcell_a = TypeId(7);
    let t_refcell_b = TypeId(8);
    let t_rc_refcell_a = TypeId(9);
    let t_rc_refcell_b = TypeId(10);
    let t_cell_u32 = TypeId(11);
    let t_cell_i32 = TypeId(12);
    let t_ptr_rc_a = TypeId(20);
    let t_ptr_rc_b = TypeId(21);
    let t_ptr_rc_refcell_a = TypeId(22);
    let t_ptr_rc_refcell_b = TypeId(23);
    let t_ptr_cell_u32 = TypeId(24);
    let t_ptr_cell_i32 = TypeId(25);
    let t_holder_a = TypeId(30);
    let t_holder_b = TypeId(31);
    let t_holder_cell_a = TypeId(32);
    let t_holder_cell_b = TypeId(33);

    let mk_struct = |id: TypeId,
                     def: DefinitionId,
                     name: mires_object::jir::interns::StrId,
                     args: Vec<TypeId>,
                     fields: Vec<TypeId>| TypeDescriptor {
        id,
        name: Some(name),
        kind: TypeKind::Adt {
            def,
            args,
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name,
                fields: IndexVec::from(
                    fields
                        .into_iter()
                        .enumerate()
                        .map(|(i, ty)| FieldDescriptor {
                            key: FieldKey::Index(i as u32),
                            ty,
                            offset: (i as u64) * 4,
                        })
                        .collect::<Vec<_>>(),
                ),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, nz8),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(id)
        },
    };
    let mk_ptr = |id: TypeId, pointee: TypeId| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::RawPointer {
            pointee,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(id)
        },
    };

    interns.intern_type(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(t_u32),
    });
    interns.intern_type(TypeDescriptor {
        id: t_i32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(t_i32),
    });
    interns.intern_type(mk_struct(t_a, def_a, s_node_a, vec![], vec![t_u32]));
    interns.intern_type(mk_struct(t_b, def_b, s_node_b, vec![], vec![t_u32]));
    interns.intern_type(mk_struct(
        t_rc_a,
        def_rc_inner,
        s_rc_inner,
        vec![t_a],
        vec![t_a],
    ));
    interns.intern_type(mk_struct(
        t_rc_b,
        def_rc_inner,
        s_rc_inner,
        vec![t_b],
        vec![t_b],
    ));
    interns.intern_type(mk_struct(
        t_refcell_a,
        def_refcell,
        s_refcell,
        vec![t_a],
        vec![t_a],
    ));
    interns.intern_type(mk_struct(
        t_refcell_b,
        def_refcell,
        s_refcell,
        vec![t_b],
        vec![t_b],
    ));
    interns.intern_type(mk_struct(
        t_rc_refcell_a,
        def_rc_inner,
        s_rc_inner,
        vec![t_refcell_a],
        vec![t_refcell_a],
    ));
    interns.intern_type(mk_struct(
        t_rc_refcell_b,
        def_rc_inner,
        s_rc_inner,
        vec![t_refcell_b],
        vec![t_refcell_b],
    ));
    interns.intern_type(mk_struct(
        t_cell_u32,
        def_cell,
        s_cell,
        vec![t_u32],
        vec![t_u32],
    ));
    interns.intern_type(mk_struct(
        t_cell_i32,
        def_cell,
        s_cell,
        vec![t_i32],
        vec![t_i32],
    ));
    interns.intern_type(mk_ptr(t_ptr_rc_a, t_rc_a));
    interns.intern_type(mk_ptr(t_ptr_rc_b, t_rc_b));
    interns.intern_type(mk_ptr(t_ptr_rc_refcell_a, t_rc_refcell_a));
    interns.intern_type(mk_ptr(t_ptr_rc_refcell_b, t_rc_refcell_b));
    interns.intern_type(mk_ptr(t_ptr_cell_u32, t_cell_u32));
    interns.intern_type(mk_ptr(t_ptr_cell_i32, t_cell_i32));
    interns.intern_type(mk_struct(
        t_holder_a,
        def_holder_a,
        s_holder_a,
        vec![],
        vec![t_ptr_rc_a],
    ));
    interns.intern_type(mk_struct(
        t_holder_b,
        def_holder_b,
        s_holder_b,
        vec![],
        vec![t_ptr_rc_b],
    ));
    interns.intern_type(mk_struct(
        t_holder_cell_a,
        def_holder_cell_a,
        s_holder_cell_a,
        vec![],
        vec![t_ptr_rc_refcell_a],
    ));
    interns.intern_type(mk_struct(
        t_holder_cell_b,
        def_holder_cell_b,
        s_holder_cell_b,
        vec![],
        vec![t_ptr_rc_refcell_b],
    ));

    let k_rc_a = super::field_refs::field_slot_key_of(&interns.types, t_ptr_rc_a);
    let k_rc_b = super::field_refs::field_slot_key_of(&interns.types, t_ptr_rc_b);
    let k_rc_refcell_a = super::field_refs::field_slot_key_of(&interns.types, t_ptr_rc_refcell_a);
    let k_rc_refcell_b = super::field_refs::field_slot_key_of(&interns.types, t_ptr_rc_refcell_b);
    let k_cell_u32 = super::field_refs::field_slot_key_of(&interns.types, t_ptr_cell_u32);
    let k_cell_i32 = super::field_refs::field_slot_key_of(&interns.types, t_ptr_cell_i32);

    assert_ne!(
        k_rc_a, k_rc_b,
        "*const RcInner<NodeA> and *const RcInner<NodeB> must have disjoint FieldSlotKeys"
    );
    assert_ne!(
        k_rc_refcell_a, k_rc_refcell_b,
        "2-level *const RcInner<RefCell<NodeA>> vs *const RcInner<RefCell<NodeB>> must have disjoint FieldSlotKeys"
    );
    assert_ne!(
        k_cell_u32, k_cell_i32,
        "*const Cell<u32> and *const Cell<i32> must have disjoint FieldSlotKeys"
    );
    assert!(k_rc_a.is_ptr() && k_rc_refcell_a.is_ptr() && k_cell_u32.is_ptr());

    // End-to-end `BoxScanAcc::finalize`: observing `*const RcInner<NodeA>` and
    // `*const RcInner<RefCell<NodeA>>` boxes ONLY `HolderA` and `HolderCellA`, leaving `HolderB`
    // and `HolderCellB` unboxed, while `PtrOpaque` still fails closed and boxes all 4.
    let mut base = BoxScanAcc::default();
    for (k, holder_ty) in [
        (k_rc_a, t_holder_a),
        (k_rc_b, t_holder_b),
        (k_rc_refcell_a, t_holder_cell_a),
        (k_rc_refcell_b, t_holder_cell_b),
    ] {
        base.field_slot_containers.entry(k).or_default().record(
            &interns.types,
            None,
            holder_ty,
            &mut base.adt_inline_embeds,
        );
        base.ref_to_raw_slot_ptrs.insert(k);
    }
    base.observed_slot_ptrs.insert(k_rc_a);
    base.observed_slot_ptrs.insert(k_rc_refcell_a);
    let mk_ctx = || BoxFinalizeCtx {
        typed_heap_enabled: true,
        raw_alloc_reach: RawAllocReach::None,
        byte_views: ByteViewPlan::proxy_free_elide_scalar(),
        has_fallback_fn: false,
    };

    let plan_iso = base.clone().finalize(mk_ctx());
    assert!(
        plan_iso.boxed_defs.contains(&def_holder_a)
            && plan_iso.boxed_defs.contains(&def_holder_cell_a),
        "HolderA and HolderCellA MUST be boxed when their PtrAdt keys are observed"
    );
    assert!(
        !plan_iso.boxed_defs.contains(&def_holder_b)
            && !plan_iso.boxed_defs.contains(&def_holder_cell_b),
        "HolderB and HolderCellB MUST stay unboxed when only NodeA PtrAdt keys are observed"
    );

    let mut acc_opaque = base;
    acc_opaque
        .observed_slot_ptrs
        .insert(FieldSlotKey::PtrOpaque);
    let plan_opaque = acc_opaque.finalize(mk_ctx());
    assert!(
        plan_opaque.boxed_defs.contains(&def_holder_a)
            && plan_opaque.boxed_defs.contains(&def_holder_b)
            && plan_opaque.boxed_defs.contains(&def_holder_cell_a)
            && plan_opaque.boxed_defs.contains(&def_holder_cell_b),
        "PtrOpaque MUST fail closed and box all generic PtrAdt containers"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers RawView immut dyn downcast with inlined field projection, direct scalar, ZST, and fail-closed mutable cases"
)]
fn raw_view_immut_dyn_downcast_field_proj_direct_and_zst_vs_fail_closed() {
    #[derive(Clone, Copy)]
    enum Mode {
        RawViewFieldProj,
        DirectU32Target,
        ZstTarget,
        FailMutRawView,
        FailMutFieldProj,
    }

    let run = |mode: Mode| {
        let mut interns = Interns::new();
        let o0 = OriginId(0);
        let u32_ty = TypeId(1);
        let zst_ty = TypeId(2);
        let impl_any_ty = TypeId(10);
        let ref_u32_ty = TypeId(11);
        let raw_u32_const_ty = TypeId(12);
        let ref_zst_ty = TypeId(13);
        let raw_zst_const_ty = TypeId(14);
        let ref_any_ty = TypeId(20);
        let raw_any_const_ty = TypeId(21);
        let ref_dyn_any_ty = TypeId(30);
        let mut_ref_dyn_any_ty = TypeId(31);
        let raw_dyn_any_const_ty = TypeId(32);
        let raw_dyn_any_mut_ty = TypeId(33);
        let dyn_any_ty = TypeId(34);
        let mut_ref_u32_ty = TypeId(35);

        let def_any = DefinitionId {
            crate_id: 1,
            local_hash: 101,
        };
        let tr_any = DefinitionId {
            crate_id: 2,
            local_hash: 201,
        };
        let fn_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 300,
            },
            instantiation: 0,
        };
        let s_impl = interns.intern_str("ImplAny");
        let s_x = interns.intern_str("x");

        interns.types.insert(mk_desc(
            u32_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns
            .types
            .insert(mk_desc(zst_ty, TypeKind::Tuple(vec![]), 0, false, None));
        interns.types.insert(mk_desc(
            impl_any_ty,
            TypeKind::Adt {
                def: def_any,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_impl,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_x),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
            None,
        ));
        interns.types.insert(TypeDescriptor {
            id: dyn_any_ty,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    tr_any,
                )),
                auto: vec![],
            },
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(dyn_any_ty)
            },
        });
        for (ty, pointee, mutable, raw) in [
            (ref_u32_ty, u32_ty, false, false),
            (mut_ref_u32_ty, u32_ty, true, false),
            (raw_u32_const_ty, u32_ty, false, true),
            (ref_zst_ty, zst_ty, false, false),
            (raw_zst_const_ty, zst_ty, false, true),
            (ref_any_ty, impl_any_ty, false, false),
            (raw_any_const_ty, impl_any_ty, false, true),
            (ref_dyn_any_ty, dyn_any_ty, false, false),
            (mut_ref_dyn_any_ty, dyn_any_ty, true, false),
            (raw_dyn_any_const_ty, dyn_any_ty, false, true),
            (raw_dyn_any_mut_ty, dyn_any_ty, true, true),
        ] {
            let sz = if pointee == dyn_any_ty { 8 } else { 4 };
            let kind = if raw {
                TypeKind::RawPointer { pointee, mutable }
            } else {
                TypeKind::Reference { pointee, mutable }
            };
            interns
                .types
                .insert(mk_desc(ty, kind, sz, false, Some(PointerForm::Slot)));
        }

        let sig = Signature {
            arguments: vec![ref_any_ty, ref_u32_ty, ref_zst_ty, mut_ref_dyn_any_ty],
            result: zst_ty,
            abi: AbiSignature::default(),
        };
        let mut fb = FuncBuilder::new(fn_item, sig);
        let e = FuncBuilder::ENTRY;
        let p_any = fb.param(ref_any_ty, o0);
        let p_u32 = fb.param(ref_u32_ty, o0);
        let p_zst = fb.param(ref_zst_ty, o0);
        let p_mut_dyn = fb.param(mut_ref_dyn_any_ty, o0);
        let d_any = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_any,
                from: ref_any_ty,
                to: ref_dyn_any_ty,
            },
            ref_dyn_any_ty,
            o0,
        );
        let d_u32 = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_u32,
                from: ref_u32_ty,
                to: ref_dyn_any_ty,
            },
            ref_dyn_any_ty,
            o0,
        );
        let d_zst = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_zst,
                from: ref_zst_ty,
                to: ref_dyn_any_ty,
            },
            ref_dyn_any_ty,
            o0,
        );

        match mode {
            Mode::RawViewFieldProj => {
                // `RawView { mutable: false }` -> `PtrToPtr` -> inlined `[Deref, Field(0)]`!
                let raw_any = fb.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(d_any),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    raw_dyn_any_const_ty,
                    o0,
                );
                let raw_conc = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw_any,
                        from: raw_dyn_any_const_ty,
                        to: raw_any_const_ty,
                    },
                    raw_any_const_ty,
                    o0,
                );
                let _field_ref = fb.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(raw_conc),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: u32_ty,
                            },
                        ],
                        mutable: false,
                    },
                    ref_u32_ty,
                    o0,
                );
            }
            Mode::DirectU32Target => {
                let raw_any = fb.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(d_u32),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    raw_dyn_any_const_ty,
                    o0,
                );
                let raw_u32 = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw_any,
                        from: raw_dyn_any_const_ty,
                        to: raw_u32_const_ty,
                    },
                    raw_u32_const_ty,
                    o0,
                );
                let _val = fb.op(e, OpKind::Deref(raw_u32), u32_ty, o0);
            }
            Mode::ZstTarget => {
                let raw_any = fb.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(d_zst),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    raw_dyn_any_const_ty,
                    o0,
                );
                let raw_zst = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw_any,
                        from: raw_dyn_any_const_ty,
                        to: raw_zst_const_ty,
                    },
                    raw_zst_const_ty,
                    o0,
                );
                let _ref_zst = fb.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(raw_zst),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    ref_zst_ty,
                    o0,
                );
            }
            Mode::FailMutRawView => {
                let raw_mut = fb.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(p_mut_dyn),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    raw_dyn_any_mut_ty,
                    o0,
                );
                let raw_conc = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw_mut,
                        from: raw_dyn_any_mut_ty,
                        to: raw_any_const_ty,
                    },
                    raw_any_const_ty,
                    o0,
                );
                let _reborrow = fb.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(raw_conc),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    ref_any_ty,
                    o0,
                );
            }
            Mode::FailMutFieldProj => {
                let raw_any = fb.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(d_any),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    raw_dyn_any_const_ty,
                    o0,
                );
                let raw_conc = fb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw_any,
                        from: raw_dyn_any_const_ty,
                        to: raw_any_const_ty,
                    },
                    raw_any_const_ty,
                    o0,
                );
                let _mut_field = fb.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(raw_conc),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: u32_ty,
                            },
                        ],
                        mutable: true,
                    },
                    mut_ref_u32_ty,
                    o0,
                );
            }
        }
        let u = fb.op(e, OpKind::Const(ConstTree::Unit), zst_ty, o0);
        fb.terminate(e, RTerm::Return(Some(u)));
        let func = fb.finish();

        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        let plan = acc.clone().finalize(BoxFinalizeCtx {
            typed_heap_enabled: true,
            raw_alloc_reach: RawAllocReach::None,
            byte_views: ByteViewPlan::proxy_free_elide_scalar(),
            has_fallback_fn: false,
        });
        (acc, plan, def_any, dyn_any_ty)
    };

    for (label, mode) in [
        (
            "RawView immut downcast with inlined field projection",
            Mode::RawViewFieldProj,
        ),
        (
            "RawView immut downcast to direct u32",
            Mode::DirectU32Target,
        ),
        ("RawView immut downcast to ZST ()", Mode::ZstTarget),
    ] {
        let (acc, plan, def_any, dyn_any) = run(mode);
        assert!(
            !acc.dyn_unref_principals.contains(&dyn_any),
            "{label} must NOT poison dyn_unref_principals"
        );
        assert!(
            !plan.boxed_defs.contains(&def_any),
            "{label} must leave ImplAny unboxed"
        );
    }

    for (label, mode) in [
        ("RawView mutable=true on &mut dyn Any", Mode::FailMutRawView),
        (
            "BorrowView mutable=true on downcasted *const T field",
            Mode::FailMutFieldProj,
        ),
    ] {
        let (acc, plan, def_any, dyn_any) = run(mode);
        assert!(
            acc.dyn_unref_principals.contains(&dyn_any),
            "SOUNDNESS: {label} MUST fail closed and record dyn_unref_principals"
        );
        assert!(
            plan.boxed_defs.contains(&def_any),
            "SOUNDNESS: {label} MUST box ImplAny"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers immutable *const dyn Any -> *const T -> NativeRcFromRaw (Rc & Arc) plus arbitrary call, mutable, raw-field, mismatched-payload, and custom-allocator fail-closed negatives"
)]
fn immut_dyn_any_downcast_to_native_rc_from_raw_avoids_dyn_unref_and_fails_closed() {
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, Proj, RCallee, RTerm, Root};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, CastKind, ConstTree, DefinitionId, ItemId, Signature,
        StandardOperation,
    };
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsFacts, LayoutFacts,
        NominalAbi, PinnedBoundary, StructCandidate, StructMeta, TypeDescriptor, TypeId, TypeKind,
    };

    #[derive(Clone, Copy)]
    enum Mode {
        RcFromRaw,
        ArcFromRaw,
        FailArbitraryCall,
        FailMutDowncast,
        FailSubFieldRawView,
        FailMismatchedPayload,
        FailCustomAlloc,
    }

    let run = |mode: Mode| {
        let mut interns = Interns::new();
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let o0 = OriginId(0);
        let s_memo = interns.intern_str("Memo");
        let s_other = interns.intern_str("Other");
        let s_rc = interns.intern_str("Rc");
        let s_arc = interns.intern_str("Arc");
        let s_field = interns.intern_str("x");
        let s_callee = interns.intern_str("mires_rc_from_raw");

        let tr_any = DefinitionId {
            crate_id: 2,
            local_hash: 1001,
        };
        let def_memo = DefinitionId {
            crate_id: 1,
            local_hash: 2001,
        };
        let def_other = DefinitionId {
            crate_id: 1,
            local_hash: 2002,
        };
        let def_rc = DefinitionId {
            crate_id: 3,
            local_hash: 3001,
        };

        let unit_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let memo_ty = TypeId(3);
        let other_ty = TypeId(4);
        let ref_memo_ty = TypeId(5);
        let dyn_any_ty = TypeId(6);
        let ref_dyn_any_ty = TypeId(7);
        let raw_const_dyn_ty = TypeId(8);
        let raw_mut_dyn_ty = TypeId(9);
        let raw_const_memo_ty = TypeId(10);
        let raw_mut_memo_ty = TypeId(11);
        let raw_const_u32_ty = TypeId(12);
        let rc_memo_global_ty = TypeId(13);
        let arc_memo_global_ty = TypeId(14);
        let rc_other_global_ty = TypeId(15);
        let rc_memo_custom_ty = TypeId(16);

        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(vec![]),
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(unit_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(u32_ty),
        });
        for (tid, def, name) in [(memo_ty, def_memo, s_memo), (other_ty, def_other, s_other)] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: vec![],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_field),
                            ty: u32_ty,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(tid)
                },
            });
        }
        interns.types.insert(TypeDescriptor {
            id: ref_memo_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: memo_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(ref_memo_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: dyn_any_ty,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    tr_any,
                )),
                auto: vec![],
            },
            layout: LayoutFacts::unsized_layout(0, nz4),
            js: JsFacts::plain(dyn_any_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: ref_dyn_any_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: dyn_any_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts::plain(ref_dyn_any_ty),
        });
        for (tid, pt, mutable, sz) in [
            (raw_const_dyn_ty, dyn_any_ty, false, 8),
            (raw_mut_dyn_ty, dyn_any_ty, true, 8),
            (raw_const_memo_ty, memo_ty, false, 4),
            (raw_mut_memo_ty, memo_ty, true, 4),
            (raw_const_u32_ty, u32_ty, false, 4),
        ] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: pt,
                    mutable,
                },
                layout: LayoutFacts::sized(sz, nz4),
                js: JsFacts::plain(tid),
            });
        }
        for (tid, name, cand, payload) in [
            (
                rc_memo_global_ty,
                s_rc,
                StructCandidate::Rc(HeapAllocator::Global),
                memo_ty,
            ),
            (
                arc_memo_global_ty,
                s_arc,
                StructCandidate::Arc(HeapAllocator::Global),
                memo_ty,
            ),
            (
                rc_other_global_ty,
                s_rc,
                StructCandidate::Rc(HeapAllocator::Global),
                other_ty,
            ),
            (
                rc_memo_custom_ty,
                s_rc,
                StructCandidate::Rc(HeapAllocator::Custom),
                memo_ty,
            ),
        ] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Adt {
                    def: def_rc,
                    args: vec![payload],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: cand,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts::plain(tid),
            });
        }

        let in_raw_ty = if matches!(mode, Mode::FailMutDowncast) {
            raw_mut_dyn_ty
        } else {
            raw_const_dyn_ty
        };
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ref_memo_ty, in_raw_ty],
                result: unit_ty,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let p_memo = fb.param(ref_memo_ty, o0);
        let p_raw_dyn = fb.param(in_raw_ty, o0);
        let e = FuncBuilder::ENTRY;
        // Unsize `&Memo -> &dyn Any` so `def_memo` is registered under `dyn_unsized_by_principal[tr_any]`.
        let _unsized = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_memo,
                from: ref_memo_ty,
                to: ref_dyn_any_ty,
            },
            ref_dyn_any_ty,
            o0,
        );
        let cast_to_ty = if matches!(mode, Mode::FailMutDowncast) {
            raw_mut_memo_ty
        } else {
            raw_const_memo_ty
        };
        let raw_memo = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_raw_dyn,
                from: in_raw_ty,
                to: cast_to_ty,
            },
            cast_to_ty,
            o0,
        );
        let callee = RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 77,
                },
                instantiation: 0,
            },
            link_name: s_callee,
        };
        match mode {
            Mode::RcFromRaw => {
                let _rc = fb.op(
                    e,
                    OpKind::Call {
                        callee,
                        semantic: CallSemantic::Standard(StandardOperation::NativeRcFromRaw),
                        args: vec![raw_memo],
                        track_caller: CallerLocation::None,
                    },
                    rc_memo_global_ty,
                    o0,
                );
            }
            Mode::ArcFromRaw => {
                let _arc = fb.op(
                    e,
                    OpKind::Call {
                        callee,
                        semantic: CallSemantic::Standard(StandardOperation::NativeRcFromRaw),
                        args: vec![raw_memo],
                        track_caller: CallerLocation::None,
                    },
                    arc_memo_global_ty,
                    o0,
                );
            }
            Mode::FailArbitraryCall => {
                let _rc = fb.op(
                    e,
                    OpKind::Call {
                        callee,
                        semantic: CallSemantic::Ordinary,
                        args: vec![raw_memo],
                        track_caller: CallerLocation::None,
                    },
                    rc_memo_global_ty,
                    o0,
                );
            }
            Mode::FailMutDowncast => {
                let _rc = fb.op(
                    e,
                    OpKind::Call {
                        callee,
                        semantic: CallSemantic::Standard(StandardOperation::NativeRcFromRaw),
                        args: vec![raw_memo],
                        track_caller: CallerLocation::None,
                    },
                    rc_memo_global_ty,
                    o0,
                );
            }
            Mode::FailSubFieldRawView => {
                let _sub = fb.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(raw_memo),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: u32_ty,
                            },
                        ],
                        mutable: false,
                    },
                    raw_const_u32_ty,
                    o0,
                );
                let _rc = fb.op(
                    e,
                    OpKind::Call {
                        callee,
                        semantic: CallSemantic::Standard(StandardOperation::NativeRcFromRaw),
                        args: vec![raw_memo],
                        track_caller: CallerLocation::None,
                    },
                    rc_memo_global_ty,
                    o0,
                );
            }
            Mode::FailMismatchedPayload => {
                let _rc = fb.op(
                    e,
                    OpKind::Call {
                        callee,
                        semantic: CallSemantic::Standard(StandardOperation::NativeRcFromRaw),
                        args: vec![raw_memo],
                        track_caller: CallerLocation::None,
                    },
                    rc_other_global_ty,
                    o0,
                );
            }
            Mode::FailCustomAlloc => {
                let _rc = fb.op(
                    e,
                    OpKind::Call {
                        callee,
                        semantic: CallSemantic::Standard(StandardOperation::NativeRcFromRaw),
                        args: vec![raw_memo],
                        track_caller: CallerLocation::None,
                    },
                    rc_memo_custom_ty,
                    o0,
                );
            }
        }
        let u = fb.op(e, OpKind::Const(ConstTree::Unit), unit_ty, o0);
        fb.terminate(e, RTerm::Return(Some(u)));
        let func = fb.finish();

        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        let plan = acc.clone().finalize(BoxFinalizeCtx {
            typed_heap_enabled: true,
            raw_alloc_reach: RawAllocReach::None,
            byte_views: ByteViewPlan::proxy_free_elide_scalar(),
            has_fallback_fn: false,
        });
        (acc, plan, def_memo, dyn_any_ty)
    };

    for (label, mode) in [
        ("global Rc::from_raw on immut downcast", Mode::RcFromRaw),
        ("global Arc::from_raw on immut downcast", Mode::ArcFromRaw),
    ] {
        let (acc, plan, def_memo, dyn_any) = run(mode);
        assert!(
            !acc.dyn_unref_principals.contains(&dyn_any),
            "{label} must NOT poison dyn_unref_principals"
        );
        assert!(
            !plan.boxed_defs.contains(&def_memo),
            "{label} must leave Memo unboxed"
        );
    }

    for (label, mode) in [
        ("arbitrary Ordinary call", Mode::FailArbitraryCall),
        ("mutable *mut dyn Any -> *mut Memo", Mode::FailMutDowncast),
        (
            "sub-field RawView on *const Memo",
            Mode::FailSubFieldRawView,
        ),
        ("mismatched Rc<Other> return", Mode::FailMismatchedPayload),
        ("custom allocator Rc<Memo, Custom>", Mode::FailCustomAlloc),
    ] {
        let (acc, plan, def_memo, dyn_any) = run(mode);
        assert!(
            acc.dyn_unref_principals.contains(&dyn_any),
            "SOUNDNESS: {label} MUST fail closed and record dyn_unref_principals"
        );
        assert!(
            plan.boxed_defs.contains(&def_memo),
            "SOUNDNESS: {label} MUST box Memo"
        );
    }
}

#[test]
fn native_rc_as_ptr_on_fixed_array_marks_boxed_array_elems_and_disables_plain_box_only() {
    let mut interns = Interns::new();
    let o0 = OriginId(0);
    let i32_ty = TypeId(1);
    let arr_ty = TypeId(2);
    let raw_arr_ty = TypeId(3);
    let rc_arr_ty = TypeId(4);
    let ref_rc_arr_ty = TypeId(5);
    let rc_def = DefinitionId {
        crate_id: 2,
        local_hash: 99,
    };
    let rc_name = interns.intern_str("Rc");
    let as_ptr_sym = interns.intern_str("alloc::rc::Rc::as_ptr");

    interns.types.insert(mk_desc(
        i32_ty,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
        None,
    ));
    interns.types.insert(mk_desc(
        arr_ty,
        TypeKind::Array {
            element: i32_ty,
            length: 3,
        },
        12,
        true,
        None,
    ));
    interns.types.insert(mk_desc(
        raw_arr_ty,
        TypeKind::RawPointer {
            mutable: false,
            pointee: arr_ty,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    // Global `Rc<[i32; 3]>` whose peeled type is `raw_arr_ty` (matching rustc transparent-wrapper
    // layout peeling) so the scanner MUST inspect the unpeeled `Rc` ADT rather than the peeled ptr.
    let mut rc_desc = mk_struct_desc(
        rc_arr_ty,
        rc_def,
        rc_name,
        vec![FieldDescriptor {
            key: FieldKey::Transparent,
            ty: raw_arr_ty,
            offset: 0,
        }],
        4,
        false,
        StructMeta {
            candidate: StructCandidate::Rc(HeapAllocator::Global),
            ..StructMeta::default()
        },
    );
    if let TypeKind::Adt { args, .. } = &mut rc_desc.kind {
        args.push(arr_ty);
    }
    rc_desc.js.peeled = raw_arr_ty;
    rc_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: raw_arr_ty,
    });
    interns.types.insert(rc_desc);
    interns.types.insert(mk_desc(
        ref_rc_arr_ty,
        TypeKind::Reference {
            mutable: false,
            pointee: rc_arr_ty,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));

    let fn_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 77,
        },
        instantiation: 0,
    };
    let sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![ref_rc_arr_ty],
        result: raw_arr_ty,
    };
    let mut fb = FuncBuilder::new(fn_item, sig);
    let r = fb.param(ref_rc_arr_ty, o0);
    let p = fb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: fn_item,
                link_name: as_ptr_sym,
            },
            semantic: CallSemantic::Standard(StandardOperation::NativeRcAsPtr),
            args: vec![r],
            track_caller: CallerLocation::None,
        },
        raw_arr_ty,
        o0,
    );
    fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p)));
    let func = fb.finish();

    let mut acc = BoxScanAcc::default();
    scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
    let plan = acc.finalize(BoxFinalizeCtx {
        typed_heap_enabled: true,
        raw_alloc_reach: RawAllocReach::None,
        byte_views: ByteViewPlan::proxy_free_elide_scalar(),
        has_fallback_fn: false,
    });
    assert!(
        !plan.boxed_array_elems.is_empty(),
        "NativeRcAsPtr on Rc<[i32; 3]> must mark array pointee in boxed_array_elems"
    );
    assert!(
        !plan.plain_box_only,
        "boxed_array_elems must disable plain_box_only so __rt.rc_bind tracks the array in _boxes"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies per-instantiation dyn_unref_principals isolation (dyn Fn(Event) vs dyn Fn()) and PtrToPtr dyn propagation"
)]
fn dyn_unref_principals_isolates_per_instantiation_trait_objects_and_propagates_dyn_casts() {
    let mut interns = Interns::new();
    let nz1 = std::num::NonZeroU64::new(1).unwrap();
    let o0 = OriginId(0);

    // Same trait `DefinitionId` (e.g. `core::ops::Fn`) instantiated with two distinct signatures
    // (`dyn Fn(Event)` vs `dyn Fn()`) plus an auto-trait refinement (`dyn Fn(Event) + Send`).
    let def_fn_trait = DefinitionId {
        crate_id: 2,
        local_hash: 0xF001,
    };
    let def_zst_ev = DefinitionId {
        crate_id: 1,
        local_hash: 0x101,
    };
    let def_zst_unit = DefinitionId {
        crate_id: 1,
        local_hash: 0x102,
    };
    let def_zst_send = DefinitionId {
        crate_id: 1,
        local_hash: 0x103,
    };
    let def_non_zst_ev = DefinitionId {
        crate_id: 1,
        local_hash: 0x201,
    };
    let def_non_zst_unit = DefinitionId {
        crate_id: 1,
        local_hash: 0x202,
    };
    let def_non_zst_send = DefinitionId {
        crate_id: 1,
        local_hash: 0x203,
    };

    let s_zst_ev = interns.intern_str("ZstEv");
    let s_zst_unit = interns.intern_str("ZstUnit");
    let s_zst_send = interns.intern_str("ZstSend");
    let s_nz_ev = interns.intern_str("NonZstEv");
    let s_nz_unit = interns.intern_str("NonZstUnit");
    let s_nz_send = interns.intern_str("NonZstSend");
    let s_f = interns.intern_str("x");

    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let raw_u8_ty = TypeId(4);

    let dyn_fn_ev_ty = TypeId(10);
    let dyn_fn_unit_ty = TypeId(11);
    let dyn_fn_ev_send_ty = TypeId(12);
    let ref_dyn_ev_ty = TypeId(13);
    let ref_dyn_unit_ty = TypeId(14);
    let ref_dyn_ev_send_ty = TypeId(15);
    let raw_dyn_ev_ty = TypeId(16);
    let raw_dyn_ev_send_ty = TypeId(17);

    let zst_ev_ty = TypeId(20);
    let zst_unit_ty = TypeId(21);
    let zst_send_ty = TypeId(22);
    let ref_zst_ev_ty = TypeId(23);
    let ref_zst_unit_ty = TypeId(24);
    let ref_zst_send_ty = TypeId(25);

    let nz_ev_ty = TypeId(30);
    let nz_unit_ty = TypeId(31);
    let nz_send_ty = TypeId(32);
    let ref_nz_ev_ty = TypeId(33);
    let ref_nz_unit_ty = TypeId(34);
    let ref_nz_send_ty = TypeId(35);

    interns
        .types
        .insert(mk_desc(unit_ty, TypeKind::Tuple(vec![]), 0, false, None));
    interns.types.insert(mk_desc(
        u8_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
        None,
    ));
    interns.types.insert(mk_desc(
        u32_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        None,
    ));
    interns.types.insert(mk_desc(
        raw_u8_ty,
        TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));

    for dty in [dyn_fn_ev_ty, dyn_fn_unit_ty, dyn_fn_ev_send_ty] {
        interns.types.insert(TypeDescriptor {
            id: dty,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    def_fn_trait,
                )),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, nz1),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(dty)
            },
        });
    }
    for (rty, pt, raw) in [
        (ref_dyn_ev_ty, dyn_fn_ev_ty, false),
        (ref_dyn_unit_ty, dyn_fn_unit_ty, false),
        (ref_dyn_ev_send_ty, dyn_fn_ev_send_ty, false),
        (raw_dyn_ev_ty, dyn_fn_ev_ty, true),
        (raw_dyn_ev_send_ty, dyn_fn_ev_send_ty, true),
    ] {
        let kind = if raw {
            TypeKind::RawPointer {
                pointee: pt,
                mutable: false,
            }
        } else {
            TypeKind::Reference {
                pointee: pt,
                mutable: false,
            }
        };
        interns
            .types
            .insert(mk_desc(rty, kind, 8, false, Some(PointerForm::FatDyn)));
    }

    for (tid, def, name, rty) in [
        (zst_ev_ty, def_zst_ev, s_zst_ev, ref_zst_ev_ty),
        (zst_unit_ty, def_zst_unit, s_zst_unit, ref_zst_unit_ty),
        (zst_send_ty, def_zst_send, s_zst_send, ref_zst_send_ty),
    ] {
        interns.types.insert(mk_desc(
            tid,
            TypeKind::Adt {
                def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            0,
            true,
            None,
        ));
        interns.types.insert(mk_desc(
            rty,
            TypeKind::Reference {
                pointee: tid,
                mutable: false,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
    }
    for (tid, def, name, rty) in [
        (nz_ev_ty, def_non_zst_ev, s_nz_ev, ref_nz_ev_ty),
        (nz_unit_ty, def_non_zst_unit, s_nz_unit, ref_nz_unit_ty),
        (nz_send_ty, def_non_zst_send, s_nz_send, ref_nz_send_ty),
    ] {
        let mut fields = IndexVec::new();
        fields.push(FieldDescriptor {
            key: FieldKey::Name(s_f),
            ty: u32_ty,
            offset: 0,
        });
        interns.types.insert(mk_desc(
            tid,
            TypeKind::Adt {
                def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields,
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
            None,
        ));
        interns.types.insert(mk_desc(
            rty,
            TypeKind::Reference {
                pointee: tid,
                mutable: false,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
    }

    let mut fb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 0x9999,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![
                ref_zst_ev_ty,
                ref_zst_unit_ty,
                ref_zst_send_ty,
                ref_nz_ev_ty,
                ref_nz_unit_ty,
                ref_nz_send_ty,
                raw_dyn_ev_send_ty,
            ],
            result: unit_ty,
            abi: AbiSignature {
                parameters: 7,
                ..AbiSignature::default()
            },
        },
    );
    let e = FuncBuilder::ENTRY;
    let p_zev = fb.param(ref_zst_ev_ty, o0);
    let p_zunit = fb.param(ref_zst_unit_ty, o0);
    let p_zsend = fb.param(ref_zst_send_ty, o0);
    let p_nev = fb.param(ref_nz_ev_ty, o0);
    let p_nunit = fb.param(ref_nz_unit_ty, o0);
    let p_nsend = fb.param(ref_nz_send_ty, o0);
    let p_raw_send = fb.param(raw_dyn_ev_send_ty, o0);

    // Unsize into the three distinct instantiations of `def_fn_trait`.
    let d_zev = fb.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: p_zev,
            from: ref_zst_ev_ty,
            to: ref_dyn_ev_ty,
        },
        ref_dyn_ev_ty,
        o0,
    );
    let _d_zunit = fb.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: p_zunit,
            from: ref_zst_unit_ty,
            to: ref_dyn_unit_ty,
        },
        ref_dyn_unit_ty,
        o0,
    );
    let _d_zsend = fb.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: p_zsend,
            from: ref_zst_send_ty,
            to: ref_dyn_ev_send_ty,
        },
        ref_dyn_ev_send_ty,
        o0,
    );
    let _d_nev = fb.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: p_nev,
            from: ref_nz_ev_ty,
            to: ref_dyn_ev_ty,
        },
        ref_dyn_ev_ty,
        o0,
    );
    let _d_nunit = fb.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: p_nunit,
            from: ref_nz_unit_ty,
            to: ref_dyn_unit_ty,
        },
        ref_dyn_unit_ty,
        o0,
    );
    let _d_nsend = fb.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: p_nsend,
            from: ref_nz_send_ty,
            to: ref_dyn_ev_send_ty,
        },
        ref_dyn_ev_send_ty,
        o0,
    );
    // Raw `PtrToPtr` from `*const (dyn Fn(Event) + Send)` -> `*const dyn Fn(Event)` must connect
    // `dyn_fn_ev_send_ty -> dyn_fn_ev_ty` in `dyn_upcast_edges`.
    let _raw_cast = fb.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: p_raw_send,
            from: raw_dyn_ev_send_ty,
            to: raw_dyn_ev_ty,
        },
        raw_dyn_ev_ty,
        o0,
    );
    // Trigger `dyn_unref` ONLY on `dyn Fn(Event)` (`dyn_fn_ev_ty`).
    let raw_ev = fb.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: d_zev,
            from: ref_dyn_ev_ty,
            to: raw_dyn_ev_ty,
        },
        raw_dyn_ev_ty,
        o0,
    );
    let _erased = fb.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: raw_ev,
            from: raw_dyn_ev_ty,
            to: raw_u8_ty,
        },
        raw_u8_ty,
        o0,
    );
    fb.terminate(e, RTerm::Return(None));
    let func = fb.finish();

    let mut acc = BoxScanAcc::default();
    scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
    assert!(acc.dyn_unref_principals.contains(&dyn_fn_ev_ty));
    assert!(!acc.dyn_unref_principals.contains(&dyn_fn_unit_ty));
    assert!(acc
        .dyn_upcast_edges
        .contains(&(dyn_fn_ev_send_ty, dyn_fn_ev_ty)));

    let plan = acc.finalize(BoxFinalizeCtx {
        typed_heap_enabled: true,
        raw_alloc_reach: RawAllocReach::None,
        byte_views: ByteViewPlan::proxy_free_elide_scalar(),
        has_fallback_fn: false,
    });
    assert!(
        plan.boxed_defs.contains(&def_non_zst_ev),
        "NonZstEv unsized to unref'd dyn Fn(Event) must be boxed"
    );
    assert!(
        plan.boxed_defs.contains(&def_non_zst_send),
        "NonZstSend unsized to dyn Fn(Event) + Send cast via PtrToPtr to dyn Fn(Event) must be boxed"
    );
    assert!(
        !plan.boxed_defs.contains(&def_non_zst_unit),
        "NonZstUnit unsized to distinct dyn Fn() instantiation of same Fn trait MUST stay unboxed"
    );
    assert!(
        plan.observed_zst_fields.contains(&ZstKey::Adt(def_zst_ev)),
        "ZstEv unsized to unref'd dyn Fn(Event) must have observed ZST identity"
    );
    assert!(
        plan.observed_zst_fields.contains(&ZstKey::Adt(def_zst_send)),
        "ZstSend unsized to dyn Fn(Event) + Send cast via PtrToPtr to dyn Fn(Event) must have observed ZST identity"
    );
    assert!(
        !plan
            .observed_zst_fields
            .contains(&ZstKey::Adt(def_zst_unit)),
        "ZstUnit unsized to distinct dyn Fn() instantiation of same Fn trait MUST remain hoistable"
    );
}

#[test]
fn slot_mutated_vec_records_adt_inline_embeds_without_tainting_unrelated_identity_adts() {
    let mut interns = Interns::new();
    let s_vec = interns.intern_str("Vec");
    let vec_def = DefinitionId {
        crate_id: 2,
        local_hash: 0x1010,
    };
    let schema_def = DefinitionId {
        crate_id: 1,
        local_hash: 0x2020,
    };
    let u32_ty = TypeId(1);
    let vec_ty = TypeId(2);
    let ref_mut_vec_ty = TypeId(3);
    let unit_ty = TypeId(4);

    interns.types.insert(mk_desc(
        u32_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        None,
    ));
    interns.types.insert(mk_desc(
        vec_ty,
        TypeKind::Adt {
            def: vec_def,
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
        None,
    ));
    interns.types.insert(mk_desc(
        ref_mut_vec_ty,
        TypeKind::Reference {
            pointee: vec_ty,
            mutable: true,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    interns.types.insert(mk_desc(
        unit_ty,
        TypeKind::Tuple(Vec::new()),
        0,
        false,
        None,
    ));

    let mut fb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 0x3030,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![ref_mut_vec_ty, vec_ty],
            result: unit_ty,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        },
    );
    let o0 = OriginId(0);
    let p_dst = fb.param(ref_mut_vec_ty, o0);
    let p_val = fb.param(vec_ty, o0);
    fb.effect(
        FuncBuilder::ENTRY,
        OpKind::StoreThrough {
            ptr: p_dst,
            v: p_val,
        },
        o0,
    );
    fb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let func = fb.finish();

    let mut acc = BoxScanAcc::default();
    scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
    assert!(
        acc.slot_mutated.boxed_defs.contains(&vec_def),
        "StoreThrough on &mut Vec must record Vec in slot_mutated"
    );
    assert!(
        !acc.adt_inline_embeds.may_embed(vec_def, schema_def),
        "record_slot_mutated_inline on Vec must populate adt_inline_embeds so unrelated ADTs are not treated as embedded in Vec"
    );

    acc.identity_map_key_ptrs.boxed_defs.insert(schema_def);
    acc.identity_eq_ptrs.insert(schema_def);
    acc.adt_inline_embeds
        .known
        .insert(schema_def, BTreeSet::new());
    let fin = acc.finalize(BoxFinalizeCtx {
        typed_heap_enabled: true,
        raw_alloc_reach: RawAllocReach::None,
        byte_views: ByteViewPlan::proxy_free_elide_scalar(),
        has_fallback_fn: false,
    });
    assert!(
        !fin.boxed_defs.contains(&schema_def),
        "unrelated slot_mutated Vec must NOT force identity-only SchemaDef into boxed_defs"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies prefix casts, escaping scalar RawView (including drop glue), ZST->non-ZST casts, and precision negatives for has_prefix_or_field_raw_ptrs"
)]
fn prefix_cast_and_scalar_raw_view_set_has_escaping_field_slot_ptrs() {
    let mut interns = Interns::new();
    let o0 = OriginId(0);
    let u32_ty = TypeId(1);
    let unit_ty = TypeId(2);
    let pair_ty = TypeId(3);
    let ref_pair_ty = TypeId(4);
    let ptr_pair_ty = TypeId(5);
    let ptr_u32_ty = TypeId(6);
    let ptr_mut_u32_ty = TypeId(7);
    let ptr_unit_ty = TypeId(8);
    let arr4_u32_ty = TypeId(9);
    let slice_u32_ty = TypeId(10);
    let ref_arr4_ty = TypeId(11);
    let ref_slice_ty = TypeId(12);
    let ptr_slice_ty = TypeId(13);

    let pair_def = DefinitionId {
        crate_id: 7,
        local_hash: 700,
    };
    let s_pair = interns.intern_str("Pair");
    let s_a = interns.intern_str("a");
    let s_b = interns.intern_str("b");

    interns.types.insert(mk_desc(
        u32_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        None,
    ));
    interns.types.insert(mk_desc(
        unit_ty,
        TypeKind::Tuple(Vec::new()),
        0,
        false,
        None,
    ));
    interns.types.insert(mk_struct_desc(
        pair_ty,
        pair_def,
        s_pair,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_a),
                ty: u32_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_b),
                ty: u32_ty,
                offset: 4,
            },
        ],
        8,
        true,
        StructMeta::default(),
    ));
    interns.types.insert(mk_desc(
        ref_pair_ty,
        TypeKind::Reference {
            pointee: pair_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    interns.types.insert(mk_desc(
        ptr_pair_ty,
        TypeKind::RawPointer {
            pointee: pair_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(mk_desc(
        ptr_u32_ty,
        TypeKind::RawPointer {
            pointee: u32_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(mk_desc(
        ptr_mut_u32_ty,
        TypeKind::RawPointer {
            pointee: u32_ty,
            mutable: true,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(mk_desc(
        ptr_unit_ty,
        TypeKind::RawPointer {
            pointee: unit_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    interns.types.insert(mk_desc(
        arr4_u32_ty,
        TypeKind::Array {
            element: u32_ty,
            length: 4,
        },
        16,
        true,
        None,
    ));
    interns.types.insert(TypeDescriptor {
        id: slice_u32_ty,
        name: None,
        kind: TypeKind::Slice(u32_ty),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(slice_u32_ty),
    });
    interns.types.insert(mk_desc(
        ref_arr4_ty,
        TypeKind::Reference {
            pointee: arr4_u32_ty,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    interns.types.insert(mk_desc(
        ref_slice_ty,
        TypeKind::Reference {
            pointee: slice_u32_ty,
            mutable: false,
        },
        8,
        false,
        Some(PointerForm::FatSlice),
    ));
    interns.types.insert(mk_desc(
        ptr_slice_ty,
        TypeKind::RawPointer {
            pointee: slice_u32_ty,
            mutable: false,
        },
        8,
        false,
        Some(PointerForm::FatSlice),
    ));

    let finalize_ctx = || BoxFinalizeCtx {
        typed_heap_enabled: true,
        raw_alloc_reach: RawAllocReach::None,
        byte_views: ByteViewPlan::proxy_free_elide_scalar(),
        has_fallback_fn: false,
    };

    let scan_and_finalize = |func: &Func, is_drop_glue: bool| {
        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(func, &interns.types, &interns, is_drop_glue, &mut acc);
        let flag = acc.has_prefix_or_field_raw_ptrs;
        let empty = acc.is_empty();
        let fin = acc.finalize(finalize_ctx());
        (flag, empty, fin.has_escaping_field_slot_ptrs)
    };

    let mk_cast_fn = |hash: u64, kind: CastKind, from: TypeId, to: TypeId| {
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![from],
                result: to,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = fb.param(from, o0);
        let c = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind,
                v: p,
                from,
                to,
            },
            to,
            o0,
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
        fb.finish()
    };

    // 1. Raw-to-raw `$pr` prefix cast (`*const Pair -> *const u32`) sets
    //    `has_prefix_or_field_raw_ptrs` and `has_escaping_field_slot_ptrs` even though `Pair`
    //    never went through a ref-to-raw cast.
    let fn_prefix_cast = mk_cast_fn(1, CastKind::PtrToPtr, ptr_pair_ty, ptr_u32_ty);
    let (flag, empty, escaping) = scan_and_finalize(&fn_prefix_cast, false);
    assert!(
        flag,
        "*const Pair -> *const u32 must set has_prefix_or_field_raw_ptrs"
    );
    assert!(
        !empty,
        "has_prefix_or_field_raw_ptrs must make BoxScanAcc non-empty"
    );
    assert!(
        escaping,
        "*const Pair -> *const u32 must set has_escaping_field_slot_ptrs"
    );

    // 2. ZST -> non-ZST cast (`*const () -> *const u32`) sets `has_prefix_or_field_raw_ptrs`.
    let fn_zst_cast = mk_cast_fn(2, CastKind::PtrToPtr, ptr_unit_ty, ptr_u32_ty);
    let (flag, _, escaping) = scan_and_finalize(&fn_zst_cast, false);
    assert!(
        flag && escaping,
        "*const () -> *const u32 must set has_escaping_field_slot_ptrs"
    );

    // 3. Escaping scalar `RawView` (`addr_of!(s.a)`) sets `has_prefix_or_field_raw_ptrs` and
    //    `has_escaping_field_slot_ptrs`, including inside drop glue (`is_drop_glue = true`).
    let fn_escaping_raw_field = {
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: 3,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ref_pair_ty],
                result: ptr_u32_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = fb.param(ref_pair_ty, o0);
        let rv = fb.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Value(p),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: u32_ty,
                    },
                ],
                mutable: false,
            },
            ptr_u32_ty,
            o0,
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(rv)));
        fb.finish()
    };
    for is_drop_glue in [false, true] {
        let (flag, _, escaping) = scan_and_finalize(&fn_escaping_raw_field, is_drop_glue);
        assert!(
            flag && escaping,
            "escaping scalar RawView (is_drop_glue={is_drop_glue}) must set has_escaping_field_slot_ptrs"
        );
    }

    // 4. Precision negatives: same-block in-place `RawView` read, array-to-slice coercion, raw
    //    slice-to-element decay, and same-pointee mutability cast must NOT set
    //    `has_prefix_or_field_raw_ptrs`.
    let fn_in_place_raw_field = {
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: 4,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ref_pair_ty],
                result: u32_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = fb.param(ref_pair_ty, o0);
        let rv = fb.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Value(p),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: u32_ty,
                    },
                ],
                mutable: false,
            },
            ptr_u32_ty,
            o0,
        );
        let v = fb.op(FuncBuilder::ENTRY, OpKind::Deref(rv), u32_ty, o0);
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
        fb.finish()
    };
    let (flag, _, escaping) = scan_and_finalize(&fn_in_place_raw_field, false);
    assert!(
        !flag && !escaping,
        "same-block in-place scalar RawView read must not set has_escaping_field_slot_ptrs"
    );

    for (label, f) in [
        (
            "array-to-slice coercion",
            mk_cast_fn(5, CastKind::PointerCoercion, ref_arr4_ty, ref_slice_ty),
        ),
        (
            "raw slice-to-elem decay",
            mk_cast_fn(6, CastKind::PtrToPtr, ptr_slice_ty, ptr_u32_ty),
        ),
        (
            "same-pointee const-to-mut cast",
            mk_cast_fn(7, CastKind::PtrToPtr, ptr_u32_ty, ptr_mut_u32_ty),
        ),
    ] {
        let (flag, _, escaping) = scan_and_finalize(&f, false);
        assert!(
            !flag && !escaping,
            "{label} must not spuriously set has_escaping_field_slot_ptrs"
        );
    }
}
