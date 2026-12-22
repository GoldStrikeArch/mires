use super::field_refs::field_slot_key_of;
use super::*;
use mires_jir_ssa::repr::{FuncBuilder, OpKind, RTerm};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
use mires_object::jir::types::{
    IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
    StructMeta, TypeDescriptor,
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
