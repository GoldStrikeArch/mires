//! Slice, `Vec<T>`, `BTreeMap<K, V>`, and `BTreeMap` iterator operation classification.

use rustc_attr_ir::LangItem;
use rustc_hir::def_id::DefId;
use rustc_hir::Mutability;
use rustc_middle::ty::{self, Ty, TyCtxt};
use rustc_span::{sym, Symbol};

use mires_object::jir::semantic::StandardOperation;
use mires_object::jir::types::RepresentationCandidate;

use crate::value::typing_env;

use super::meta::allocator_matches_global;
use super::str_fmt::{is_encode_utf16_ty, is_shared_str_ref};
use super::{enclosing_mods_eq, top_level_mod_name, AssocCall, AssocContainerKind};

/// Inherent and core comparison `[T]` slice operations.
pub(super) fn slice_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    if !call
        .receiver_ty
        .is_some_and(|receiver| matches!(receiver.kind(), ty::Slice(_)))
    {
        return None;
    }
    let any_slice_ref = |ty: Ty<'tcx>| {
        matches!(
            ty.kind(),
            ty::Ref(_, inner, Mutability::Not) if matches!(inner.kind(), ty::Slice(_))
        )
    };
    let u16_slice_ref = |ty: Ty<'tcx>| {
        matches!(
            ty.kind(),
            ty::Ref(_, inner, Mutability::Not)
                if matches!(inner.kind(), ty::Slice(elem) if matches!(elem.kind(), ty::Uint(ty::UintTy::U16)))
        )
    };
    if call
        .inherent_owner()
        .is_some_and(|owner| matches!(owner.kind(), ty::Slice(_)))
    {
        return match name {
            "swap" => Some(StandardOperation::SliceSwap),
            "reverse"
                if matches!(
                    call.signature.inputs(),
                    [receiver] if matches!(receiver.kind(), ty::Ref(_, inner, Mutability::Mut) if matches!(inner.kind(), ty::Slice(_)))
                ) =>
            {
                Some(StandardOperation::SliceReverse)
            }
            "align_to"
                if call.tcx.crate_name(call.definition.krate).as_str() == "core"
                    && matches!(call.signature.inputs(), [receiver] if any_slice_ref(*receiver)) =>
            {
                Some(StandardOperation::SliceAlignTo)
            }
            "align_to_mut"
                if call.tcx.crate_name(call.definition.krate).as_str() == "core"
                    && matches!(
                        call.signature.inputs(),
                        [receiver]
                            if matches!(
                                receiver.kind(),
                                ty::Ref(_, inner, Mutability::Mut) if matches!(inner.kind(), ty::Slice(_))
                            )
                    ) =>
            {
                Some(StandardOperation::SliceAlignTo)
            }
            "to_vec"
                if call.signature.inputs().len() == 1
                    && vec_elem_ty(call.tcx, call.result_ty)
                        .is_some_and(is_trivial_clone_primitive_ty) =>
            {
                Some(StandardOperation::SliceToVec)
            }
            "starts_with"
                if matches!(
                    call.signature.inputs(),
                    [receiver, needle] if u16_slice_ref(*receiver) && u16_slice_ref(*needle)
                ) && call.signature.output().is_bool() =>
            {
                Some(StandardOperation::SliceStartsWithU16)
            }
            "ends_with"
                if matches!(
                    call.signature.inputs(),
                    [receiver, needle] if u16_slice_ref(*receiver) && u16_slice_ref(*needle)
                ) && call.signature.output().is_bool() =>
            {
                Some(StandardOperation::SliceEndsWithU16)
            }
            _ => None,
        };
    }
    let lang = call.tcx.lang_items();
    if let Some(trait_id) = call.trait_id() {
        if lang.get(LangItem::PartialEq) == Some(trait_id)
            && name == "eq"
            && matches!(
                call.signature.inputs(),
                [lhs, rhs] if u16_slice_ref(*lhs) && u16_slice_ref(*rhs)
            )
            && call.signature.output().is_bool()
        {
            return Some(StandardOperation::SliceEqU16);
        }
        if call.tcx.get_diagnostic_name(trait_id) == Some(sym::Ord)
            && name == "cmp"
            && matches!(
                call.signature.inputs(),
                [lhs, rhs] if u16_slice_ref(*lhs) && u16_slice_ref(*rhs)
            )
        {
            return Some(StandardOperation::SliceCmpU16);
        }
        if call.tcx.crate_name(call.definition.krate).as_str() == "core"
            && enclosing_mods_eq(call.tcx, call.definition, &["slice", "cmp"])
            && matches!(
                call.signature.inputs(),
                [lhs, rhs] if any_slice_ref(*lhs) && any_slice_ref(*rhs)
            )
        {
            if call.tcx.get_diagnostic_name(trait_id) == Some(sym::Ord) && name == "cmp" {
                return Some(StandardOperation::SliceCmp);
            }
            if call.tcx.crate_name(trait_id.krate).as_str() == "core"
                && call.tcx.item_name(trait_id).as_str() == "SliceOrd"
                && enclosing_mods_eq(call.tcx, trait_id, &["slice", "cmp"])
                && name == "compare"
            {
                return Some(StandardOperation::SliceCmp);
            }
        }
    }
    None
}

/// `core::iter::adapters::zip::{Zip::new, ZipImpl::new}` constructor methods returning `Zip<A, B>`.
pub(super) fn zip_new_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    if name != "new" || call.signature.inputs().len() != 2 {
        return None;
    }
    let tcx = call.tcx;
    if tcx.crate_name(call.definition.krate).as_str() != "core" {
        return None;
    }
    if !is_core_iter_zip_ty(tcx, call.signature.output()) {
        return None;
    }
    let is_zip_ctor = call
        .inherent_owner()
        .is_some_and(|owner| is_core_iter_zip_ty(tcx, owner))
        || call.trait_id().is_some_and(|tid| {
            tcx.crate_name(tid.krate).as_str() == "core"
                && tcx.item_name(tid).as_str() == "ZipImpl"
                && enclosing_mods_eq(tcx, tid, &["iter", "adapters", "zip"])
        });
    is_zip_ctor.then_some(StandardOperation::ZipNew)
}

fn is_core_iter_zip_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    let ty::Adt(def, _) = ty.kind() else {
        return false;
    };
    let did = def.did();
    tcx.crate_name(did.krate).as_str() == "core"
        && tcx.item_name(did).as_str() == "Zip"
        && enclosing_mods_eq(tcx, did, &["iter", "adapters", "zip"])
}

/// `Vec<T>` inherent methods, trait impls, and `Default::default`.
pub(super) fn vec_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    if call.receiver == Some(RepresentationCandidate::Vec) {
        if let AssocContainerKind::Inherent {
            owner,
            standard_impl: Some(RepresentationCandidate::Vec),
        } = call.container
        {
            return vec_inherent_op(call, owner, name);
        }
        return vec_trait_op(call, name);
    }
    vec_constructor_op(call, name)
}

fn vec_inherent_op<'tcx>(
    call: &AssocCall<'tcx>,
    owner: Ty<'tcx>,
    name: &str,
) -> Option<StandardOperation> {
    let tcx = call.tcx;
    match name {
        "len" => Some(StandardOperation::VecLen),
        "capacity" => Some(StandardOperation::VecCapacity),
        "push" => Some(StandardOperation::VecPush),
        "push_mut" => Some(StandardOperation::VecPushMut),
        "clear" => Some(StandardOperation::VecClear),
        "reserve_exact" => Some(StandardOperation::VecReserveExact),
        "shrink_to_fit" => Some(StandardOperation::VecShrinkToFit),
        "truncate" => Some(StandardOperation::VecTruncate),
        "resize" => vec_elem_ty(tcx, owner)
            .is_some_and(is_trivial_clone_primitive_ty)
            .then_some(StandardOperation::VecResize),
        "remove" => Some(StandardOperation::VecRemove),
        "swap_remove" => Some(StandardOperation::VecSwapRemove),
        "extend_from_slice" => vec_elem_ty(tcx, owner)
            .is_some_and(is_trivial_clone_primitive_ty)
            .then_some(StandardOperation::VecExtendFromSlice),
        "extend_desugared"
            if call.signature.inputs().len() == 2
                && vec_elem_ty(tcx, owner)
                    .is_some_and(|elem| matches!(elem.kind(), ty::Uint(ty::UintTy::U16)))
                && is_encode_utf16_ty(tcx, call.signature.inputs()[1]) =>
        {
            Some(StandardOperation::VecExtendEncodeUtf16)
        }
        _ => None,
    }
}

fn vec_trait_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    let lang = tcx.lang_items();
    if call.has_trait_diag("IntoIterator")
        && name == "into_iter"
        && call.signature.inputs().len() == 1
    {
        return match call.signature.inputs()[0].kind() {
            ty::Ref(_, _, Mutability::Not) => Some(StandardOperation::VecIter),
            ty::Ref(_, _, Mutability::Mut) => Some(StandardOperation::VecIterMut),
            _ => None,
        };
    }
    if lang.index_trait() == call.trait_id() && name == "index" {
        return match call.signature.inputs().get(1) {
            Some(&ty) if is_usize_range_index(tcx, ty) => Some(StandardOperation::VecRangeIndex),
            Some(&ty) if matches!(ty.kind(), ty::Uint(ty::UintTy::Usize)) => {
                Some(StandardOperation::VecIndex)
            }
            _ => None,
        };
    }
    if lang.index_mut_trait() == call.trait_id() && name == "index_mut" {
        return match call.signature.inputs().get(1) {
            Some(&ty) if is_usize_range_index(tcx, ty) => Some(StandardOperation::VecRangeIndexMut),
            Some(&ty) if matches!(ty.kind(), ty::Uint(ty::UintTy::Usize)) => {
                Some(StandardOperation::VecIndexMut)
            }
            _ => None,
        };
    }
    if call.has_trait_diag("Clone")
        && name == "clone"
        && call.signature.inputs().len() == 1
        && vec_elem_ty(tcx, call.result_ty).is_some_and(is_trivial_clone_primitive_ty)
    {
        return Some(StandardOperation::VecClone);
    }
    if lang.deref_trait() == call.trait_id() && name == "deref" {
        return Some(StandardOperation::VecAsSlice);
    }
    if lang.deref_mut_trait() == call.trait_id() && name == "deref_mut" {
        return Some(StandardOperation::VecAsMutSlice);
    }
    if lang.drop_trait() == call.trait_id() && name == "drop" {
        return Some(StandardOperation::VecDrop);
    }
    if ((name == "extend"
        && call
            .trait_id()
            .is_some_and(|tid| is_core_extend_trait(tcx, tid)))
        || (name == "spec_extend"
            && call
                .trait_id()
                .is_some_and(|tid| is_alloc_vec_spec_trait(tcx, tid, "SpecExtend"))))
        && call.signature.inputs().len() == 2
        && call
            .receiver_ty
            .and_then(|ty| vec_elem_ty(tcx, ty))
            .is_some_and(|elem| matches!(elem.kind(), ty::Uint(ty::UintTy::U16)))
    {
        let iter_ty = call.signature.inputs()[1];
        if is_encode_utf16_ty(tcx, iter_ty) {
            return Some(StandardOperation::VecExtendEncodeUtf16);
        }
        if name == "extend" && is_global_u16_vec_ty(tcx, iter_ty) {
            return Some(StandardOperation::VecExtendFromVec);
        }
    }
    None
}

fn vec_constructor_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    if call.result_owner == Some(RepresentationCandidate::Vec)
        && name == "from_iter"
        && (call.has_trait_diag("FromIterator")
            || call.trait_id().is_some_and(|tid| {
                is_alloc_vec_spec_trait(tcx, tid, "SpecFromIter")
                    || is_alloc_vec_spec_trait(tcx, tid, "SpecFromIterNested")
            }))
        && call.signature.inputs().len() == 1
        && vec_elem_ty(tcx, call.result_ty)
            .is_some_and(|elem| matches!(elem.kind(), ty::Uint(ty::UintTy::U16)))
        && is_encode_utf16_ty(tcx, call.signature.inputs()[0])
    {
        return Some(StandardOperation::VecFromEncodeUtf16);
    }

    (call.result_owner == Some(RepresentationCandidate::Vec)
        && call.has_trait_diag("Default")
        && name == "default"
        && call.signature.inputs().is_empty())
    .then_some(StandardOperation::VecNew)
}

fn is_global_u16_vec_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    let ty::Adt(definition, args) = ty.kind() else {
        return false;
    };
    tcx.get_diagnostic_name(definition.did()) == Some(sym::Vec)
        && args
            .types()
            .next()
            .is_some_and(|elem| matches!(elem.kind(), ty::Uint(ty::UintTy::U16)))
        && allocator_matches_global(tcx, args, 1) == Some(true)
}

fn is_core_extend_trait(tcx: TyCtxt<'_>, trait_id: DefId) -> bool {
    tcx.crate_name(trait_id.krate).as_str() == "core"
        && tcx.item_name(trait_id).as_str() == "Extend"
        && top_level_mod_name(tcx, trait_id).is_some_and(|m| m.as_str() == "iter")
}

fn is_alloc_vec_spec_trait(tcx: TyCtxt<'_>, trait_id: DefId, expected: &str) -> bool {
    tcx.crate_name(trait_id.krate).as_str() == "alloc"
        && tcx.item_name(trait_id).as_str() == expected
        && top_level_mod_name(tcx, trait_id).is_some_and(|m| m.as_str() == "vec")
}

/// `BTreeMap<K, V>` inherent methods, `Drop`, `IntoIterator`, `Clone`, and constructors (`new` / `default`).
pub(super) fn btree_map_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    if call.receiver == Some(RepresentationCandidate::BTreeMap) {
        if let AssocContainerKind::Inherent {
            owner,
            standard_impl: Some(RepresentationCandidate::BTreeMap),
        } = call.container
        {
            return btree_map_inherent_op(call, owner, name);
        }
        return btree_map_trait_op(call, name);
    }

    let tcx = call.tcx;
    (call.result_owner == Some(RepresentationCandidate::BTreeMap)
        && call.signature.inputs().is_empty()
        && ((call.standard_impl() == Some(RepresentationCandidate::BTreeMap) && name == "new")
            || (call.has_trait_diag("Default") && name == "default"))
        && btree_map_key_ty(tcx, call.result_ty).is_some_and(|k| is_native_map_key_ty(tcx, k)))
    .then_some(StandardOperation::BTreeMapNew)
}

fn btree_map_inherent_op<'tcx>(
    call: &AssocCall<'tcx>,
    owner: Ty<'tcx>,
    name: &str,
) -> Option<StandardOperation> {
    let tcx = call.tcx;
    let key_ty = btree_map_key_ty(tcx, owner).filter(|&k| is_native_map_key_ty(tcx, k))?;
    let valid_lookup = || {
        call.signature.inputs().len() == 2
            && is_native_map_lookup_key_ty(tcx, key_ty, call.signature.inputs()[1])
    };
    let is_shared_global = || {
        call.signature.inputs().len() == 1
            && matches!(
                call.signature.inputs()[0].kind(),
                ty::Ref(_, _, Mutability::Not)
            )
            && btree_map_global_kv(tcx, owner).is_some()
    };
    match name {
        "len" if call.signature.inputs().len() == 1 => Some(StandardOperation::BTreeMapLen),
        "is_empty" if call.signature.inputs().len() == 1 => {
            Some(StandardOperation::BTreeMapIsEmpty)
        }
        "clear" if call.signature.inputs().len() == 1 => Some(StandardOperation::BTreeMapClear),
        "contains_key" if valid_lookup() => Some(StandardOperation::BTreeMapContainsKey),
        "get" if valid_lookup() => Some(StandardOperation::BTreeMapGet),
        "get_mut" if valid_lookup() => Some(StandardOperation::BTreeMapGetMut),
        "insert" if call.signature.inputs().len() == 3 => Some(StandardOperation::BTreeMapInsert),
        "remove" if valid_lookup() => Some(StandardOperation::BTreeMapRemove),
        "iter" if is_shared_global() => Some(StandardOperation::BTreeMapIter),
        "keys" if is_shared_global() => Some(StandardOperation::BTreeMapKeys),
        "values" if is_shared_global() => Some(StandardOperation::BTreeMapValues),
        _ => None,
    }
}

fn btree_map_trait_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    let lang = tcx.lang_items();
    if lang.drop_trait() == call.trait_id() && name == "drop" {
        return call
            .receiver_ty
            .and_then(|ty| btree_map_key_ty(tcx, ty))
            .is_some_and(|k| is_native_map_key_ty(tcx, k))
            .then_some(StandardOperation::BTreeMapDrop);
    }
    let btree_map_did = tcx.get_diagnostic_item(Symbol::intern("BTreeMap"))?;
    if call.definition.krate != btree_map_did.krate {
        return None;
    }
    let (key_ty, val_ty) = call
        .receiver_ty
        .and_then(|ty| btree_map_global_kv(tcx, ty))?;
    if !is_native_map_key_ty(tcx, key_ty) {
        return None;
    }
    if call.has_trait_diag("IntoIterator")
        && name == "into_iter"
        && call.signature.inputs().len() == 1
    {
        return match call.signature.inputs()[0].kind() {
            ty::Ref(_, _, Mutability::Not) => Some(StandardOperation::BTreeMapIter),
            ty::Adt(..) => Some(StandardOperation::BTreeMapIntoIter),
            _ => None,
        };
    }
    if call.has_trait_diag("Clone")
        && name == "clone"
        && call.signature.inputs().len() == 1
        && matches!(
            call.signature.inputs()[0].kind(),
            ty::Ref(_, _, Mutability::Not)
        )
        && is_native_map_clone_val_ty(tcx, val_ty)
    {
        return Some(StandardOperation::BTreeMapClone);
    }
    None
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BTreeMapIterKind {
    Iter,
    Keys,
    Values,
    IntoIter,
}

/// `alloc::collections::btree_map::{Iter, Keys, Values, IntoIter}` trait impls
/// (`Iterator`, `DoubleEndedIterator`, `ExactSizeIterator`, `Clone`, `Default`, `Drop`).
pub(super) fn btree_map_iter_op<'tcx>(
    call: &AssocCall<'tcx>,
    name: &str,
) -> Option<StandardOperation> {
    if !call.is_trait_impl() {
        return None;
    }
    let tcx = call.tcx;
    let btree_map_did = tcx.get_diagnostic_item(Symbol::intern("BTreeMap"))?;
    if call.definition.krate != btree_map_did.krate {
        return None;
    }
    let self_ty = tcx.normalize_erasing_regions(
        typing_env(),
        tcx.type_of(tcx.parent(call.definition))
            .instantiate(tcx, call.arguments),
    );
    let (kind, key_ty) = btree_map_iter_kind(tcx, btree_map_did, self_ty)?;
    if !is_native_map_key_ty(tcx, key_ty) {
        return None;
    }

    let inputs = call.signature.inputs();
    if call.has_trait_diag("Default") && name == "default" && inputs.is_empty() {
        return Some(match kind {
            BTreeMapIterKind::Iter => StandardOperation::BTreeMapIterDefault,
            BTreeMapIterKind::Keys => StandardOperation::BTreeMapKeysDefault,
            BTreeMapIterKind::Values => StandardOperation::BTreeMapValuesDefault,
            BTreeMapIterKind::IntoIter => StandardOperation::BTreeMapIntoIterDefault,
        });
    }
    if inputs.len() != 1 {
        return None;
    }
    let mut_self = matches!(inputs[0].kind(), ty::Ref(_, _, Mutability::Mut));
    let ref_self = matches!(inputs[0].kind(), ty::Ref(_, _, Mutability::Not));
    let lang = tcx.lang_items();

    if call.has_trait_diag("Iterator") {
        return match name {
            "next" if mut_self => Some(match kind {
                BTreeMapIterKind::Iter => StandardOperation::BTreeMapIterNext,
                BTreeMapIterKind::Keys => StandardOperation::BTreeMapKeysNext,
                BTreeMapIterKind::Values => StandardOperation::BTreeMapValuesNext,
                BTreeMapIterKind::IntoIter => StandardOperation::BTreeMapIntoIterNext,
            }),
            "size_hint" if ref_self => Some(match kind {
                BTreeMapIterKind::Iter => StandardOperation::BTreeMapIterSizeHint,
                BTreeMapIterKind::Keys => StandardOperation::BTreeMapKeysSizeHint,
                BTreeMapIterKind::Values => StandardOperation::BTreeMapValuesSizeHint,
                BTreeMapIterKind::IntoIter => StandardOperation::BTreeMapIntoIterSizeHint,
            }),
            _ => None,
        };
    }
    if call.has_trait_diag("DoubleEndedIterator") && name == "next_back" && mut_self {
        return Some(match kind {
            BTreeMapIterKind::Iter => StandardOperation::BTreeMapIterNextBack,
            BTreeMapIterKind::Keys => StandardOperation::BTreeMapKeysNextBack,
            BTreeMapIterKind::Values => StandardOperation::BTreeMapValuesNextBack,
            BTreeMapIterKind::IntoIter => StandardOperation::BTreeMapIntoIterNextBack,
        });
    }
    if call
        .trait_id()
        .is_some_and(|tid| is_exact_size_iterator_trait(tcx, tid))
        && name == "len"
        && ref_self
    {
        return Some(match kind {
            BTreeMapIterKind::Iter => StandardOperation::BTreeMapIterLen,
            BTreeMapIterKind::Keys => StandardOperation::BTreeMapKeysLen,
            BTreeMapIterKind::Values => StandardOperation::BTreeMapValuesLen,
            BTreeMapIterKind::IntoIter => StandardOperation::BTreeMapIntoIterLen,
        });
    }
    if call.has_trait_diag("Clone") && name == "clone" && ref_self {
        return match kind {
            BTreeMapIterKind::Iter => Some(StandardOperation::BTreeMapIterClone),
            BTreeMapIterKind::Keys => Some(StandardOperation::BTreeMapKeysClone),
            BTreeMapIterKind::Values => Some(StandardOperation::BTreeMapValuesClone),
            BTreeMapIterKind::IntoIter => None,
        };
    }
    if lang.drop_trait() == call.trait_id()
        && name == "drop"
        && mut_self
        && kind == BTreeMapIterKind::IntoIter
    {
        return Some(StandardOperation::BTreeMapIntoIterDrop);
    }
    None
}

/// Whether `index` is one of the four `core::ops` range shapes over `usize` (`Range<usize>`,
/// `RangeFrom<usize>`, `RangeTo<usize>`, or `RangeFull`).
pub(super) fn is_usize_range_index<'tcx>(tcx: TyCtxt<'tcx>, index: Ty<'tcx>) -> bool {
    let ty::Adt(range, range_args) = index.kind() else {
        return false;
    };
    let usize_or_none = range_args
        .types()
        .all(|ty| matches!(ty.kind(), ty::Uint(ty::UintTy::Usize)));
    let lang = tcx.lang_items();
    let shapes = [
        lang.range_struct(),
        lang.range_from_struct(),
        lang.range_to_struct(),
        lang.range_full_struct(),
    ];
    usize_or_none && shapes.contains(&Some(range.did()))
}

pub(super) fn is_trivial_clone_primitive_ty(ty: Ty<'_>) -> bool {
    matches!(
        ty.kind(),
        ty::Bool | ty::Char | ty::Int(_) | ty::Uint(_) | ty::Float(_)
    )
}

pub(super) fn vec_elem_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::Adt(definition, args) = ty.kind() else {
        return None;
    };
    if tcx.get_diagnostic_name(definition.did()) != Some(sym::Vec) {
        return None;
    }
    let elem = args.types().next();
    elem
}

fn btree_map_key_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::Adt(definition, args) = ty.kind() else {
        return None;
    };
    if !tcx
        .get_diagnostic_name(definition.did())
        .is_some_and(|name| name.as_str() == "BTreeMap")
    {
        return None;
    }
    let key = args.types().next();
    key
}

fn btree_map_global_kv<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<(Ty<'tcx>, Ty<'tcx>)> {
    let ty::Adt(definition, args) = ty.kind() else {
        return None;
    };
    if !tcx
        .get_diagnostic_name(definition.did())
        .is_some_and(|name| name.as_str() == "BTreeMap")
    {
        return None;
    }
    if allocator_matches_global(tcx, args, 2) != Some(true) {
        return None;
    }
    let mut types = args.types();
    Some((types.next()?, types.next()?))
}

fn btree_map_iter_kind<'tcx>(
    tcx: TyCtxt<'tcx>,
    btree_map_did: DefId,
    ty: Ty<'tcx>,
) -> Option<(BTreeMapIterKind, Ty<'tcx>)> {
    let ty::Adt(definition, args) = ty.kind() else {
        return None;
    };
    if tcx.parent(definition.did()) != tcx.parent(btree_map_did) {
        return None;
    }
    let kind = match tcx.item_name(definition.did()).as_str() {
        "Iter" => BTreeMapIterKind::Iter,
        "Keys" => BTreeMapIterKind::Keys,
        "Values" => BTreeMapIterKind::Values,
        "IntoIter" => BTreeMapIterKind::IntoIter,
        _ => return None,
    };
    if kind == BTreeMapIterKind::IntoIter && allocator_matches_global(tcx, args, 2) != Some(true) {
        return None;
    }
    let key_ty = args.types().next()?;
    Some((kind, key_ty))
}

fn is_exact_size_iterator_trait(tcx: TyCtxt<'_>, trait_id: DefId) -> bool {
    let Some(iter_did) = tcx.get_diagnostic_item(Symbol::intern("Iterator")) else {
        return false;
    };
    trait_id.krate == iter_did.krate && tcx.item_name(trait_id).as_str() == "ExactSizeIterator"
}

fn is_native_map_clone_val_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    is_trivial_clone_primitive_ty(ty)
        || is_shared_str_ref(ty)
        || matches!(
            ty.kind(),
            ty::Adt(definition, _) if tcx.lang_items().string() == Some(definition.did())
        )
}

fn is_native_map_key_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    match ty.kind() {
        ty::Bool | ty::Char => true,
        ty::Int(int) => matches!(
            int,
            ty::IntTy::I8 | ty::IntTy::I16 | ty::IntTy::I32 | ty::IntTy::Isize | ty::IntTy::I64
        ),
        ty::Uint(uint) => matches!(
            uint,
            ty::UintTy::U8
                | ty::UintTy::U16
                | ty::UintTy::U32
                | ty::UintTy::Usize
                | ty::UintTy::U64
        ),
        ty::Ref(_, pointee, Mutability::Not) if pointee.is_str() => true,
        ty::Adt(definition, _) => tcx.lang_items().string() == Some(definition.did()),
        _ => false,
    }
}

fn is_native_map_lookup_key_ty<'tcx>(
    tcx: TyCtxt<'tcx>,
    key_ty: Ty<'tcx>,
    arg_ty: Ty<'tcx>,
) -> bool {
    let ty::Ref(_, q_ty, Mutability::Not) = arg_ty.kind() else {
        return false;
    };
    if q_ty == key_ty || (is_shared_str_ref(key_ty) && is_shared_str_ref(q_ty)) {
        return true;
    }
    if q_ty.is_str() {
        return is_shared_str_ref(key_ty)
            || matches!(
                key_ty.kind(),
                ty::Adt(def, _) if tcx.lang_items().string() == Some(def.did())
            );
    }
    false
}
