//! Classification of rustc standard library operations and nominal ADT metadata directly into
//! JIR-S schema enums (`StandardOperation` and `AdtMeta`).

use rustc_attr_ir::LangItem;
use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId;
use rustc_hir::Mutability;
use rustc_middle::ty::{self, Instance, Ty, TyCtxt, TypeVisitableExt};
use rustc_span::{sym, Symbol};

use mires_object::jir::semantic::{DropGlueLoop, StandardOperation};
use mires_object::jir::types::{
    AdtMeta, AllocatorIdentity, BoundaryKind, IteratorIdentity, NominalAbi, PinnedBoundary,
    RepresentationCandidate,
};

use crate::value::typing_env;

/// Classifies a standard library function or method call/body into its JIR-S [`StandardOperation`].
pub(crate) fn standard_operation<'tcx>(
    tcx: TyCtxt<'tcx>,
    definition: DefId,
    arguments: ty::GenericArgs<'tcx>,
) -> Option<StandardOperation> {
    let diag = tcx.get_diagnostic_name(definition);
    if let Some(op) = diag.and_then(|name| diagnostic_item_op(name.as_str())) {
        return Some(op);
    }
    if let Some(op) = free_fn_op(tcx, definition, arguments, diag) {
        return Some(op);
    }
    if let Some(op) = associated_item_op(tcx, definition, arguments, diag) {
        return Some(op);
    }
    diag.and_then(|name| jir_diagnostic_item_op(name.as_str()))
}

/// Core diagnostic-item operations whose identity is settled unconditionally by their diagnostic
/// name.
fn diagnostic_item_op(name: &str) -> Option<StandardOperation> {
    Some(match name {
        "vec_new" => StandardOperation::VecNew,
        "vec_with_capacity" => StandardOperation::VecWithCapacity,
        "vec_reserve" => StandardOperation::VecReserve,
        "vec_as_slice" => StandardOperation::VecAsSlice,
        "vec_as_mut_slice" => StandardOperation::VecAsMutSlice,
        "vec_pop" => StandardOperation::VecPop,
        "vec_is_empty" => StandardOperation::VecIsEmpty,
        "box_assume_init_into_vec_unsafe" => StandardOperation::VecFromBoxArray,
        "string_new" => StandardOperation::StringNew,
        "string_as_str" => StandardOperation::StringAsStr,
        "string_push_str" => StandardOperation::StringPushStr,
        _ => return None,
    })
}

/// JIR-only standard-library operations identified strictly by rustc diagnostic items
/// (`patches/0016-host-sort-and-case-mapping.patch` and native `String`/`Vec` sysroot hooks).
fn jir_diagnostic_item_op(name: &str) -> Option<StandardOperation> {
    Some(match name {
        "mires_slice_stable_sort" | "mires_slice_unstable_sort" => StandardOperation::SliceSort,
        "mires_slice_sort_cmp" => StandardOperation::SliceSortCmp,
        "mires_str_to_lowercase" => StandardOperation::StrToLowercase,
        "mires_str_to_uppercase" => StandardOperation::StrToUppercase,
        "mires_typed_alloc" => StandardOperation::TypedAlloc,
        "mires_typed_realloc" => StandardOperation::TypedRealloc,
        "mires_typed_dealloc" => StandardOperation::TypedDealloc,
        "mires_box_new" => StandardOperation::BoxNew,
        "mires_typed_dealloc_raw" => StandardOperation::TypedDeallocRaw,
        "mires_rc_alloc_slice" => StandardOperation::RcAllocSlice,
        "mires_arc_alloc_slice" => StandardOperation::ArcAllocSlice,
        "mires_str_new" => StandardOperation::NativeStrNew,
        "mires_str_with_capacity" => StandardOperation::NativeStrWithCapacity,
        "mires_str_from_str" => StandardOperation::NativeStrFromStr,
        "mires_str_as_str" => StandardOperation::NativeStrAsStr,
        "mires_str_len" => StandardOperation::NativeStrLen,
        "mires_str_capacity" => StandardOperation::NativeStrCapacity,
        "mires_str_push_str" => StandardOperation::NativeStrPushStr,
        "mires_str_push" => StandardOperation::NativeStrPush,
        "mires_str_clear" => StandardOperation::NativeStrClear,
        "mires_str_truncate_unchecked" => StandardOperation::NativeStrTruncate,
        "mires_str_reserve" => StandardOperation::NativeStrReserve,
        "mires_str_shrink_to" => StandardOperation::NativeStrShrinkTo,
        "mires_str_from_vec_unchecked" => StandardOperation::NativeStrFromVec,
        "mires_str_into_bytes" => StandardOperation::NativeStrIntoBytes,
        "mires_str_replace_slice" => StandardOperation::NativeStrReplaceSlice,
        "mires_str_extend_within" => StandardOperation::NativeStrExtendWithin,
        "mires_str_clone_from" => StandardOperation::NativeStrCloneFrom,
        "mires_str_to_ascii_lowercase" => StandardOperation::NativeStrToAsciiLowercase,
        "mires_str_to_ascii_uppercase" => StandardOperation::NativeStrToAsciiUppercase,
        "mires_str_repeat" => StandardOperation::NativeStrRepeat,
        "mires_str_eq" => StandardOperation::BstrEq,
        "mires_str_cmp" => StandardOperation::BstrCmp,
        "mires_str_starts_with" => StandardOperation::BstrStartsWith,
        "mires_str_ends_with" => StandardOperation::BstrEndsWith,
        "mires_str_contains" => StandardOperation::BstrContains,
        "mires_str_find_char" => StandardOperation::BstrFindChar,
        "mires_str_rfind_char" => StandardOperation::BstrRfindChar,
        "mires_str_find_str" => StandardOperation::BstrFindStr,
        "mires_str_rfind_str" => StandardOperation::BstrRfindStr,
        "mires_vec_new" => StandardOperation::NativeVecNew,
        "mires_vec_with_capacity" => StandardOperation::NativeVecWithCapacity,
        "mires_vec_from_elem_zeroed" => StandardOperation::NativeVecFromElemZeroed,
        "mires_vec_from_array" => StandardOperation::NativeVecFromArray,
        "mires_vec_from_raw_parts" => StandardOperation::NativeVecFromRawParts,
        "mires_vec_capacity" => StandardOperation::NativeVecCapacity,
        "mires_vec_as_ptr" => StandardOperation::NativeVecAsPtr,
        "mires_vec_as_mut_ptr" => StandardOperation::NativeVecAsMutPtr,
        "mires_vec_as_slice" => StandardOperation::NativeVecAsSlice,
        "mires_vec_as_mut_slice" => StandardOperation::NativeVecAsMutSlice,
        "mires_vec_reserve" => StandardOperation::NativeVecReserve,
        "mires_vec_reserve_exact" => StandardOperation::NativeVecReserveExact,
        "mires_vec_try_reserve" => StandardOperation::NativeVecTryReserve,
        "mires_vec_try_reserve_exact" => StandardOperation::NativeVecTryReserveExact,
        "mires_vec_shrink_to" => StandardOperation::NativeVecShrinkTo,
        "mires_vec_try_shrink_to" => StandardOperation::NativeVecTryShrinkTo,
        "mires_vec_grow_one" => StandardOperation::NativeVecGrowOne,
        "mires_vec_push" => StandardOperation::NativeVecPush,
        "mires_vec_push_mut" => StandardOperation::NativeVecPushMut,
        "mires_vec_pop" => StandardOperation::NativeVecPop,
        "mires_vec_into_boxed_slice" => StandardOperation::NativeVecIntoBoxedSlice,
        _ => return None,
    })
}

/// Free functions and format-args constructors requiring signature inspection.
fn free_fn_op<'tcx>(
    tcx: TyCtxt<'tcx>,
    definition: DefId,
    arguments: ty::GenericArgs<'tcx>,
    diag: Option<Symbol>,
) -> Option<StandardOperation> {
    if tcx.intrinsic(definition).is_some() && tcx.item_name(definition).as_str() == "type_id_eq" {
        let sig = tcx
            .fn_sig(definition)
            .instantiate(tcx, arguments)
            .skip_binder();
        if matches!(
            sig.inputs(),
            [a, b] if is_type_id_ty(tcx, *a) && is_type_id_ty(tcx, *b)
        ) && sig.output().is_bool()
        {
            return Some(StandardOperation::TypeIdEq);
        }
    }
    if let Some(op) = format_to_string_operation(tcx, definition, arguments)
        .or_else(|| format_args_item_operation(tcx, definition, arguments))
    {
        return Some(op);
    }
    let diag = diag?;
    match diag.as_str() {
        "mires_rc_same_alloc" | "mires_arc_same_alloc" => {
            let sig = tcx
                .fn_sig(definition)
                .instantiate(tcx, arguments)
                .skip_binder();
            let [a, b] = sig.inputs() else {
                return None;
            };
            if !sig.output().is_bool() {
                return None;
            }
            let (ty::Ref(_, a_inner, Mutability::Not), ty::Ref(_, b_inner, Mutability::Not)) =
                (a.kind(), b.kind())
            else {
                return None;
            };
            if a_inner != b_inner {
                return None;
            }
            let expected = if diag.as_str() == "mires_rc_same_alloc" {
                RepresentationCandidate::Rc
            } else {
                RepresentationCandidate::Arc
            };
            (standard_owner(tcx, a_inner) == Some(expected)
                && rc_global_payload(tcx, a_inner).is_some())
            .then_some(StandardOperation::RcSameAlloc)
        }
        "vec_from_elem" => {
            let sig = tcx
                .fn_sig(definition)
                .instantiate(tcx, arguments)
                .skip_binder();
            vec_elem_ty(tcx, sig.output())
                .is_some_and(is_trivial_clone_primitive_ty)
                .then_some(StandardOperation::VecFromElem)
        }
        "mem_replace" => {
            let sig = tcx
                .fn_sig(definition)
                .instantiate(tcx, arguments)
                .skip_binder();
            let [dest, src] = sig.inputs() else {
                return None;
            };
            let is_vec_mut_ref = matches!(
                dest.kind(),
                ty::Ref(_, p, Mutability::Mut)
                    if standard_owner(tcx, p) == Some(RepresentationCandidate::Vec)
            );
            (is_vec_mut_ref
                && standard_owner(tcx, *src) == Some(RepresentationCandidate::Vec)
                && standard_owner(tcx, sig.output()) == Some(RepresentationCandidate::Vec))
            .then_some(StandardOperation::VecReplace)
        }
        "mem_swap" => {
            let sig = tcx
                .fn_sig(definition)
                .instantiate(tcx, arguments)
                .skip_binder();
            let [left, right] = sig.inputs() else {
                return None;
            };
            let is_vec_mut_ref = |ty: Ty<'tcx>| {
                matches!(
                    ty.kind(),
                    ty::Ref(_, p, Mutability::Mut)
                        if standard_owner(tcx, p) == Some(RepresentationCandidate::Vec)
                )
            };
            (is_vec_mut_ref(*left) && is_vec_mut_ref(*right))
                .then_some(StandardOperation::VecMemSwap)
        }
        _ => None,
    }
}

/// Container metadata for an associated item call: either an inherent impl on a concrete owner
/// type, a trait method / trait impl carrying trait identity, or an unresolved error-tainted impl.
#[derive(Clone, Copy)]
enum AssocContainerKind<'tcx> {
    Inherent {
        owner: Ty<'tcx>,
        standard_impl: Option<RepresentationCandidate>,
    },
    Trait {
        trait_id: DefId,
        trait_diag: Option<Symbol>,
        trait_item_diag: Option<Symbol>,
        is_impl: bool,
    },
    UnresolvedTraitImpl,
}

/// Shared context precomputed once for an associated method/item candidate.
struct AssocCall<'tcx> {
    tcx: TyCtxt<'tcx>,
    definition: DefId,
    arguments: ty::GenericArgs<'tcx>,
    diag: Option<Symbol>,
    signature: ty::FnSig<'tcx>,
    container: AssocContainerKind<'tcx>,
    receiver_ty: Option<Ty<'tcx>>,
    receiver: Option<RepresentationCandidate>,
    result_ty: Ty<'tcx>,
    result_owner: Option<RepresentationCandidate>,
}

impl<'tcx> AssocCall<'tcx> {
    fn has_diag(&self, expected: &str) -> bool {
        self.diag.is_some_and(|sym| sym.as_str() == expected)
    }

    fn inherent_owner(&self) -> Option<Ty<'tcx>> {
        match self.container {
            AssocContainerKind::Inherent { owner, .. } => Some(owner),
            AssocContainerKind::Trait { .. } | AssocContainerKind::UnresolvedTraitImpl => None,
        }
    }

    fn standard_impl(&self) -> Option<RepresentationCandidate> {
        match self.container {
            AssocContainerKind::Inherent { standard_impl, .. } => standard_impl,
            AssocContainerKind::Trait { .. } | AssocContainerKind::UnresolvedTraitImpl => None,
        }
    }

    fn trait_id(&self) -> Option<DefId> {
        match self.container {
            AssocContainerKind::Trait { trait_id, .. } => Some(trait_id),
            AssocContainerKind::Inherent { .. } | AssocContainerKind::UnresolvedTraitImpl => None,
        }
    }

    fn is_trait_impl(&self) -> bool {
        matches!(
            self.container,
            AssocContainerKind::Trait { is_impl: true, .. }
                | AssocContainerKind::UnresolvedTraitImpl
        )
    }

    fn has_trait_diag(&self, expected: &str) -> bool {
        matches!(
            self.container,
            AssocContainerKind::Trait {
                trait_diag: Some(sym),
                ..
            } if sym.as_str() == expected
        )
    }

    fn has_trait_item_diag(&self, expected: &str) -> bool {
        matches!(
            self.container,
            AssocContainerKind::Trait {
                trait_item_diag: Some(sym),
                ..
            } if sym.as_str() == expected
        )
    }
}

fn associated_item_op<'tcx>(
    tcx: TyCtxt<'tcx>,
    definition: DefId,
    arguments: ty::GenericArgs<'tcx>,
    diag: Option<Symbol>,
) -> Option<StandardOperation> {
    let associated = tcx.opt_associated_item(definition)?;
    let signature = tcx
        .fn_sig(definition)
        .instantiate(tcx, arguments)
        .skip_binder();
    // An unrelated impl can accept a standard value or return String. Only the owning standard
    // impl gives inherent method names their semantic identity.
    let container = match associated.container {
        ty::AssocContainer::InherentImpl => {
            let owner = tcx.normalize_erasing_regions(
                typing_env(),
                tcx.type_of(tcx.parent(definition))
                    .instantiate(tcx, arguments),
            );
            AssocContainerKind::Inherent {
                owner,
                standard_impl: standard_owner(tcx, owner),
            }
        }
        ty::AssocContainer::Trait => {
            let trait_id = tcx.parent(definition);
            AssocContainerKind::Trait {
                trait_id,
                trait_diag: tcx.get_diagnostic_name(trait_id),
                trait_item_diag: diag,
                is_impl: false,
            }
        }
        ty::AssocContainer::TraitImpl(Ok(trait_item)) => {
            let trait_id = tcx.parent(trait_item);
            AssocContainerKind::Trait {
                trait_id,
                trait_diag: tcx.get_diagnostic_name(trait_id),
                trait_item_diag: tcx.get_diagnostic_name(trait_item),
                is_impl: true,
            }
        }
        ty::AssocContainer::TraitImpl(Err(_)) => AssocContainerKind::UnresolvedTraitImpl,
    };
    let receiver_ty = signature.inputs().first().map(|ty| ty.peel_refs());
    let receiver = receiver_ty.and_then(|ty| standard_owner(tcx, ty));
    let result_ty = signature.output().peel_refs();
    let result_owner = standard_owner(tcx, result_ty);
    let name_sym = associated.name();
    let name = name_sym.as_str();
    let call = AssocCall {
        tcx,
        definition,
        arguments,
        diag,
        signature,
        container,
        receiver_ty,
        receiver,
        result_ty,
        result_owner,
    };

    fmt_op(&call, name)
        .or_else(|| type_id_op(&call, name))
        .or_else(|| slice_op(&call, name))
        .or_else(|| vec_op(&call, name))
        .or_else(|| string_op(&call, name))
        .or_else(|| btree_map_op(&call, name))
        .or_else(|| btree_map_iter_op(&call, name))
        .or_else(|| rc_op(&call, name))
        .or_else(|| refcell_op(&call, name))
        .or_else(|| mutex_rwlock_op(&call, name))
}

/// Whether `ty` is the compiler's `#[lang = "type_id"]` (`core::any::TypeId`) struct.
fn is_type_id_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    tcx.lang_items()
        .get(LangItem::TypeId)
        .is_some_and(|type_id| matches!(ty.kind(), ty::Adt(def, _) if def.did() == type_id))
}

/// `<core::any::TypeId as core::cmp::PartialEq>::{eq, ne}`, identified purely from
/// `LangItem::PartialEq` and `LangItem::TypeId`.
fn type_id_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    if call.trait_id() != tcx.lang_items().get(LangItem::PartialEq) {
        return None;
    }
    let is_type_id_ref = |ty: Ty<'tcx>| {
        matches!(
            ty.kind(),
            ty::Ref(_, pointee, Mutability::Not) if is_type_id_ty(tcx, pointee)
        )
    };
    if !matches!(
        call.signature.inputs(),
        [a, b] if is_type_id_ref(*a) && is_type_id_ref(*b)
    ) || !call.signature.output().is_bool()
    {
        return None;
    }
    match name {
        "eq" => Some(StandardOperation::TypeIdPartialEq),
        "ne" => Some(StandardOperation::TypeIdPartialNe),
        _ => None,
    }
}

/// Returns the top-level module name inside `def_id`'s defining crate, if any.
fn top_level_mod_name(tcx: TyCtxt<'_>, mut cur: DefId) -> Option<Symbol> {
    while !cur.is_crate_root() {
        let parent = tcx.parent(cur);
        if parent.is_crate_root() {
            return matches!(tcx.def_kind(cur), DefKind::Mod).then(|| tcx.item_name(cur));
        }
        cur = parent;
    }
    None
}

/// Whether `instance` is a `Drop::drop` implementation inside `alloc::vec` or `alloc::raw_vec`
/// (e.g. `RawVec::drop`, `vec::into_iter::{IntoIter, DropGuard}::drop`), identified purely via
/// `LangItem::Drop`, `sym::Vec`'s crate (`alloc`), and the rustc module hierarchy.
pub(crate) fn is_std_container_drop<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>) -> bool {
    let ty::InstanceKind::Item(def_id) = instance.def else {
        return false;
    };
    let Some(alloc_krate) = tcx.get_diagnostic_item(sym::Vec).map(|d| d.krate) else {
        return false;
    };
    if def_id.krate != alloc_krate {
        return false;
    }
    let Some(assoc) = tcx.opt_associated_item(def_id) else {
        return false;
    };
    let ty::AssocContainer::TraitImpl(Ok(trait_item)) = assoc.container else {
        return false;
    };
    if tcx.lang_items().drop_trait() != Some(tcx.parent(trait_item))
        || assoc.name().as_str() != "drop"
    {
        return false;
    }
    top_level_mod_name(tcx, def_id)
        .is_some_and(|name| matches!(name.as_str(), "vec" | "raw_vec" | "boxed"))
}

/// Classifies whether a compiler-generated `DropGlue` for `ty` targets a bounded standard
/// iterator/guard (`alloc::vec::into_iter::{IntoIter, DropGuard}`), using `sym::Vec`'s crate
/// (`alloc`) and rustc's module hierarchy.
pub(crate) fn drop_glue_loop_bound<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> DropGlueLoop {
    let ty::Adt(def, _) = ty.kind() else {
        return DropGlueLoop::General;
    };
    let Some(alloc_krate) = tcx.get_diagnostic_item(sym::Vec).map(|d| d.krate) else {
        return DropGlueLoop::General;
    };
    let def_id = def.did();
    if def_id.krate != alloc_krate {
        return DropGlueLoop::General;
    }
    if !matches!(tcx.item_name(def_id).as_str(), "IntoIter" | "DropGuard") {
        return DropGlueLoop::General;
    }
    let mut cur = def_id;
    while !cur.is_crate_root() {
        let parent = tcx.parent(cur);
        if matches!(tcx.def_kind(cur), DefKind::Mod)
            && tcx.item_name(cur).as_str() == "into_iter"
            && !parent.is_crate_root()
            && matches!(tcx.def_kind(parent), DefKind::Mod)
            && tcx.item_name(parent).as_str() == "vec"
            && tcx.parent(parent).is_crate_root()
        {
            return DropGlueLoop::BoundedStd;
        }
        cur = parent;
    }
    DropGlueLoop::General
}

/// Formatting, `Display`/`ToString`, and float `FromStr` operations.
fn fmt_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    if call.has_trait_diag("mires_from_str")
        && name == "from_str"
        && call.is_trait_impl()
        && matches!(call.signature.inputs(), [input] if is_shared_str_ref(*input))
    {
        let self_ty = tcx.normalize_erasing_regions(
            typing_env(),
            tcx.type_of(tcx.parent(call.definition))
                .instantiate(tcx, call.arguments),
        );
        match self_ty.kind() {
            ty::Float(ty::FloatTy::F64) => return Some(StandardOperation::F64FromStr),
            ty::Float(ty::FloatTy::F32) => return Some(StandardOperation::F32FromStr),
            _ => {}
        }
    }

    let global_string_result = tcx.lang_items().string().is_some_and(
        |string| matches!(call.signature.output().kind(), ty::Adt(def, _) if def.did() == string),
    );
    if global_string_result {
        if call.has_diag("mires_spec_to_string")
            && matches!(
                call.signature.inputs(),
                [input]
                    if matches!(
                        input.kind(),
                        ty::Ref(_, pointee, Mutability::Not)
                            if matches!(pointee.kind(), ty::Float(ty::FloatTy::F64))
                    )
            )
        {
            return Some(StandardOperation::F64SpecToString);
        }
        if call.has_trait_item_diag("to_string_method") {
            if let Some(display) = shared_primitive_display(call.signature.inputs()) {
                return Some(match display {
                    PrimitiveDisplay::Integer => StandardOperation::IntToString,
                    PrimitiveDisplay::Bool => StandardOperation::BoolToString,
                    PrimitiveDisplay::Char => StandardOperation::CharToString,
                });
            }
        }
    }

    if call.receiver == Some(RepresentationCandidate::String) {
        if call.has_diag("mires_fmt_write_fmt") {
            return Some(StandardOperation::StringFmtWriteFmt);
        }
        if call.has_trait_diag("FmtWrite") {
            return match name {
                "write_str" => Some(StandardOperation::StringFmtWriteStr),
                "write_char" => Some(StandardOperation::StringFmtWriteChar),
                _ => None,
            };
        }
    }

    None
}

/// Inherent and core comparison `[T]` slice operations.
fn slice_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    if !call
        .receiver_ty
        .is_some_and(|receiver| matches!(receiver.kind(), ty::Slice(_)))
    {
        return None;
    }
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
    }
    None
}

/// `Vec<T>` inherent methods, trait impls, and `Default::default`.
fn vec_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    let lang = tcx.lang_items();
    if call.receiver == Some(RepresentationCandidate::Vec) {
        if let AssocContainerKind::Inherent {
            owner,
            standard_impl: Some(RepresentationCandidate::Vec),
        } = call.container
        {
            return match name {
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
                        && vec_elem_ty(tcx, owner).is_some_and(|elem| {
                            matches!(elem.kind(), ty::Uint(ty::UintTy::U16))
                        })
                        && is_encode_utf16_ty(tcx, call.signature.inputs()[1]) =>
                {
                    Some(StandardOperation::VecExtendEncodeUtf16)
                }
                _ => None,
            };
        }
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
                Some(&ty) if is_usize_range_index(tcx, ty) => {
                    Some(StandardOperation::VecRangeIndex)
                }
                Some(&ty) if matches!(ty.kind(), ty::Uint(ty::UintTy::Usize)) => {
                    Some(StandardOperation::VecIndex)
                }
                _ => None,
            };
        }
        if lang.index_mut_trait() == call.trait_id() && name == "index_mut" {
            return match call.signature.inputs().get(1) {
                Some(&ty) if is_usize_range_index(tcx, ty) => {
                    Some(StandardOperation::VecRangeIndexMut)
                }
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
        return None;
    }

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

fn is_encode_utf16_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    let ty::Adt(def, _) = ty.kind() else {
        return false;
    };
    let did = def.did();
    tcx.crate_name(did.krate).as_str() == "core"
        && tcx.item_name(did).as_str() == "EncodeUtf16"
        && tcx
            .opt_parent(did)
            .filter(|&m| tcx.opt_item_name(m).is_some_and(|s| s.as_str() == "iter"))
            .and_then(|m| tcx.opt_parent(m))
            .and_then(|gp| tcx.opt_item_name(gp))
            .is_some_and(|s| s.as_str() == "str")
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

fn is_str_chars_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    let ty::Adt(def, _) = ty.kind() else {
        return false;
    };
    let did = def.did();
    tcx.crate_name(did.krate).as_str() == "core"
        && tcx.item_name(did).as_str() == "Chars"
        && tcx
            .opt_parent(did)
            .filter(|&m| tcx.opt_item_name(m).is_some_and(|s| s.as_str() == "iter"))
            .and_then(|m| tcx.opt_parent(m))
            .and_then(|gp| tcx.opt_item_name(gp))
            .is_some_and(|s| s.as_str() == "str")
}

/// `String` inherent methods, trait impls, `String::with_capacity`, `String::from_utf16`,
/// and `str::encode_utf16` / `EncodeUtf16` iterator ops.
fn string_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    let lang = tcx.lang_items();
    if call.receiver == Some(RepresentationCandidate::String) {
        if call.standard_impl() == Some(RepresentationCandidate::String) {
            return match name {
                "len" => Some(StandardOperation::StringLen),
                "capacity" => Some(StandardOperation::StringCapacity),
                "push" => Some(StandardOperation::StringPush),
                "push_str" => Some(StandardOperation::StringPushStr),
                "clear" => Some(StandardOperation::StringClear),
                "as_str" => Some(StandardOperation::StringAsStr),
                "pop"
                    if matches!(
                        call.signature.inputs(),
                        [recv] if matches!(recv.kind(), ty::Ref(_, _, Mutability::Mut))
                    ) && matches!(
                        call.signature.output().kind(),
                        ty::Adt(def, args)
                            if lang.option_type() == Some(def.did())
                                && args.types().next().is_some_and(|t| matches!(t.kind(), ty::Char))
                    ) =>
                {
                    Some(StandardOperation::NativeStrPop)
                }
                _ => None,
            };
        }
        if lang.deref_trait() == call.trait_id() && name == "deref" {
            return Some(StandardOperation::StringAsStr);
        }
        if lang.drop_trait() == call.trait_id() && name == "drop" {
            return Some(StandardOperation::StringDrop);
        }
        return None;
    }

    if call
        .inherent_owner()
        .is_some_and(|owner| matches!(owner.kind(), ty::Str))
        && name == "encode_utf16"
        && call.signature.inputs().len() == 1
        && is_encode_utf16_ty(tcx, call.result_ty)
    {
        return Some(StandardOperation::StrEncodeUtf16);
    }

    if call
        .receiver_ty
        .is_some_and(|recv| is_encode_utf16_ty(tcx, recv))
        && call.has_trait_diag("Iterator")
    {
        return match name {
            "next" if call.signature.inputs().len() == 1 => {
                Some(StandardOperation::EncodeUtf16Next)
            }
            "size_hint" if call.signature.inputs().len() == 1 => {
                Some(StandardOperation::EncodeUtf16SizeHint)
            }
            "count" if call.signature.inputs().len() == 1 => {
                Some(StandardOperation::EncodeUtf16Count)
            }
            _ => None,
        };
    }

    if call
        .receiver_ty
        .is_some_and(|recv| is_str_chars_ty(tcx, recv))
    {
        if call.has_trait_diag("Iterator") {
            return match name {
                "next" if call.signature.inputs().len() == 1 => Some(StandardOperation::CharsNext),
                "size_hint" if call.signature.inputs().len() == 1 => {
                    Some(StandardOperation::CharsSizeHint)
                }
                "count" if call.signature.inputs().len() == 1 => {
                    Some(StandardOperation::CharsCount)
                }
                _ => None,
            };
        }
        if call.has_trait_diag("DoubleEndedIterator")
            && name == "next_back"
            && call.signature.inputs().len() == 1
        {
            return Some(StandardOperation::CharsNextBack);
        }
        if call
            .inherent_owner()
            .is_some_and(|o| is_str_chars_ty(tcx, o))
            && name == "as_str"
            && call.signature.inputs().len() == 1
            && is_shared_str_ref(call.result_ty)
        {
            return Some(StandardOperation::CharsAsStr);
        }
        return None;
    }

    if call.standard_impl() == Some(RepresentationCandidate::String)
        && matches!(name, "from_utf16" | "from_utf16_lossy")
        && call.signature.inputs().len() == 1
        && matches!(
            call.signature.inputs()[0].kind(),
            ty::Ref(_, inner, Mutability::Not)
                if matches!(inner.kind(), ty::Slice(elem) if matches!(elem.kind(), ty::Uint(ty::UintTy::U16)))
        )
    {
        return Some(if name == "from_utf16" {
            StandardOperation::StrFromUtf16
        } else {
            StandardOperation::StrFromUtf16Lossy
        });
    }

    (call.result_owner == Some(RepresentationCandidate::String)
        && call.standard_impl() == Some(RepresentationCandidate::String)
        && name == "with_capacity")
        .then_some(StandardOperation::StringWithCapacity)
}

/// `BTreeMap<K, V>` inherent methods, `Drop`, `IntoIterator`, `Clone`, and constructors (`new` / `default`).
fn btree_map_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    let lang = tcx.lang_items();
    if call.receiver == Some(RepresentationCandidate::BTreeMap) {
        if let AssocContainerKind::Inherent {
            owner,
            standard_impl: Some(RepresentationCandidate::BTreeMap),
        } = call.container
        {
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
            return match name {
                "len" if call.signature.inputs().len() == 1 => Some(StandardOperation::BTreeMapLen),
                "is_empty" if call.signature.inputs().len() == 1 => {
                    Some(StandardOperation::BTreeMapIsEmpty)
                }
                "clear" if call.signature.inputs().len() == 1 => {
                    Some(StandardOperation::BTreeMapClear)
                }
                "contains_key" if valid_lookup() => Some(StandardOperation::BTreeMapContainsKey),
                "get" if valid_lookup() => Some(StandardOperation::BTreeMapGet),
                "get_mut" if valid_lookup() => Some(StandardOperation::BTreeMapGetMut),
                "insert" if call.signature.inputs().len() == 3 => {
                    Some(StandardOperation::BTreeMapInsert)
                }
                "remove" if valid_lookup() => Some(StandardOperation::BTreeMapRemove),
                "iter" if is_shared_global() => Some(StandardOperation::BTreeMapIter),
                "keys" if is_shared_global() => Some(StandardOperation::BTreeMapKeys),
                "values" if is_shared_global() => Some(StandardOperation::BTreeMapValues),
                _ => None,
            };
        }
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
        return None;
    }

    (call.result_owner == Some(RepresentationCandidate::BTreeMap)
        && call.signature.inputs().is_empty()
        && ((call.standard_impl() == Some(RepresentationCandidate::BTreeMap) && name == "new")
            || (call.has_trait_diag("Default") && name == "default"))
        && btree_map_key_ty(tcx, call.result_ty).is_some_and(|k| is_native_map_key_ty(tcx, k)))
    .then_some(StandardOperation::BTreeMapNew)
}

fn rc_global_payload<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::Adt(_, args) = ty.kind() else {
        return None;
    };
    if allocator_matches_global(tcx, args, 1) != Some(true) {
        return None;
    }
    let payload = args.types().next()?;
    (payload.is_sized(tcx, typing_env()) || matches!(payload.kind(), ty::Slice(_) | ty::Str))
        .then_some(payload)
}

fn rc_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    let lang = tcx.lang_items();
    let is_rc_or_arc = |c: Option<RepresentationCandidate>| {
        matches!(
            c,
            Some(RepresentationCandidate::Rc | RepresentationCandidate::Arc)
        )
    };
    let in_alloc_krate = |cand: RepresentationCandidate| -> bool {
        let diag = match cand {
            RepresentationCandidate::Rc => "Rc",
            RepresentationCandidate::Arc => "Arc",
            _ => return false,
        };
        tcx.get_diagnostic_item(Symbol::intern(diag))
            .is_some_and(|did| did.krate == call.definition.krate)
    };

    if is_rc_or_arc(call.receiver) {
        let cand = call.receiver?;
        if !in_alloc_krate(cand) {
            return None;
        }
        let recv_ty = call.receiver_ty?;
        let payload = rc_global_payload(tcx, recv_ty)?;
        let inputs = call.signature.inputs();
        if inputs.len() != 1 {
            return None;
        }
        if lang.drop_trait() == call.trait_id() && name == "drop" {
            return Some(StandardOperation::RcDrop);
        }
        if matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty) {
            if call.has_trait_diag("Clone") && name == "clone" && call.signature.output() == recv_ty
            {
                return Some(StandardOperation::RcClone);
            }
            if matches!(
                call.signature.output().kind(),
                ty::Ref(_, out, Mutability::Not) if out == payload
            ) && ((lang.deref_trait() == call.trait_id() && name == "deref")
                || (call.has_trait_diag("AsRef") && name == "as_ref")
                || (call.has_trait_diag("Borrow") && name == "borrow"))
            {
                return Some(StandardOperation::RcDeref);
            }
        }
        return None;
    }

    if is_rc_or_arc(call.result_owner) {
        let cand = call.result_owner?;
        if !in_alloc_krate(cand) {
            return None;
        }
        let payload = rc_global_payload(tcx, call.result_ty)?;
        let [arg] = call.signature.inputs() else {
            return None;
        };
        if call.standard_impl() == Some(cand) {
            if name == "new" && payload.is_sized(tcx, typing_env()) && *arg == payload {
                return Some(StandardOperation::RcNew);
            }
            if name == "copy_from_slice" {
                if let (ty::Slice(elem), ty::Ref(_, inner, Mutability::Not)) =
                    (payload.kind(), arg.kind())
                {
                    if matches!(inner.kind(), ty::Slice(src_elem) if src_elem == elem) {
                        return Some(StandardOperation::RcFromSliceCopy);
                    }
                }
            }
            return None;
        }
        if call.has_trait_diag("From") && name == "from" {
            if let ty::Slice(elem) = payload.kind() {
                if let ty::Adt(arg_def, arg_args) = arg.kind() {
                    if tcx.get_diagnostic_name(arg_def.did()) == Some(sym::Vec)
                        && allocator_matches_global(tcx, arg_args, 1) == Some(true)
                        && arg_args.types().next() == Some(elem)
                    {
                        return Some(StandardOperation::RcFromVec);
                    }
                }
            }
            if let ty::Adt(arg_def, arg_args) = arg.kind() {
                if lang.owned_box() == Some(arg_def.did())
                    && allocator_matches_global(tcx, arg_args, 1) == Some(true)
                    && arg_args.types().next() == Some(payload)
                {
                    return Some(StandardOperation::RcFromBox);
                }
            }
            if payload.is_str() {
                if is_shared_str_ref(*arg) {
                    return Some(StandardOperation::RcFromStr);
                }
                if let ty::Adt(arg_def, _) = arg.kind() {
                    if lang.string() == Some(arg_def.did()) {
                        return Some(StandardOperation::RcFromString);
                    }
                }
            }
        }
    }
    None
}

fn refcell_sized_payload<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::Adt(_, args) = ty.kind() else {
        return None;
    };
    let payload = args.types().next()?;
    payload.is_sized(tcx, typing_env()).then_some(payload)
}

fn refcell_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    let refcell_did = tcx.get_diagnostic_item(Symbol::intern("RefCell"))?;
    if call.definition.krate != refcell_did.krate {
        return None;
    }
    let lang = tcx.lang_items();
    let inputs = call.signature.inputs();

    if call.receiver == Some(RepresentationCandidate::RefCell) {
        let recv_ty = call.receiver_ty?;
        let payload = refcell_sized_payload(tcx, recv_ty)?;
        if call.standard_impl() != Some(RepresentationCandidate::RefCell) {
            return None;
        }
        return match name {
            "borrow"
                if inputs.len() == 1
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
                    && call.result_owner == Some(RepresentationCandidate::RefCellRef)
                    && refcell_sized_payload(tcx, call.result_ty) == Some(payload) =>
            {
                Some(StandardOperation::RefCellBorrow)
            }
            "borrow_mut"
                if inputs.len() == 1
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
                    && call.result_owner == Some(RepresentationCandidate::RefCellRefMut)
                    && refcell_sized_payload(tcx, call.result_ty) == Some(payload) =>
            {
                Some(StandardOperation::RefCellBorrowMut)
            }
            "into_inner"
                if inputs.len() == 1
                    && inputs[0] == recv_ty
                    && call.signature.output() == payload =>
            {
                Some(StandardOperation::RefCellIntoInner)
            }
            "get_mut"
                if inputs.len() == 1
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Mut) if inner == recv_ty)
                    && matches!(call.signature.output().kind(), ty::Ref(_, out, Mutability::Mut) if out == payload) =>
            {
                Some(StandardOperation::RefCellGetMut)
            }
            "replace"
                if inputs.len() == 2
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
                    && inputs[1] == payload
                    && call.signature.output() == payload =>
            {
                Some(StandardOperation::RefCellReplace)
            }
            _ => None,
        };
    }

    if call.receiver == Some(RepresentationCandidate::RefCellRef) {
        let recv_ty = call.receiver_ty?;
        let payload = refcell_sized_payload(tcx, recv_ty)?;
        if lang.deref_trait() == call.trait_id()
            && name == "deref"
            && inputs.len() == 1
            && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
            && matches!(call.signature.output().kind(), ty::Ref(_, out, Mutability::Not) if out == payload)
        {
            return Some(StandardOperation::RefCellRefDeref);
        }
        return None;
    }

    if call.receiver == Some(RepresentationCandidate::RefCellRefMut) {
        let recv_ty = call.receiver_ty?;
        let payload = refcell_sized_payload(tcx, recv_ty)?;
        if inputs.len() != 1 {
            return None;
        }
        if lang.deref_trait() == call.trait_id()
            && name == "deref"
            && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
            && matches!(call.signature.output().kind(), ty::Ref(_, out, Mutability::Not) if out == payload)
        {
            return Some(StandardOperation::RefCellRefMutDeref);
        }
        if lang.deref_mut_trait() == call.trait_id()
            && name == "deref_mut"
            && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Mut) if inner == recv_ty)
            && matches!(call.signature.output().kind(), ty::Ref(_, out, Mutability::Mut) if out == payload)
        {
            return Some(StandardOperation::RefCellRefMutDerefMut);
        }
        return None;
    }

    if call.result_owner == Some(RepresentationCandidate::RefCell)
        && call.standard_impl() == Some(RepresentationCandidate::RefCell)
        && name == "new"
    {
        let payload = refcell_sized_payload(tcx, call.result_ty)?;
        if matches!(inputs, [arg] if *arg == payload) {
            return Some(StandardOperation::RefCellNew);
        }
    }
    None
}

fn lock_result_ok_ty<'tcx>(
    tcx: TyCtxt<'tcx>,
    ret_ty: Ty<'tcx>,
    expected_err_name: &str,
) -> Option<Ty<'tcx>> {
    let ty::Adt(res_def, res_args) = ret_ty.kind() else {
        return None;
    };
    if !matches!(
        classify_known_type(tcx, res_def.did()),
        Some(KnownType::Result)
    ) {
        return None;
    }
    let mut tys = res_args.types();
    let ok_ty = tys.next()?;
    let err_ty = tys.next()?;
    let ty::Adt(err_def, _) = err_ty.kind() else {
        return None;
    };
    let err_krate = tcx.crate_name(err_def.did().krate);
    if !matches!(err_krate.as_str(), "mires_std" | "std")
        || tcx.item_name(err_def.did()).as_str() != expected_err_name
    {
        return None;
    }
    Some(ok_ty)
}

fn mutex_rwlock_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    if !matches!(
        tcx.crate_name(call.definition.krate).as_str(),
        "mires_std" | "std"
    ) {
        return None;
    }
    let lang = tcx.lang_items();
    let inputs = call.signature.inputs();
    let output = call.signature.output();

    if call.receiver == Some(RepresentationCandidate::Mutex) {
        let recv_ty = call.receiver_ty?;
        let payload = refcell_sized_payload(tcx, recv_ty)?;
        if call.standard_impl() != Some(RepresentationCandidate::Mutex) {
            return None;
        }
        return match name {
            "lock"
                if inputs.len() == 1
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
                    && lock_result_ok_ty(tcx, output, "PoisonError").is_some_and(|ok| {
                        standard_owner(tcx, ok) == Some(RepresentationCandidate::MutexGuard)
                            && refcell_sized_payload(tcx, ok) == Some(payload)
                    }) =>
            {
                Some(StandardOperation::MutexLock)
            }
            "try_lock"
                if inputs.len() == 1
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
                    && lock_result_ok_ty(tcx, output, "TryLockError").is_some_and(|ok| {
                        standard_owner(tcx, ok) == Some(RepresentationCandidate::MutexGuard)
                            && refcell_sized_payload(tcx, ok) == Some(payload)
                    }) =>
            {
                Some(StandardOperation::MutexTryLock)
            }
            "into_inner"
                if inputs.len() == 1
                    && inputs[0] == recv_ty
                    && lock_result_ok_ty(tcx, output, "PoisonError") == Some(payload) =>
            {
                Some(StandardOperation::MutexIntoInner)
            }
            "get_mut"
                if inputs.len() == 1
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Mut) if inner == recv_ty)
                    && lock_result_ok_ty(tcx, output, "PoisonError").is_some_and(|ok| {
                        matches!(ok.kind(), ty::Ref(_, out, Mutability::Mut) if out == payload)
                    }) =>
            {
                Some(StandardOperation::MutexGetMut)
            }
            "is_poisoned"
                if inputs.len() == 1
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
                    && output.is_bool() =>
            {
                Some(StandardOperation::MutexIsPoisoned)
            }
            "clear_poison"
                if inputs.len() == 1
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
                    && output.is_unit() =>
            {
                Some(StandardOperation::MutexClearPoison)
            }
            _ => None,
        };
    }

    if call.receiver == Some(RepresentationCandidate::MutexGuard) {
        let recv_ty = call.receiver_ty?;
        let payload = refcell_sized_payload(tcx, recv_ty)?;
        if inputs.len() != 1 {
            return None;
        }
        if lang.deref_trait() == call.trait_id()
            && name == "deref"
            && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
            && matches!(output.kind(), ty::Ref(_, out, Mutability::Not) if out == payload)
        {
            return Some(StandardOperation::MutexGuardDeref);
        }
        if lang.deref_mut_trait() == call.trait_id()
            && name == "deref_mut"
            && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Mut) if inner == recv_ty)
            && matches!(output.kind(), ty::Ref(_, out, Mutability::Mut) if out == payload)
        {
            return Some(StandardOperation::MutexGuardDerefMut);
        }
        return None;
    }

    if call.receiver == Some(RepresentationCandidate::RwLock) {
        let recv_ty = call.receiver_ty?;
        let payload = refcell_sized_payload(tcx, recv_ty)?;
        if call.standard_impl() != Some(RepresentationCandidate::RwLock) {
            return None;
        }
        return match name {
            "read"
                if inputs.len() == 1
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
                    && lock_result_ok_ty(tcx, output, "PoisonError").is_some_and(|ok| {
                        standard_owner(tcx, ok) == Some(RepresentationCandidate::RwLockReadGuard)
                            && refcell_sized_payload(tcx, ok) == Some(payload)
                    }) =>
            {
                Some(StandardOperation::RwLockRead)
            }
            "try_read"
                if inputs.len() == 1
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
                    && lock_result_ok_ty(tcx, output, "TryLockError").is_some_and(|ok| {
                        standard_owner(tcx, ok) == Some(RepresentationCandidate::RwLockReadGuard)
                            && refcell_sized_payload(tcx, ok) == Some(payload)
                    }) =>
            {
                Some(StandardOperation::RwLockTryRead)
            }
            "write"
                if inputs.len() == 1
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
                    && lock_result_ok_ty(tcx, output, "PoisonError").is_some_and(|ok| {
                        standard_owner(tcx, ok) == Some(RepresentationCandidate::RwLockWriteGuard)
                            && refcell_sized_payload(tcx, ok) == Some(payload)
                    }) =>
            {
                Some(StandardOperation::RwLockWrite)
            }
            "try_write"
                if inputs.len() == 1
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
                    && lock_result_ok_ty(tcx, output, "TryLockError").is_some_and(|ok| {
                        standard_owner(tcx, ok) == Some(RepresentationCandidate::RwLockWriteGuard)
                            && refcell_sized_payload(tcx, ok) == Some(payload)
                    }) =>
            {
                Some(StandardOperation::RwLockTryWrite)
            }
            "into_inner"
                if inputs.len() == 1
                    && inputs[0] == recv_ty
                    && lock_result_ok_ty(tcx, output, "PoisonError") == Some(payload) =>
            {
                Some(StandardOperation::RwLockIntoInner)
            }
            "get_mut"
                if inputs.len() == 1
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Mut) if inner == recv_ty)
                    && lock_result_ok_ty(tcx, output, "PoisonError").is_some_and(|ok| {
                        matches!(ok.kind(), ty::Ref(_, out, Mutability::Mut) if out == payload)
                    }) =>
            {
                Some(StandardOperation::RwLockGetMut)
            }
            "is_poisoned"
                if inputs.len() == 1
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
                    && output.is_bool() =>
            {
                Some(StandardOperation::RwLockIsPoisoned)
            }
            "clear_poison"
                if inputs.len() == 1
                    && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
                    && output.is_unit() =>
            {
                Some(StandardOperation::RwLockClearPoison)
            }
            _ => None,
        };
    }

    if call.receiver == Some(RepresentationCandidate::RwLockReadGuard) {
        let recv_ty = call.receiver_ty?;
        let payload = refcell_sized_payload(tcx, recv_ty)?;
        if lang.deref_trait() == call.trait_id()
            && name == "deref"
            && inputs.len() == 1
            && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
            && matches!(output.kind(), ty::Ref(_, out, Mutability::Not) if out == payload)
        {
            return Some(StandardOperation::RwLockReadGuardDeref);
        }
        return None;
    }

    if call.receiver == Some(RepresentationCandidate::RwLockWriteGuard) {
        let recv_ty = call.receiver_ty?;
        let payload = refcell_sized_payload(tcx, recv_ty)?;
        if inputs.len() != 1 {
            return None;
        }
        if lang.deref_trait() == call.trait_id()
            && name == "deref"
            && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
            && matches!(output.kind(), ty::Ref(_, out, Mutability::Not) if out == payload)
        {
            return Some(StandardOperation::RwLockWriteGuardDeref);
        }
        if lang.deref_mut_trait() == call.trait_id()
            && name == "deref_mut"
            && matches!(inputs[0].kind(), ty::Ref(_, inner, Mutability::Mut) if inner == recv_ty)
            && matches!(output.kind(), ty::Ref(_, out, Mutability::Mut) if out == payload)
        {
            return Some(StandardOperation::RwLockWriteGuardDerefMut);
        }
        return None;
    }

    if call.result_owner == Some(RepresentationCandidate::Mutex)
        && call.standard_impl() == Some(RepresentationCandidate::Mutex)
        && name == "new"
    {
        let payload = refcell_sized_payload(tcx, call.result_ty)?;
        if matches!(inputs, [arg] if *arg == payload) {
            return Some(StandardOperation::MutexNew);
        }
    }

    if call.result_owner == Some(RepresentationCandidate::RwLock)
        && call.standard_impl() == Some(RepresentationCandidate::RwLock)
        && name == "new"
    {
        let payload = refcell_sized_payload(tcx, call.result_ty)?;
        if matches!(inputs, [arg] if *arg == payload) {
            return Some(StandardOperation::RwLockNew);
        }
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
fn btree_map_iter_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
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

/// The `str` call-site identity of a resolved method instance (`StandardOperation::is_str`), for
/// the link step's `js-str=bytes` lowering (`mires-link/src/lower/bstr.rs`).
///
/// Identity is the rustc definition, never a name alone: an inherent method of `impl str`, or
/// the `Index`/`PartialEq`/`Ord` impl whose self type is `str`, with the exact argument types the
/// lowering spells (a `&str` receiver; a `&str` or `char` pattern; a `usize` range of the four
/// `core::ops` shapes). Anything else, a user method of the same name included, is untagged.
/// One method of `impl [u8]` joins them, `is_ascii` (`&[u8] -> bool`), which `str::is_ascii` is
/// written with: an inherent impl of a primitive type is one only `core` can write.
fn byte_slice_op<'tcx>(
    tcx: TyCtxt<'tcx>,
    definition: DefId,
    arguments: ty::GenericArgs<'tcx>,
) -> Option<StandardOperation> {
    let byte_slice = |ty: Ty<'tcx>| {
        matches!(
            ty.kind(),
            ty::Slice(element) if matches!(element.kind(), ty::Uint(ty::UintTy::U8))
        )
    };
    let byte_slice_ref = |ty: Ty<'tcx>| {
        matches!(
            ty.kind(),
            ty::Ref(_, pointee, Mutability::Not) if byte_slice(pointee)
        )
    };
    let byte_slice_ref_ref = |ty: Ty<'tcx>| {
        matches!(
            ty.kind(),
            ty::Ref(_, pointee, Mutability::Not) if byte_slice_ref(pointee)
        )
    };
    let byte_array_ref = |ty: Ty<'tcx>| {
        matches!(
            ty.kind(),
            ty::Ref(_, pointee, Mutability::Not)
                if matches!(
                    pointee.kind(),
                    ty::Array(element, _) if matches!(element.kind(), ty::Uint(ty::UintTy::U8))
                )
        )
    };
    let byte_ref = |ty: Ty<'tcx>| {
        matches!(
            ty.kind(),
            ty::Ref(_, pointee, Mutability::Not)
                if matches!(pointee.kind(), ty::Uint(ty::UintTy::U8))
        )
    };
    let lang = tcx.lang_items();
    if tcx.crate_name(definition.krate).as_str() == "core"
        && tcx
            .opt_item_name(definition)
            .is_some_and(|s| s.as_str() == "memchr")
        && tcx.opt_parent(definition).is_some_and(|p| {
            tcx.opt_item_name(p).is_some_and(|s| s.as_str() == "memchr")
                && tcx
                    .opt_parent(p)
                    .and_then(|gp| tcx.opt_item_name(gp))
                    .is_some_and(|s| s.as_str() == "slice")
        })
    {
        let signature = tcx
            .fn_sig(definition)
            .instantiate(tcx, arguments)
            .skip_binder();
        let is_option_usize = matches!(
            signature.output().kind(),
            ty::Adt(def, out_args)
                if lang.option_type() == Some(def.did())
                    && out_args
                        .types()
                        .next()
                        .is_some_and(|t| matches!(t.kind(), ty::Uint(ty::UintTy::Usize)))
        );
        if is_option_usize
            && matches!(
                signature.inputs(),
                [needle, haystack]
                    if matches!(needle.kind(), ty::Uint(ty::UintTy::U8))
                        && byte_slice_ref(*haystack)
            )
        {
            return Some(StandardOperation::SliceContainsU8);
        }
    }
    let associated = tcx.opt_associated_item(definition)?;
    let trait_id = match associated.container {
        ty::AssocContainer::InherentImpl => None,
        ty::AssocContainer::TraitImpl(Ok(trait_item)) => Some(tcx.parent(trait_item)),
        _ => return None,
    };
    let owner = tcx.normalize_erasing_regions(
        typing_env(),
        tcx.type_of(tcx.parent(definition))
            .instantiate(tcx, arguments),
    );
    let signature = tcx
        .fn_sig(definition)
        .instantiate(tcx, arguments)
        .skip_binder();
    let symbol = associated.name();
    let name = symbol.as_str();
    if trait_id.is_some_and(|tid| {
        tcx.crate_name(tid.krate).as_str() == "core"
            && tcx.item_name(tid).as_str() == "SliceContains"
    }) && matches!(owner.kind(), ty::Uint(ty::UintTy::U8))
        && name == "slice_contains"
        && signature.output().is_bool()
        && matches!(
            signature.inputs(),
            [needle, haystack] if byte_ref(*needle) && byte_slice_ref(*haystack)
        )
    {
        return Some(StandardOperation::SliceContainsU8);
    }
    if trait_id.is_some()
        && lang.get(LangItem::PartialEq) == trait_id
        && name == "eq"
        && signature.output().is_bool()
        && tcx.crate_name(definition.krate).as_str() == "core"
    {
        let is_slice_side = |ty: Ty<'tcx>| byte_slice_ref(ty) || byte_slice_ref_ref(ty);
        if matches!(
            signature.inputs(),
            [a, b]
                if (is_slice_side(*a) && byte_array_ref(*b))
                    || (byte_array_ref(*a) && is_slice_side(*b))
        ) {
            return Some(StandardOperation::SliceStartsWithU8);
        }
    }
    if byte_slice(owner) {
        if trait_id.is_some() || !signature.output().is_bool() {
            return None;
        }
        return match (name, signature.inputs()) {
            ("is_ascii", [receiver]) if byte_slice_ref(*receiver) => {
                Some(StandardOperation::SliceIsAscii)
            }
            ("contains", [receiver, needle]) if byte_slice_ref(*receiver) && byte_ref(*needle) => {
                Some(StandardOperation::SliceContainsU8)
            }
            ("starts_with", [receiver, needle])
                if byte_slice_ref(*receiver) && byte_slice_ref(*needle) =>
            {
                Some(StandardOperation::SliceStartsWithU8)
            }
            ("ends_with", [receiver, needle])
                if byte_slice_ref(*receiver) && byte_slice_ref(*needle) =>
            {
                Some(StandardOperation::SliceEndsWithU8)
            }
            _ => None,
        };
    }
    None
}

pub(crate) fn str_op<'tcx>(
    tcx: TyCtxt<'tcx>,
    definition: DefId,
    arguments: ty::GenericArgs<'tcx>,
) -> Option<StandardOperation> {
    if let Some(diag) = tcx.get_diagnostic_name(definition) {
        match diag.as_str() {
            "mires_str_byte_at" => return Some(StandardOperation::StrByteAt),
            "mires_str_slice_unchecked" => return Some(StandardOperation::StrSliceUnchecked),
            _ => {}
        }
    }
    if let Some(op) = byte_slice_op(tcx, definition, arguments) {
        return Some(op);
    }
    let associated = tcx.opt_associated_item(definition)?;
    let trait_id = match associated.container {
        ty::AssocContainer::InherentImpl => None,
        ty::AssocContainer::TraitImpl(Ok(trait_item)) => Some(tcx.parent(trait_item)),
        _ => return None,
    };
    let owner = tcx.normalize_erasing_regions(
        typing_env(),
        tcx.type_of(tcx.parent(definition))
            .instantiate(tcx, arguments),
    );
    if !owner.is_str() {
        return None;
    }
    let signature = tcx
        .fn_sig(definition)
        .instantiate(tcx, arguments)
        .skip_binder();
    let symbol = associated.name();
    let name = symbol.as_str();
    let [receiver, rest @ ..] = signature.inputs() else {
        return None;
    };
    if !is_shared_str_ref(*receiver) {
        return None;
    }
    let lang = tcx.lang_items();
    match (trait_id, name, rest) {
        (None, "len", []) => Some(StandardOperation::StrLen),
        (None, "is_char_boundary", [index])
            if matches!(index.kind(), ty::Uint(ty::UintTy::Usize)) =>
        {
            Some(StandardOperation::StrIsCharBoundary)
        }
        (None, "trim", []) => Some(StandardOperation::StrTrim),
        (None, "trim_start", []) => Some(StandardOperation::StrTrimStart),
        (None, "trim_end", []) => Some(StandardOperation::StrTrimEnd),
        (None, "trim_ascii", []) if is_shared_str_ref(signature.output()) => {
            Some(StandardOperation::StrTrimAscii)
        }
        (None, "trim_ascii_start", []) if is_shared_str_ref(signature.output()) => {
            Some(StandardOperation::StrTrimAsciiStart)
        }
        (None, "trim_ascii_end", []) if is_shared_str_ref(signature.output()) => {
            Some(StandardOperation::StrTrimAsciiEnd)
        }
        (None, "eq_ignore_ascii_case", [other])
            if is_shared_str_ref(*other) && signature.output().is_bool() =>
        {
            Some(StandardOperation::StrEqIgnoreAsciiCase)
        }
        (None, "chars", []) if is_str_chars_ty(tcx, signature.output()) => {
            Some(StandardOperation::StrChars)
        }
        (None, "replace", [pattern, to])
            if (is_shared_str_ref(*pattern) || matches!(pattern.kind(), ty::Char))
                && is_shared_str_ref(*to)
                && lang.string().is_some_and(
                    |s| matches!(signature.output().kind(), ty::Adt(def, _) if def.did() == s),
                ) =>
        {
            Some(StandardOperation::StrReplace)
        }
        (None, "replacen", [pattern, to, count])
            if (is_shared_str_ref(*pattern) || matches!(pattern.kind(), ty::Char))
                && is_shared_str_ref(*to)
                && matches!(count.kind(), ty::Uint(ty::UintTy::Usize))
                && lang.string().is_some_and(
                    |s| matches!(signature.output().kind(), ty::Adt(def, _) if def.did() == s),
                ) =>
        {
            Some(StandardOperation::StrReplacen)
        }
        (None, "split_once", [pattern])
            if is_shared_str_ref(*pattern) || matches!(pattern.kind(), ty::Char) =>
        {
            Some(StandardOperation::StrSplitOnce)
        }
        (None, "rsplit_once", [pattern])
            if is_shared_str_ref(*pattern) || matches!(pattern.kind(), ty::Char) =>
        {
            Some(StandardOperation::StrRsplitOnce)
        }
        (None, "is_ascii", []) => Some(StandardOperation::StrIsAscii),
        (
            None,
            "starts_with" | "ends_with" | "find" | "rfind" | "contains" | "strip_prefix"
            | "strip_suffix",
            [pattern],
        ) if is_shared_str_ref(*pattern) || matches!(pattern.kind(), ty::Char) => {
            Some(match name {
                "starts_with" => StandardOperation::StrStartsWith,
                "ends_with" => StandardOperation::StrEndsWith,
                "find" => StandardOperation::StrFind,
                "rfind" => StandardOperation::StrRFind,
                "contains" => StandardOperation::StrContains,
                "strip_prefix" => StandardOperation::StrStripPrefix,
                _ => StandardOperation::StrStripSuffix,
            })
        }
        (None, "get", [index]) if is_usize_range_index(tcx, *index) => {
            Some(StandardOperation::StrGet)
        }
        (Some(trait_id), "index", [index])
            if lang.index_trait() == Some(trait_id) && is_usize_range_index(tcx, *index) =>
        {
            Some(StandardOperation::StrIndex)
        }
        (Some(trait_id), "eq", [other])
            if lang.get(LangItem::PartialEq) == Some(trait_id) && is_shared_str_ref(*other) =>
        {
            Some(StandardOperation::StrEq)
        }
        (Some(trait_id), "cmp", [other])
            if tcx.get_diagnostic_name(trait_id) == Some(sym::Ord) && is_shared_str_ref(*other) =>
        {
            Some(StandardOperation::StrCmp)
        }
        (Some(trait_id), "partial_cmp", [other])
            if lang.partial_ord_trait() == Some(trait_id) && is_shared_str_ref(*other) =>
        {
            Some(StandardOperation::StrPartialCmp)
        }
        _ => None,
    }
}

/// Whether `index` is one of the four `core::ops` range shapes over `usize` (`Range<usize>`,
/// `RangeFrom<usize>`, `RangeTo<usize>`, or `RangeFull`).
fn is_usize_range_index<'tcx>(tcx: TyCtxt<'tcx>, index: Ty<'tcx>) -> bool {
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PrimitiveDisplay {
    Integer,
    Bool,
    Char,
}

fn shared_primitive_display<'tcx>(inputs: &[Ty<'tcx>]) -> Option<PrimitiveDisplay> {
    let [input] = inputs else {
        return None;
    };
    let ty::Ref(_, pointee, Mutability::Not) = input.kind() else {
        return None;
    };
    match pointee.kind() {
        ty::Int(_) | ty::Uint(_) => Some(PrimitiveDisplay::Integer),
        ty::Bool => Some(PrimitiveDisplay::Bool),
        ty::Char => Some(PrimitiveDisplay::Char),
        _ => None,
    }
}

fn format_to_string_operation<'tcx>(
    tcx: TyCtxt<'tcx>,
    definition: DefId,
    arguments: ty::GenericArgs<'tcx>,
) -> Option<StandardOperation> {
    if !tcx
        .opt_item_name(definition)
        .is_some_and(|name| name.as_str() == "format")
        || tcx.crate_name(definition.krate).as_str() != "alloc"
    {
        return None;
    }
    let signature = tcx
        .fn_sig(definition)
        .instantiate(tcx, arguments)
        .skip_binder();
    let [input] = signature.inputs() else {
        return None;
    };
    let ty::Adt(result, _) = signature.output().kind() else {
        return None;
    };
    let ty::Adt(arguments_ty, _) = input.kind() else {
        return None;
    };
    (tcx.lang_items().string() == Some(result.did())
        && tcx.is_lang_item(arguments_ty.did(), LangItem::FormatArguments))
    .then_some(StandardOperation::FormatArgsToString)
}

fn format_args_item_operation<'tcx>(
    tcx: TyCtxt<'tcx>,
    definition: DefId,
    arguments: ty::GenericArgs<'tcx>,
) -> Option<StandardOperation> {
    let name_sym = tcx.opt_item_name(definition)?;
    let name = name_sym.as_str();
    if name == "new"
        && tcx
            .opt_parent(definition)
            .and_then(|parent| tcx.get_diagnostic_name(parent))
            .is_some_and(|diag| diag.as_str() == "FmtArgumentsNew")
    {
        return Some(StandardOperation::FormatArgsNew);
    }
    if name != "new_display" && name != "new_lower_hex" && name != "new_upper_hex" {
        return None;
    }
    let signature = tcx
        .fn_sig(definition)
        .instantiate(tcx, arguments)
        .skip_binder();
    let is_format_argument = matches!(
        signature.output().kind(),
        ty::Adt(result, _)
            if tcx.is_lang_item(result.did(), LangItem::FormatArgument)
    );
    if !is_format_argument {
        return None;
    }
    let [input] = signature.inputs() else {
        return None;
    };
    match name {
        "new_display" => {
            proven_display_ty(tcx, *input).then_some(StandardOperation::FormatArgumentNewDisplay)
        }
        "new_lower_hex" => {
            proven_int_ty(*input).then_some(StandardOperation::FormatArgumentNewLowerHex)
        }
        "new_upper_hex" => {
            proven_int_ty(*input).then_some(StandardOperation::FormatArgumentNewUpperHex)
        }
        _ => None,
    }
}

fn proven_display_ty<'tcx>(tcx: TyCtxt<'tcx>, mut ty: Ty<'tcx>) -> bool {
    while let ty::Ref(_, pointee, _) = ty.kind() {
        ty = pointee;
    }
    match ty.kind() {
        ty::Str | ty::Char | ty::Bool | ty::Int(_) | ty::Uint(_) => true,
        ty::Float(ty::FloatTy::F32 | ty::FloatTy::F64) => true,
        ty::Adt(definition, _) => tcx.lang_items().string() == Some(definition.did()),
        _ => false,
    }
}

fn proven_int_ty<'tcx>(mut ty: Ty<'tcx>) -> bool {
    while let ty::Ref(_, pointee, _) = ty.kind() {
        ty = pointee;
    }
    matches!(ty.kind(), ty::Int(_) | ty::Uint(_))
}

fn is_trivial_clone_primitive_ty(ty: Ty<'_>) -> bool {
    matches!(
        ty.kind(),
        ty::Bool | ty::Char | ty::Int(_) | ty::Uint(_) | ty::Float(_)
    )
}

fn vec_elem_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<Ty<'tcx>> {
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

fn is_shared_str_ref(ty: Ty<'_>) -> bool {
    matches!(
        ty.kind(),
        ty::Ref(_, pointee, Mutability::Not) if pointee.is_str()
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

/// Canonical nominal ADT identity recognized across MIR inline suppression, representation-
/// candidate planning, structural-eq/hash analysis, and JS↔Rust boundary classification.
///
/// Single source of truth for lang-item, diagnostic-item, and crate/module/item path matching.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum KnownType {
    Box,
    String,
    Vec,
    Option,
    Result,
    StdHashMap,
    StdHashSet,
    StdRandomState,
    BTreeMap,
    BTreeSet,
    Rc,
    Arc,
    RefCell,
    RefCellRef,
    RefCellRefMut,
    Mutex,
    MutexGuard,
    RwLock,
    RwLockReadGuard,
    RwLockWriteGuard,
    MiresJs(BoundaryKind),
}

/// Pure crate/module/item path classifier for standard hash collection ADTs.
///
/// Only queries crate/item/parent metadata (never `lang_items` or `def_path_str`), so it is
/// safe and cheap inside `codegen_fn_attrs` query providers.
pub(crate) fn classify_known_path(tcx: TyCtxt<'_>, did: DefId) -> Option<KnownType> {
    let crate_sym = tcx.crate_name(did.krate);
    let item_sym = tcx.item_name(did);
    classify_known_path_parts(tcx, did, crate_sym.as_str(), item_sym.as_str())
}

fn classify_known_path_parts(
    tcx: TyCtxt<'_>,
    did: DefId,
    crate_name: &str,
    item_name: &str,
) -> Option<KnownType> {
    if !matches!(crate_name, "core" | "alloc" | "mires_std" | "std") {
        return None;
    }
    let parent = tcx.opt_parent(did);
    let mod_sym = parent.and_then(|p| tcx.opt_item_name(p));
    let mod_name = mod_sym.as_ref().map(Symbol::as_str);

    match (crate_name, mod_name, item_name) {
        ("mires_std" | "std", Some("hash_map" | "map"), "HashMap") => Some(KnownType::StdHashMap),
        ("mires_std" | "std", Some("hash_set" | "set"), "HashSet") => Some(KnownType::StdHashSet),
        ("mires_std" | "std", Some("hash_map" | "random"), "RandomState") => {
            Some(KnownType::StdRandomState)
        }
        ("alloc", Some("map"), "BTreeMap")
            if parent
                .and_then(|p| tcx.opt_parent(p))
                .and_then(|gp| tcx.opt_item_name(gp))
                .is_some_and(|s| s.as_str() == "btree") =>
        {
            Some(KnownType::BTreeMap)
        }
        ("alloc", Some("rc"), "Rc") => Some(KnownType::Rc),
        ("alloc", Some("arc" | "sync"), "Arc") => Some(KnownType::Arc),
        ("core", Some("cell"), "RefCell") => Some(KnownType::RefCell),
        ("core", Some("cell"), "Ref") => Some(KnownType::RefCellRef),
        ("core", Some("cell"), "RefMut") => Some(KnownType::RefCellRefMut),
        ("mires_std" | "std", Some("mutex" | "sync"), "Mutex") => Some(KnownType::Mutex),
        ("mires_std" | "std", Some("mutex" | "sync"), "MutexGuard") => Some(KnownType::MutexGuard),
        ("mires_std" | "std", Some("rwlock" | "sync"), "RwLock") => Some(KnownType::RwLock),
        ("mires_std" | "std", Some("rwlock" | "sync"), "RwLockReadGuard") => {
            Some(KnownType::RwLockReadGuard)
        }
        ("mires_std" | "std", Some("rwlock" | "sync"), "RwLockWriteGuard") => {
            Some(KnownType::RwLockWriteGuard)
        }
        _ => None,
    }
}

fn classify_mires_item(item_name: &str) -> Option<BoundaryKind> {
    Some(match item_name {
        "JsValue" | "HostHandle" => BoundaryKind::HostAny,
        "JsUint8Array" => BoundaryKind::JsUint8Array,
        "JsString" => BoundaryKind::JsString,
        "JsArray" => BoundaryKind::JsArray,
        "JsObject" => BoundaryKind::JsObject,
        "HostBox" => BoundaryKind::HostBox,
        "DisposableCallback" => BoundaryKind::DisposableCallback,
        "Promise" => BoundaryKind::Promise,
        "TypedPromise" => BoundaryKind::TypedPromise,
        "JsFn" => BoundaryKind::JsFn,
        "JsCallback" => BoundaryKind::JsCallback,
        "JsMapEntries" => BoundaryKind::JsMapEntries,
        "JsBTreeMapEntries" => BoundaryKind::JsBTreeMapEntries,
        "JsSetEntries" => BoundaryKind::JsSetEntries,
        "JsBTreeSetEntries" => BoundaryKind::JsBTreeSetEntries,
        "HashMap" => BoundaryKind::HostHashMap,
        "HashSet" => BoundaryKind::HostHashSet,
        _ => return None,
    })
}

fn classify_std_path_fallback(
    tcx: TyCtxt<'_>,
    did: DefId,
    crate_name: &str,
    item_name: &str,
) -> Option<KnownType> {
    match (crate_name, item_name) {
        ("std" | "mires_std", "HashMap") => return Some(KnownType::StdHashMap),
        ("std" | "mires_std", "HashSet") => return Some(KnownType::StdHashSet),
        ("alloc" | "std" | "mires_std", "BTreeMap") => return Some(KnownType::BTreeMap),
        ("alloc" | "std" | "mires_std", "BTreeSet") => return Some(KnownType::BTreeSet),
        (_, "String" | "Vec" | "Option" | "Result" | "Box") => {}
        _ => return None,
    }
    match tcx.def_path_str(did).as_str() {
        "alloc::string::String" | "std::string::String" => Some(KnownType::String),
        "alloc::vec::Vec" | "std::vec::Vec" => Some(KnownType::Vec),
        "core::option::Option" | "std::option::Option" => Some(KnownType::Option),
        "core::result::Result" | "std::result::Result" => Some(KnownType::Result),
        "alloc::boxed::Box" | "std::boxed::Box" => Some(KnownType::Box),
        _ => None,
    }
}

/// Classifies nominal ADT definition `did` into its canonical [`KnownType`].
pub(crate) fn classify_known_type(tcx: TyCtxt<'_>, did: DefId) -> Option<KnownType> {
    let crate_sym = tcx.crate_name(did.krate);
    let crate_name = crate_sym.as_str();
    let item_sym = tcx.item_name(did);
    let item_name = item_sym.as_str();

    // 1. Canonical `mires` host handle and boundary adapter types.
    if crate_name == "mires" {
        if let Some(kind) = classify_mires_item(item_name) {
            return Some(KnownType::MiresJs(kind));
        }
    }

    // 2. Crate/module/item matches for `mires_std`/`std` hash collections.
    if let Some(known) = classify_known_path_parts(tcx, did, crate_name, item_name) {
        return Some(known);
    }

    // 3. Canonical Rust lang items and diagnostic items.
    let lang = tcx.lang_items();
    if lang.owned_box() == Some(did) {
        return Some(KnownType::Box);
    }
    if lang.string() == Some(did) {
        return Some(KnownType::String);
    }
    if lang.option_type() == Some(did) {
        return Some(KnownType::Option);
    }
    if let Some(diag) = tcx.get_diagnostic_name(did) {
        match diag.as_str() {
            "String" => return Some(KnownType::String),
            "Vec" => return Some(KnownType::Vec),
            "Option" => return Some(KnownType::Option),
            "Result" => return Some(KnownType::Result),
            "HashMap" => return Some(KnownType::StdHashMap),
            "BTreeMap" => return Some(KnownType::BTreeMap),
            "HashSet" => return Some(KnownType::StdHashSet),
            "BTreeSet" => return Some(KnownType::BTreeSet),
            "Rc" => return Some(KnownType::Rc),
            "Arc" => return Some(KnownType::Arc),
            "RefCell" => return Some(KnownType::RefCell),
            "RefCellRef" => return Some(KnownType::RefCellRef),
            "RefCellRefMut" => return Some(KnownType::RefCellRefMut),
            _ => {}
        }
    }

    // 4. `core`/`alloc`/`std`/`mires_std` path fallbacks when diagnostic items are absent.
    if matches!(crate_name, "core" | "alloc" | "std" | "mires_std") {
        return classify_std_path_fallback(tcx, did, crate_name, item_name);
    }

    // 5. Re-exported `mires` path suffix fallback (only invoke `def_path_str` on matching leaf).
    if classify_mires_item(item_name).is_some() {
        let path = tcx.def_path_str(did);
        if let Some(kind) = classify_mires_path(&path) {
            return Some(KnownType::MiresJs(kind));
        }
    }

    None
}

fn standard_owner(tcx: TyCtxt<'_>, ty: Ty<'_>) -> Option<RepresentationCandidate> {
    let ty::Adt(definition, _) = ty.kind() else {
        return None;
    };
    match classify_known_type(tcx, definition.did()) {
        Some(KnownType::String) => Some(RepresentationCandidate::String),
        Some(KnownType::Vec) => Some(RepresentationCandidate::Vec),
        Some(KnownType::BTreeMap) => Some(RepresentationCandidate::BTreeMap),
        Some(KnownType::Rc) => Some(RepresentationCandidate::Rc),
        Some(KnownType::Arc) => Some(RepresentationCandidate::Arc),
        Some(KnownType::RefCell) => Some(RepresentationCandidate::RefCell),
        Some(KnownType::RefCellRef) => Some(RepresentationCandidate::RefCellRef),
        Some(KnownType::RefCellRefMut) => Some(RepresentationCandidate::RefCellRefMut),
        Some(KnownType::Mutex) => Some(RepresentationCandidate::Mutex),
        Some(KnownType::MutexGuard) => Some(RepresentationCandidate::MutexGuard),
        Some(KnownType::RwLock) => Some(RepresentationCandidate::RwLock),
        Some(KnownType::RwLockReadGuard) => Some(RepresentationCandidate::RwLockReadGuard),
        Some(KnownType::RwLockWriteGuard) => Some(RepresentationCandidate::RwLockWriteGuard),
        _ => None,
    }
}

/// Canonical JS↔Rust boundary classification for nominal ADT definition `did`.
///
/// Shared by both JIR ADT-metadata encoding ([`adt_meta`]) and `.d.mts` synthesis
/// (`crate::dts`) so TypeScript declarations and link-time boundary marshaling operate from one
/// single source of truth.
pub(crate) fn classify_boundary(tcx: TyCtxt<'_>, did: DefId) -> BoundaryKind {
    match classify_known_type(tcx, did) {
        Some(KnownType::MiresJs(kind)) => return kind,
        Some(KnownType::Box) => return BoundaryKind::Box,
        Some(KnownType::String) => return BoundaryKind::String,
        Some(KnownType::Vec) => return BoundaryKind::Vec,
        Some(KnownType::Option) => return BoundaryKind::Option,
        Some(KnownType::Result) => return BoundaryKind::Result,
        Some(KnownType::StdHashMap) => return BoundaryKind::StdHashMap,
        Some(KnownType::BTreeMap) => return BoundaryKind::BTreeMap,
        Some(KnownType::StdHashSet) => return BoundaryKind::StdHashSet,
        Some(KnownType::BTreeSet) => return BoundaryKind::BTreeSet,
        Some(
            KnownType::StdRandomState
            | KnownType::Rc
            | KnownType::Arc
            | KnownType::RefCell
            | KnownType::RefCellRef
            | KnownType::RefCellRefMut
            | KnownType::Mutex
            | KnownType::MutexGuard
            | KnownType::RwLock
            | KnownType::RwLockReadGuard
            | KnownType::RwLockWriteGuard,
        )
        | None => {}
    }

    // User/framework `#[js_opaque]` / `#[js_opaque(ts = "...")]` handles: check inherent impls
    // once and only invoke `const_eval_poly` when an associated const named `__MIRES_TS_TYPE`
    // actually exists on `did`.
    if crate::naming::find_inherent_const(tcx, did, mires_marker_abi::export::OPAQUE_TS_CONST_NAME)
        .is_some_and(|item_id| crate::naming::eval_str_const_item(tcx, item_id).is_some())
    {
        return BoundaryKind::Opaque;
    }

    BoundaryKind::None
}

/// Returns a short diagnostic reason when `ty` is an unsupported std/core/alloc interior-mutability,
/// shared-ownership, synchronization, or raw-pointer type that must fail closed at a `#[js_export]`
/// value boundary instead of having its private fields walked into plain JS objects.
pub(crate) fn unsupported_export_boundary_reason<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
) -> Option<&'static str> {
    match ty.kind() {
        ty::RawPtr(..) => Some("raw pointer"),
        ty::Adt(def, _) => {
            if def.is_union() {
                return Some("union");
            }
            let did = def.did();
            if let Some(known) = classify_known_type(tcx, did) {
                return match known {
                    KnownType::Rc => Some("Rc"),
                    KnownType::Arc => Some("Arc"),
                    KnownType::RefCell => Some("RefCell"),
                    KnownType::RefCellRef => Some("Ref"),
                    KnownType::RefCellRefMut => Some("RefMut"),
                    KnownType::Mutex => Some("Mutex"),
                    KnownType::MutexGuard => Some("MutexGuard"),
                    KnownType::RwLock => Some("RwLock"),
                    KnownType::RwLockReadGuard => Some("RwLockReadGuard"),
                    KnownType::RwLockWriteGuard => Some("RwLockWriteGuard"),
                    _ => None,
                };
            }
            if tcx.lang_items().unsafe_cell_type() == Some(did) {
                return Some("UnsafeCell");
            }
            let crate_sym = tcx.crate_name(did.krate);
            if matches!(crate_sym.as_str(), "core" | "alloc" | "std" | "mires_std") {
                let item_sym = tcx.item_name(did);
                match item_sym.as_str() {
                    "Cell" => return Some("Cell"),
                    "UnsafeCell" => return Some("UnsafeCell"),
                    "SyncUnsafeCell" => return Some("SyncUnsafeCell"),
                    "NonNull" => return Some("NonNull"),
                    "Unique" => return Some("Unique"),
                    "Weak" => return Some("Weak"),
                    "OnceCell" | "LazyCell" | "OnceLock" | "LazyLock" => {
                        return Some("interior-mutability cell");
                    }
                    _ => {}
                }
            }
            None
        }
        _ => None,
    }
}

/// Cached variant of [`classify_boundary`] that runs inherent-impl / `__MIRES_TS_TYPE` evaluation
/// at most once per `DefId`.
pub(crate) fn classify_boundary_cached(
    tcx: TyCtxt<'_>,
    did: DefId,
    cache: &mut FxHashMap<DefId, BoundaryKind>,
) -> BoundaryKind {
    *cache
        .entry(did)
        .or_insert_with(|| classify_boundary(tcx, did))
}

fn classify_mires_path(path: &str) -> Option<BoundaryKind> {
    const TABLE: &[(&str, BoundaryKind)] = &[
        ("mires::host::JsValue", BoundaryKind::HostAny),
        ("mires::HostHandle", BoundaryKind::HostAny),
        (
            "mires::typed_array::JsUint8Array",
            BoundaryKind::JsUint8Array,
        ),
        ("mires::host_value::JsString", BoundaryKind::JsString),
        ("mires::host_value::JsArray", BoundaryKind::JsArray),
        ("mires::codec::JsObject", BoundaryKind::JsObject),
        ("mires::JsObject", BoundaryKind::JsObject),
        ("mires::host_box::HostBox", BoundaryKind::HostBox),
        ("mires::HostBox", BoundaryKind::HostBox),
        (
            "mires::host::DisposableCallback",
            BoundaryKind::DisposableCallback,
        ),
        (
            "mires::DisposableCallback",
            BoundaryKind::DisposableCallback,
        ),
        ("mires::promise::Promise", BoundaryKind::Promise),
        ("mires::promise::TypedPromise", BoundaryKind::TypedPromise),
        ("mires::host::JsFn", BoundaryKind::JsFn),
        ("mires::callback::JsCallback", BoundaryKind::JsCallback),
        ("mires::JsCallback", BoundaryKind::JsCallback),
        (
            "mires::map_entries::JsMapEntries",
            BoundaryKind::JsMapEntries,
        ),
        (
            "mires::map_entries::JsBTreeMapEntries",
            BoundaryKind::JsBTreeMapEntries,
        ),
        (
            "mires::map_entries::JsSetEntries",
            BoundaryKind::JsSetEntries,
        ),
        (
            "mires::map_entries::JsBTreeSetEntries",
            BoundaryKind::JsBTreeSetEntries,
        ),
        (
            "mires::collections::map::HashMap",
            BoundaryKind::HostHashMap,
        ),
        (
            "mires::collections::set::HashSet",
            BoundaryKind::HostHashSet,
        ),
    ];
    for &(suffix, kind) in TABLE {
        if path == suffix
            || path
                .strip_suffix(suffix)
                .is_some_and(|prefix| prefix.ends_with("::"))
        {
            return Some(kind);
        }
    }
    None
}

pub(crate) fn adt_meta<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    definition: ty::AdtDef<'tcx>,
    arguments: ty::GenericArgs<'tcx>,
    boundary_cache: &mut FxHashMap<DefId, BoundaryKind>,
) -> AdtMeta {
    let did = definition.did();
    let candidate = classify_representation_candidate(tcx, ty, definition, arguments);
    let abi = if definition.repr().transparent() {
        NominalAbi::Transparent
    } else if definition.repr().c() {
        NominalAbi::C
    } else {
        NominalAbi::Rust
    };
    let boundary = if is_host_boundary_ty(tcx, ty) {
        PinnedBoundary::Host
    } else {
        PinnedBoundary::None
    };
    let matches_default = match candidate {
        RepresentationCandidate::Box
        | RepresentationCandidate::Vec
        | RepresentationCandidate::Rc
        | RepresentationCandidate::Arc => allocator_matches_global(tcx, arguments, 1),
        RepresentationCandidate::BTreeMap => allocator_matches_global(tcx, arguments, 2),
        _ => None,
    };
    let allocator = allocator_identity(candidate, matches_default);
    let boundary_kind = classify_boundary_cached(tcx, did, boundary_cache);
    AdtMeta {
        candidate,
        abi,
        boundary,
        allocator,
        iterator: iterator_identity(tcx, ty),
        boundary_kind,
    }
}

fn classify_representation_candidate<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    definition: ty::AdtDef<'tcx>,
    _arguments: ty::GenericArgs<'tcx>,
) -> RepresentationCandidate {
    match classify_known_type(tcx, definition.did()) {
        Some(KnownType::Box) => return RepresentationCandidate::Box,
        Some(KnownType::String) => return RepresentationCandidate::String,
        Some(KnownType::Vec) => return RepresentationCandidate::Vec,
        Some(KnownType::BTreeMap) => return RepresentationCandidate::BTreeMap,
        Some(KnownType::Rc) => return RepresentationCandidate::Rc,
        Some(KnownType::Arc) => return RepresentationCandidate::Arc,
        Some(KnownType::RefCell) => return RepresentationCandidate::RefCell,
        Some(KnownType::RefCellRef) => return RepresentationCandidate::RefCellRef,
        Some(KnownType::RefCellRefMut) => return RepresentationCandidate::RefCellRefMut,
        Some(KnownType::Mutex) => return RepresentationCandidate::Mutex,
        Some(KnownType::MutexGuard) => return RepresentationCandidate::MutexGuard,
        Some(KnownType::RwLock) => return RepresentationCandidate::RwLock,
        Some(KnownType::RwLockReadGuard) => return RepresentationCandidate::RwLockReadGuard,
        Some(KnownType::RwLockWriteGuard) => return RepresentationCandidate::RwLockWriteGuard,
        _ => {}
    }
    if definition.is_enum() && is_structural_eq_enum(tcx, ty, definition) {
        return RepresentationCandidate::StructuralEqEnum;
    }
    RepresentationCandidate::None
}

fn impl_is_automatically_derived<'tcx>(
    tcx: TyCtxt<'tcx>,
    trait_def: DefId,
    args: &[ty::GenericArg<'tcx>],
) -> bool {
    let trait_ref = ty::TraitRef::new(tcx, trait_def, args.iter().copied());
    matches!(
        tcx.codegen_select_candidate(typing_env().as_query_input(trait_ref)),
        Ok(rustc_middle::traits::ImplSource::UserDefined(src))
            if tcx.is_automatically_derived(src.impl_def_id)
    )
}

fn has_derived_structural_eq_and_hash<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    if ty.has_non_region_param() || ty.has_infer() || ty.has_placeholders() || ty.references_error()
    {
        return false;
    }
    let Some(partial_eq_trait) = tcx.lang_items().get(LangItem::PartialEq) else {
        return false;
    };
    let Some(eq_trait) = tcx.get_diagnostic_item(sym::Eq) else {
        return false;
    };
    let Some(hash_trait) = tcx.get_diagnostic_item(sym::Hash) else {
        return false;
    };
    impl_is_automatically_derived(tcx, partial_eq_trait, &[ty.into(), ty.into()])
        && impl_is_automatically_derived(tcx, eq_trait, &[ty.into()])
        && impl_is_automatically_derived(tcx, hash_trait, &[ty.into()])
}

fn is_structural_eq_enum<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    definition: ty::AdtDef<'tcx>,
) -> bool {
    if !definition.is_enum()
        || definition.variants().len() < 2
        || definition.repr().transparent()
        || !ty.is_sized(tcx, typing_env())
    {
        return false;
    }
    if tcx
        .layout_of(typing_env().as_query_input(ty))
        .is_ok_and(|l| l.is_zst())
    {
        return false;
    }
    if !has_derived_structural_eq_and_hash(tcx, ty) {
        return false;
    }
    let mut visited = FxHashSet::default();
    visited.insert(ty);
    let ty::Adt(_, args) = ty.kind() else {
        return false;
    };
    definition.variants().iter().all(|variant| {
        variant.fields.iter().all(|field| {
            let field_ty = tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, args));
            is_pure_structural_eq_hash_ty(tcx, field_ty, &mut visited)
        })
    })
}

fn is_pure_structural_eq_hash_ty<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    visited: &mut FxHashSet<Ty<'tcx>>,
) -> bool {
    if ty.has_non_region_param() || ty.has_infer() || ty.has_placeholders() || ty.references_error()
    {
        return false;
    }
    let ty = tcx.normalize_erasing_regions(typing_env(), ty::Unnormalized::new_wip(ty));
    if !visited.insert(ty) {
        return true;
    }
    match ty.kind() {
        ty::Bool | ty::Char | ty::Int(_) | ty::Uint(_) | ty::Str | ty::Never => true,
        ty::Ref(_, pointee, Mutability::Not) => {
            is_pure_structural_eq_hash_ty(tcx, pointee, visited)
        }
        ty::Tuple(elems) => elems
            .iter()
            .all(|e| is_pure_structural_eq_hash_ty(tcx, e, visited)),
        ty::Array(elem, _) | ty::Slice(elem) => is_pure_structural_eq_hash_ty(tcx, elem, visited),
        ty::Adt(def, args) => {
            let did = def.did();
            match classify_known_type(tcx, did) {
                Some(KnownType::String) => return true,
                Some(KnownType::Box | KnownType::Option | KnownType::Vec | KnownType::BTreeSet) => {
                    return args
                        .types()
                        .next()
                        .is_some_and(|inner| is_pure_structural_eq_hash_ty(tcx, inner, visited));
                }
                Some(KnownType::Result | KnownType::BTreeMap) => {
                    let mut ts = args.types();
                    return ts
                        .next()
                        .is_some_and(|a| is_pure_structural_eq_hash_ty(tcx, a, visited))
                        && ts
                            .next()
                            .is_some_and(|b| is_pure_structural_eq_hash_ty(tcx, b, visited));
                }
                _ => {}
            }
            if def.is_union() || !has_derived_structural_eq_and_hash(tcx, ty) {
                return false;
            }
            def.variants().iter().all(|variant| {
                variant.fields.iter().all(|field| {
                    let fty = tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, args));
                    is_pure_structural_eq_hash_ty(tcx, fty, visited)
                })
            })
        }
        _ => false,
    }
}

/// Resolves an explicit custom JS discriminant property name (`#[js_export(tag = "..")]` /
/// `__MIRES_EXPORT_TAG`) for an enum type `ty`, returning `None` for non-enums or default `"TAG"`.
pub(crate) fn enum_tag_key<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<String> {
    let ty::Adt(def, _) = ty.kind() else {
        return None;
    };
    if !def.is_enum() {
        return None;
    }
    crate::naming::export_enum_tag(tcx, def.did())
}

/// Whether `ty` is a host-boundary handle type: either `mires::HostHandle` or any
/// `#[repr(transparent)]` struct from any crate whose single non-ZST field recursively resolves
/// (through transparent single-field structs) to `mires::HostHandle`.
fn is_host_boundary_ty<'tcx>(tcx: TyCtxt<'tcx>, mut ty: Ty<'tcx>) -> bool {
    let mut visited = FxHashSet::default();
    for _ in 0..32 {
        let peeled = crate::value::peel_pattern(ty);
        if !visited.insert(peeled) {
            return false;
        }
        let ty::Adt(definition, arguments) = peeled.kind() else {
            return false;
        };
        let did = definition.did();
        if tcx.crate_name(did.krate).as_str() == "mires"
            && tcx.item_name(did).as_str() == "HostHandle"
        {
            return true;
        }
        if !definition.is_struct() || !definition.repr().transparent() {
            return false;
        }
        let Some((_, inner)) = crate::value::single_non_zst_field(tcx, definition, arguments)
        else {
            return false;
        };
        ty = inner;
    }
    false
}

pub(crate) fn allocator_matches_global<'tcx>(
    tcx: TyCtxt<'tcx>,
    arguments: ty::GenericArgs<'tcx>,
    arg_index: usize,
) -> Option<bool> {
    let allocator = arguments.types().nth(arg_index)?;
    let global = tcx.lang_items().global_alloc_ty()?;
    Some(matches!(
        allocator.kind(),
        ty::Adt(definition, arguments)
            if definition.did() == global && arguments.is_empty()
    ))
}

fn allocator_identity(
    candidate: RepresentationCandidate,
    matches_global: Option<bool>,
) -> AllocatorIdentity {
    match candidate {
        RepresentationCandidate::None
        | RepresentationCandidate::StructuralEqEnum
        | RepresentationCandidate::RefCell
        | RepresentationCandidate::RefCellRef
        | RepresentationCandidate::RefCellRefMut
        | RepresentationCandidate::Mutex
        | RepresentationCandidate::MutexGuard
        | RepresentationCandidate::RwLock
        | RepresentationCandidate::RwLockReadGuard
        | RepresentationCandidate::RwLockWriteGuard => AllocatorIdentity::NotApplicable,
        RepresentationCandidate::String => AllocatorIdentity::Global,
        RepresentationCandidate::Box
        | RepresentationCandidate::Vec
        | RepresentationCandidate::BTreeMap
        | RepresentationCandidate::Rc
        | RepresentationCandidate::Arc => match matches_global {
            Some(true) => AllocatorIdentity::Global,
            Some(false) => AllocatorIdentity::Custom,
            None => AllocatorIdentity::Unknown,
        },
    }
}

fn iterator_identity(tcx: TyCtxt<'_>, ty: Ty<'_>) -> IteratorIdentity {
    let ty::Adt(definition, _) = ty.kind() else {
        return IteratorIdentity::None;
    };
    if let Some(name) = tcx.get_diagnostic_name(definition.did()) {
        return match name.as_str() {
            "SliceIter" => IteratorIdentity::Slice,
            "Enumerate" => IteratorIdentity::Enumerate,
            "Take" => IteratorIdentity::Take,
            "Skip" => IteratorIdentity::Skip,
            _ => IteratorIdentity::None,
        };
    }
    // `core::slice::IterMut` has no `#[rustc_diagnostic_item]` on this toolchain,
    // so identify it unforgeably as the `IterMut` sibling inside `SliceIter`'s `core` module.
    if let Some(slice_iter) = tcx.get_diagnostic_item(Symbol::intern("SliceIter")) {
        if tcx.parent(definition.did()) == tcx.parent(slice_iter)
            && tcx.item_name(definition.did()).as_str() == "IterMut"
        {
            return IteratorIdentity::SliceMut;
        }
    }
    IteratorIdentity::None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_wave4_mires_boundary_paths() {
        assert_eq!(
            classify_mires_path("mires::codec::JsObject"),
            Some(BoundaryKind::JsObject)
        );
        assert_eq!(
            classify_mires_path("mires::JsObject"),
            Some(BoundaryKind::JsObject)
        );
        assert_eq!(
            classify_mires_path("wrapper::mires::codec::JsObject"),
            Some(BoundaryKind::JsObject)
        );
        assert_eq!(
            classify_mires_path("mires::host_box::HostBox"),
            Some(BoundaryKind::HostBox)
        );
        assert_eq!(
            classify_mires_path("mires::HostBox"),
            Some(BoundaryKind::HostBox)
        );
        assert_eq!(
            classify_mires_path("mires::host::DisposableCallback"),
            Some(BoundaryKind::DisposableCallback)
        );
        assert_eq!(
            classify_mires_path("mires::DisposableCallback"),
            Some(BoundaryKind::DisposableCallback)
        );
        assert_eq!(
            classify_mires_path("wrapper::mires::host::DisposableCallback"),
            Some(BoundaryKind::DisposableCallback)
        );

        // Unrelated user types with matching item names must not misclassify.
        assert_eq!(classify_mires_path("user_crate::JsObject"), None);
        assert_eq!(classify_mires_path("user_crate::HostBox"), None);
        assert_eq!(classify_mires_path("user_crate::DisposableCallback"), None);
        assert_eq!(classify_mires_path("not_mires::codec::JsObject"), None);
    }
}
