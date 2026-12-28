//! Classification of rustc standard library operations and nominal ADT metadata directly into
//! JIR-S schema enums (`StandardOperation`, `StructMeta`, `EnumMeta`).

mod collections;
mod known;
mod meta;
mod str_fmt;
mod sync_cell;

use rustc_attr_ir::LangItem;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId;
use rustc_hir::Mutability;
use rustc_middle::ty::{self, Instance, Ty, TyCtxt};
use rustc_span::{sym, Symbol};

use mires_object::jir::semantic::{DropGlueLoop, StandardOperation};
use mires_object::jir::types::RepresentationCandidate;

use crate::value::typing_env;

pub(crate) use self::known::{
    classify_boundary, classify_boundary_cached, classify_known_path,
    unsupported_export_boundary_reason, KnownType,
};
pub(crate) use self::meta::{
    allocator_matches_global, enum_meta, enum_tag_key, nominal_abi, pinned_boundary, struct_meta,
    ty_matches_global_allocator, union_is_opaque,
};
pub(crate) use self::str_fmt::str_op;

use self::collections::{
    btree_map_iter_op, btree_map_op, slice_op, vec_from_elem_sig_matches, vec_op, zip_new_op,
};
use self::known::standard_owner;
use self::str_fmt::{fmt_op, format_args_item_operation, format_to_string_operation, string_op};
use self::sync_cell::{
    mutex_rwlock_op, native_rc_diagnostic_op, rc_global_payload, rc_op, refcell_op,
};

/// Classifies a standard library function or method call/body into its JIR-S [`StandardOperation`].
pub(crate) fn standard_operation<'tcx>(
    tcx: TyCtxt<'tcx>,
    definition: DefId,
    arguments: ty::GenericArgs<'tcx>,
) -> Option<StandardOperation> {
    if tcx.lang_items().get(LangItem::DropGlue) == Some(definition) {
        return Some(StandardOperation::DropInPlace);
    }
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
        "ptr_drop_in_place" => StandardOperation::DropInPlace,
        _ => return None,
    })
}

/// JIR-only standard-library operations identified strictly by rustc diagnostic items
/// (`patches/0016-host-sort-and-case-mapping.patch` and native `String`/`Vec` sysroot hooks).
fn jir_diagnostic_item_op(name: &str) -> Option<StandardOperation> {
    Some(match name {
        "mires_slice_stable_sort"
        | "mires_slice_unstable_sort"
        | "mires_slice_stable_sort_ord"
        | "mires_slice_unstable_sort_ord" => StandardOperation::SliceSort,
        "mires_slice_sort_cmp" | "mires_slice_sort_cmp_ord" => StandardOperation::SliceSortCmp,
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
        _ => return native_rc_diagnostic_op(name),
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
        .or_else(|| core_std_free_fn_op(tcx, definition, arguments))
    {
        return Some(op);
    }
    let diag = diag?;
    let sig = || {
        tcx.fn_sig(definition)
            .instantiate(tcx, arguments)
            .skip_binder()
    };
    match diag.as_str() {
        "mires_rc_same_alloc" => rc_ptr_identity_op(
            tcx,
            sig(),
            RepresentationCandidate::Rc,
            StandardOperation::RcSameAlloc,
        ),
        "mires_arc_same_alloc" => rc_ptr_identity_op(
            tcx,
            sig(),
            RepresentationCandidate::Arc,
            StandardOperation::RcSameAlloc,
        ),
        "mires_rc_ptr_eq" => rc_ptr_identity_op(
            tcx,
            sig(),
            RepresentationCandidate::Rc,
            StandardOperation::RcPtrEq,
        ),
        "mires_arc_ptr_eq" => rc_ptr_identity_op(
            tcx,
            sig(),
            RepresentationCandidate::Arc,
            StandardOperation::RcPtrEq,
        ),
        "vec_from_elem" => {
            vec_from_elem_sig_matches(tcx, sig()).then_some(StandardOperation::VecFromElem)
        }
        "mem_replace" => mem_replace_vec_op(tcx, sig()),
        "mem_swap" => mem_swap_vec_op(tcx, sig()),
        _ => None,
    }
}

fn rc_ptr_identity_op<'tcx>(
    tcx: TyCtxt<'tcx>,
    sig: ty::FnSig<'tcx>,
    expected: RepresentationCandidate,
    op: StandardOperation,
) -> Option<StandardOperation> {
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
    (standard_owner(tcx, a_inner) == Some(expected) && rc_global_payload(tcx, a_inner).is_some())
        .then_some(op)
}

fn is_vec_mut_ref<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    matches!(
        ty.kind(),
        ty::Ref(_, p, Mutability::Mut) if standard_owner(tcx, p) == Some(RepresentationCandidate::Vec)
    )
}

fn mem_replace_vec_op<'tcx>(tcx: TyCtxt<'tcx>, sig: ty::FnSig<'tcx>) -> Option<StandardOperation> {
    let [dest, src] = sig.inputs() else {
        return None;
    };
    (is_vec_mut_ref(tcx, *dest)
        && standard_owner(tcx, *src) == Some(RepresentationCandidate::Vec)
        && standard_owner(tcx, sig.output()) == Some(RepresentationCandidate::Vec))
    .then_some(StandardOperation::VecReplace)
}

fn mem_swap_vec_op<'tcx>(tcx: TyCtxt<'tcx>, sig: ty::FnSig<'tcx>) -> Option<StandardOperation> {
    let [left, right] = sig.inputs() else {
        return None;
    };
    (is_vec_mut_ref(tcx, *left) && is_vec_mut_ref(tcx, *right))
        .then_some(StandardOperation::VecMemSwap)
}

/// Whether a trait associated item comes from a trait declaration or a concrete trait impl.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TraitAssocOrigin {
    Declaration,
    Impl,
}

/// Container metadata for an associated item call: either an inherent impl on a concrete owner
/// type, a trait method / trait impl carrying trait identity, or an unresolved error-tainted impl.
#[derive(Clone, Copy)]
pub(super) enum AssocContainerKind<'tcx> {
    Inherent {
        owner: Ty<'tcx>,
        standard_impl: Option<RepresentationCandidate>,
    },
    Trait {
        trait_id: DefId,
        trait_diag: Option<Symbol>,
        trait_item_diag: Option<Symbol>,
        origin: TraitAssocOrigin,
    },
    UnresolvedTraitImpl,
}

/// Shared context precomputed once for an associated method/item candidate.
pub(super) struct AssocCall<'tcx> {
    pub(super) tcx: TyCtxt<'tcx>,
    pub(super) definition: DefId,
    pub(super) arguments: ty::GenericArgs<'tcx>,
    pub(super) diag: Option<Symbol>,
    pub(super) signature: ty::FnSig<'tcx>,
    pub(super) container: AssocContainerKind<'tcx>,
    pub(super) receiver_ty: Option<Ty<'tcx>>,
    pub(super) receiver: Option<RepresentationCandidate>,
    pub(super) result_ty: Ty<'tcx>,
    pub(super) result_owner: Option<RepresentationCandidate>,
}

impl<'tcx> AssocCall<'tcx> {
    pub(super) fn has_diag(&self, expected: &str) -> bool {
        self.diag.is_some_and(|sym| sym.as_str() == expected)
    }

    pub(super) fn inherent_owner(&self) -> Option<Ty<'tcx>> {
        match self.container {
            AssocContainerKind::Inherent { owner, .. } => Some(owner),
            AssocContainerKind::Trait { .. } | AssocContainerKind::UnresolvedTraitImpl => None,
        }
    }

    pub(super) fn standard_impl(&self) -> Option<RepresentationCandidate> {
        match self.container {
            AssocContainerKind::Inherent { standard_impl, .. } => standard_impl,
            AssocContainerKind::Trait { .. } | AssocContainerKind::UnresolvedTraitImpl => None,
        }
    }

    pub(super) fn trait_id(&self) -> Option<DefId> {
        match self.container {
            AssocContainerKind::Trait { trait_id, .. } => Some(trait_id),
            AssocContainerKind::Inherent { .. } | AssocContainerKind::UnresolvedTraitImpl => None,
        }
    }

    pub(super) fn is_trait_impl(&self) -> bool {
        matches!(
            self.container,
            AssocContainerKind::Trait {
                origin: TraitAssocOrigin::Impl,
                ..
            } | AssocContainerKind::UnresolvedTraitImpl
        )
    }

    pub(super) fn has_trait_diag(&self, expected: &str) -> bool {
        matches!(
            self.container,
            AssocContainerKind::Trait {
                trait_diag: Some(sym),
                ..
            } if sym.as_str() == expected
        )
    }

    pub(super) fn has_trait_item_diag(&self, expected: &str) -> bool {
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
                origin: TraitAssocOrigin::Declaration,
            }
        }
        ty::AssocContainer::TraitImpl(Ok(trait_item)) => {
            let trait_id = tcx.parent(trait_item);
            AssocContainerKind::Trait {
                trait_id,
                trait_diag: tcx.get_diagnostic_name(trait_id),
                trait_item_diag: tcx.get_diagnostic_name(trait_item),
                origin: TraitAssocOrigin::Impl,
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
        .or_else(|| zip_new_op(&call, name))
        .or_else(|| partial_ord_lt_op(&call, name))
        .or_else(|| managed_dealloc_op(&call, name))
}

fn managed_dealloc_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    if name != "deallocate_managed" {
        return None;
    }
    let AssocContainerKind::Trait { trait_id, .. } = call.container else {
        return None;
    };
    let tcx = call.tcx;
    if tcx.crate_name(trait_id.krate).as_str() != "alloc"
        || tcx.item_name(trait_id).as_str() != "ManagedDealloc"
        || !enclosing_mods_eq(tcx, trait_id, &["alloc"])
    {
        return None;
    }
    let self_ty = call.receiver_ty?;
    ty_matches_global_allocator(tcx, self_ty).then_some(StandardOperation::ManagedDealloc)
}

/// Standard-library free/nested functions identified directly from crate, module hierarchy, item
/// name, and instantiated signature:
/// - `std::panicking::has_custom_hook`
/// - `std::{panicking,panic}::{set_hook, update_hook}`
/// - `core::slice::reverse::revswap` / `core::slice::<impl [T]>::reverse::revswap`
/// - `core::ptr::swap_nonoverlapping`
fn core_std_free_fn_op<'tcx>(
    tcx: TyCtxt<'tcx>,
    definition: DefId,
    arguments: ty::GenericArgs<'tcx>,
) -> Option<StandardOperation> {
    if tcx.def_kind(definition) != DefKind::Fn {
        return None;
    }
    let crate_sym = tcx.crate_name(definition.krate);
    let crate_name = crate_sym.as_str();
    let item_sym = tcx.opt_item_name(definition)?;
    let item_name = item_sym.as_str();
    let direct_mod_parent = tcx
        .opt_parent(definition)
        .is_some_and(|parent| matches!(tcx.def_kind(parent), DefKind::Mod));
    let sig = || {
        tcx.fn_sig(definition)
            .instantiate(tcx, arguments)
            .skip_binder()
    };

    match (crate_name, item_name) {
        ("std" | "mires_std", "has_custom_hook")
            if direct_mod_parent && enclosing_mods_eq(tcx, definition, &["panicking"]) =>
        {
            let sig = sig();
            (sig.inputs().is_empty() && sig.output().is_bool())
                .then_some(StandardOperation::PanicHasCustomHook)
        }
        ("std" | "mires_std", "set_hook" | "update_hook")
            if direct_mod_parent
                && (enclosing_mods_eq(tcx, definition, &["panicking"])
                    || enclosing_mods_eq(tcx, definition, &["panic"])) =>
        {
            Some(StandardOperation::PanicHookInstall)
        }
        ("core", "revswap")
            if enclosing_mods_eq(tcx, definition, &["slice"])
                || enclosing_mods_eq(tcx, definition, &["slice", "reverse"]) =>
        {
            let sig = sig();
            let is_mut_buf = |ty: Ty<'tcx>| match ty.kind() {
                ty::RawPtr(_, Mutability::Mut) => true,
                ty::Ref(_, inner, Mutability::Mut) => matches!(inner.kind(), ty::Slice(_)),
                _ => false,
            };
            (matches!(
                sig.inputs(),
                [a, b, n]
                    if is_mut_buf(*a)
                        && is_mut_buf(*b)
                        && matches!(n.kind(), ty::Uint(ty::UintTy::Usize))
            ) && sig.output().is_unit())
            .then_some(StandardOperation::SliceRevSwap)
        }
        ("core", "swap_nonoverlapping")
            if direct_mod_parent && enclosing_mods_eq(tcx, definition, &["ptr"]) =>
        {
            let sig = sig();
            (matches!(
                sig.inputs(),
                [x, y, count]
                    if matches!(x.kind(), ty::RawPtr(_, Mutability::Mut))
                        && matches!(y.kind(), ty::RawPtr(_, Mutability::Mut))
                        && matches!(count.kind(), ty::Uint(ty::UintTy::Usize))
            ) && sig.output().is_unit())
            .then_some(StandardOperation::PtrSwapNonOverlapping)
        }
        ("alloc", "from_elem")
            if direct_mod_parent && enclosing_mods_eq(tcx, definition, &["vec"]) =>
        {
            vec_from_elem_sig_matches(tcx, sig()).then_some(StandardOperation::VecFromElem)
        }
        _ => None,
    }
}

/// `<T as core::cmp::PartialOrd>::lt` default method and `core::cmp::impls` primitive / reference
/// `PartialOrd::lt` impls (deliberately excluding `Reverse::lt`, `KeyAndValue::lt`, and custom
/// user impls).
fn partial_ord_lt_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    if name != "lt" {
        return None;
    }
    let tcx = call.tcx;
    if call.trait_id() != tcx.lang_items().partial_ord_trait()
        || tcx.crate_name(call.definition.krate).as_str() != "core"
        || call.signature.inputs().len() != 2
        || !call.signature.output().is_bool()
    {
        return None;
    }
    let is_standard = match call.container {
        AssocContainerKind::Trait {
            origin: TraitAssocOrigin::Declaration,
            ..
        } => true,
        AssocContainerKind::Trait {
            origin: TraitAssocOrigin::Impl,
            ..
        } => enclosing_mods_eq(tcx, call.definition, &["cmp", "impls"]),
        AssocContainerKind::Inherent { .. } | AssocContainerKind::UnresolvedTraitImpl => false,
    };
    is_standard.then_some(StandardOperation::PartialOrdLt)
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
pub(super) fn top_level_mod_name(tcx: TyCtxt<'_>, mut cur: DefId) -> Option<Symbol> {
    while !cur.is_crate_root() {
        let parent = tcx.parent(cur);
        if parent.is_crate_root() {
            return matches!(tcx.def_kind(cur), DefKind::Mod).then(|| tcx.item_name(cur));
        }
        cur = parent;
    }
    None
}

/// Whether the enclosing `DefKind::Mod` chain of `def_id` (ignoring non-module containers such as
/// `Impl`, `Trait`, or enclosing functions) matches `expected` from outermost top-level module to
/// innermost module.
pub(super) fn enclosing_mods_eq(tcx: TyCtxt<'_>, mut cur: DefId, expected: &[&str]) -> bool {
    let mut idx = expected.len();
    while !cur.is_crate_root() {
        let parent = tcx.parent(cur);
        if parent.is_crate_root() {
            break;
        }
        if matches!(tcx.def_kind(parent), DefKind::Mod) {
            let Some(next_idx) = idx.checked_sub(1) else {
                return false;
            };
            if !tcx
                .opt_item_name(parent)
                .is_some_and(|name| name.as_str() == expected[next_idx])
            {
                return false;
            }
            idx = next_idx;
        }
        cur = parent;
    }
    idx == 0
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
