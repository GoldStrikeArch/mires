//! `Rc`/`Arc`, `Cell`/`RefCell`, and `Mutex`/`RwLock` operation classification.

use rustc_hir::Mutability;
use rustc_middle::ty::{self, Ty, TyCtxt};
use rustc_span::{sym, Symbol};

use mires_object::jir::semantic::StandardOperation;
use mires_object::jir::types::RepresentationCandidate;

use crate::value::typing_env;

use super::known::{classify_known_type, standard_owner, KnownType};
use super::meta::allocator_matches_global;
use super::str_fmt::is_shared_str_ref;
use super::AssocCall;

/// Diagnostic-item hooks emitted by `patches/0028-native-rc.patch` for `Rc<T, Global>`,
/// `Arc<T, Global>`, `rc::Weak<T, Global>`, and `sync::Weak<T, Global>`.
pub(super) fn native_rc_diagnostic_op(name: &str) -> Option<StandardOperation> {
    Some(match name {
        "mires_rc_new" | "mires_arc_new" => StandardOperation::NativeRcNew,
        "mires_rc_clone" | "mires_arc_clone" => StandardOperation::NativeRcClone,
        "mires_rc_deref" | "mires_arc_deref" => StandardOperation::NativeRcDeref,
        "mires_rc_drop" | "mires_arc_drop" => StandardOperation::NativeRcDrop,
        "mires_rc_strong_count" | "mires_arc_strong_count" => {
            StandardOperation::NativeRcStrongCount
        }
        "mires_rc_weak_count" | "mires_arc_weak_count" => StandardOperation::NativeRcWeakCount,
        "mires_rc_downgrade" | "mires_arc_downgrade" => StandardOperation::NativeRcDowngrade,
        "mires_rc_get_mut_unchecked" | "mires_arc_get_mut_unchecked" => {
            StandardOperation::NativeRcGetMutUnchecked
        }
        "mires_rc_is_unique" | "mires_arc_is_unique" => StandardOperation::NativeRcIsUnique,
        "mires_rc_detach_weak" | "mires_arc_detach_weak" => StandardOperation::NativeRcDetachWeak,
        "mires_rc_try_take" | "mires_arc_try_take" => StandardOperation::NativeRcTryTake,
        "mires_rc_from_vec" | "mires_arc_from_vec" => StandardOperation::NativeRcFromVec,
        "mires_rc_from_slice_copy" | "mires_arc_from_slice_copy" => {
            StandardOperation::NativeRcFromSliceCopy
        }
        "mires_rc_from_str" | "mires_arc_from_str" => StandardOperation::NativeRcFromStr,
        "mires_rc_from_string" | "mires_arc_from_string" => StandardOperation::NativeRcFromString,
        "mires_rc_as_ptr" | "mires_arc_as_ptr" => StandardOperation::NativeRcAsPtr,
        "mires_rc_into_raw" | "mires_arc_into_raw" => StandardOperation::NativeRcIntoRaw,
        "mires_rc_from_raw" | "mires_arc_from_raw" => StandardOperation::NativeRcFromRaw,
        "mires_rc_inc_strong" | "mires_arc_inc_strong" => StandardOperation::NativeRcIncStrong,
        "mires_rc_dec_strong" | "mires_arc_dec_strong" => StandardOperation::NativeRcDecStrong,
        "mires_rc_new_cyclic_alloc" | "mires_arc_new_cyclic_alloc" => {
            StandardOperation::NativeRcNewCyclicAlloc
        }
        "mires_rc_new_cyclic_init" | "mires_arc_new_cyclic_init" => {
            StandardOperation::NativeRcNewCyclicInit
        }
        "mires_rc_downcast_unchecked" | "mires_arc_downcast_unchecked" => {
            StandardOperation::NativeRcDowncastUnchecked
        }
        "mires_weak_new" | "mires_arc_weak_new" => StandardOperation::NativeWeakNew,
        "mires_weak_clone" | "mires_arc_weak_clone" => StandardOperation::NativeWeakClone,
        "mires_weak_drop" | "mires_arc_weak_drop" => StandardOperation::NativeWeakDrop,
        "mires_weak_upgrade" | "mires_arc_weak_upgrade" => StandardOperation::NativeWeakUpgrade,
        "mires_weak_strong_count" | "mires_arc_weak_strong_count" => {
            StandardOperation::NativeWeakStrongCount
        }
        "mires_weak_weak_count" | "mires_arc_weak_weak_count" => {
            StandardOperation::NativeWeakWeakCount
        }
        "mires_weak_ptr_eq" | "mires_arc_weak_ptr_eq" => StandardOperation::NativeWeakPtrEq,
        "mires_weak_as_ptr" | "mires_arc_weak_as_ptr" => StandardOperation::NativeWeakAsPtr,
        "mires_weak_into_raw" | "mires_arc_weak_into_raw" => StandardOperation::NativeWeakIntoRaw,
        "mires_weak_from_raw" | "mires_arc_weak_from_raw" => StandardOperation::NativeWeakFromRaw,
        _ => return None,
    })
}

pub(super) fn rc_global_payload<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<Ty<'tcx>> {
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

fn is_rc_or_arc(cand: Option<RepresentationCandidate>) -> bool {
    matches!(
        cand,
        Some(RepresentationCandidate::Rc | RepresentationCandidate::Arc)
    )
}

fn in_rc_alloc_krate(call: &AssocCall<'_>, cand: RepresentationCandidate) -> bool {
    let diag = match cand {
        RepresentationCandidate::Rc => "Rc",
        RepresentationCandidate::Arc => "Arc",
        _ => return false,
    };
    call.tcx
        .get_diagnostic_item(Symbol::intern(diag))
        .is_some_and(|did| did.krate == call.definition.krate)
}

pub(super) fn rc_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    if is_rc_or_arc(call.receiver) {
        return rc_receiver_op(call, name);
    }
    if is_rc_or_arc(call.result_owner) {
        return rc_constructor_op(call, name);
    }
    None
}

fn rc_receiver_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    let lang = tcx.lang_items();
    let cand = call.receiver?;
    if !in_rc_alloc_krate(call, cand) {
        return None;
    }
    let recv_ty = call.receiver_ty?;
    let payload = rc_global_payload(tcx, recv_ty)?;
    let [input] = call.signature.inputs() else {
        return None;
    };
    if lang.drop_trait() == call.trait_id() && name == "drop" {
        return Some(StandardOperation::RcDrop);
    }
    if call.standard_impl() == Some(cand) {
        if matches!(input.kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
            && name == "strong_count"
            && call.signature.output() == tcx.types.usize
        {
            return Some(StandardOperation::RcStrongCount);
        }
        if payload.is_sized(tcx, typing_env()) {
            if matches!(input.kind(), ty::Ref(_, inner, Mutability::Mut) if inner == recv_ty) {
                if name == "get_mut"
                    && matches!(
                        call.signature.output().kind(),
                        ty::Adt(opt_def, opt_args)
                            if tcx.is_diagnostic_item(sym::Option, opt_def.did())
                                && matches!(
                                    opt_args.types().next().map(Ty::kind),
                                    Some(ty::Ref(_, out, Mutability::Mut)) if out == payload
                                )
                    )
                {
                    return Some(StandardOperation::RcGetMut);
                }
                if name == "make_mut"
                    && matches!(
                        call.signature.output().kind(),
                        ty::Ref(_, out, Mutability::Mut) if out == payload
                    )
                {
                    return Some(StandardOperation::RcMakeMut);
                }
            }
            if *input == recv_ty
                && name == "try_unwrap"
                && matches!(
                    call.signature.output().kind(),
                    ty::Adt(res_def, res_args)
                        if tcx.is_diagnostic_item(sym::Result, res_def.did())
                            && res_args.types().next() == Some(payload)
                            && res_args.types().nth(1) == Some(recv_ty)
                )
            {
                return Some(StandardOperation::RcTryUnwrap);
            }
        }
    }
    if matches!(input.kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty) {
        if call.has_trait_diag("Clone") && name == "clone" && call.signature.output() == recv_ty {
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
    None
}

fn rc_constructor_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    let lang = tcx.lang_items();
    let cand = call.result_owner?;
    if !in_rc_alloc_krate(call, cand) {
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
    None
}

fn refcell_sized_payload<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::Adt(_, args) = ty.kind() else {
        return None;
    };
    let payload = args.types().next()?;
    payload.is_sized(tcx, typing_env()).then_some(payload)
}

/// Shared `Deref::deref` / `DerefMut::deref_mut` classifier for guard wrapper types
/// (`Ref`, `RefMut`, `MutexGuard`, `RwLockReadGuard`, `RwLockWriteGuard`).
fn guard_deref_op<'tcx>(
    call: &AssocCall<'tcx>,
    name: &str,
    deref_op: StandardOperation,
    deref_mut_op: Option<StandardOperation>,
) -> Option<StandardOperation> {
    let tcx = call.tcx;
    let recv_ty = call.receiver_ty?;
    let payload = refcell_sized_payload(tcx, recv_ty)?;
    let [input] = call.signature.inputs() else {
        return None;
    };
    let output = call.signature.output();
    let lang = tcx.lang_items();
    if lang.deref_trait() == call.trait_id()
        && name == "deref"
        && matches!(input.kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty)
        && matches!(output.kind(), ty::Ref(_, out, Mutability::Not) if out == payload)
    {
        return Some(deref_op);
    }
    if let Some(mut_op) = deref_mut_op {
        if lang.deref_mut_trait() == call.trait_id()
            && name == "deref_mut"
            && matches!(input.kind(), ty::Ref(_, inner, Mutability::Mut) if inner == recv_ty)
            && matches!(output.kind(), ty::Ref(_, out, Mutability::Mut) if out == payload)
        {
            return Some(mut_op);
        }
    }
    None
}

fn cell_swap_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    if name != "swap" {
        return None;
    }
    let tcx = call.tcx;
    if tcx.crate_name(call.definition.krate).as_str() != "core" {
        return None;
    }
    let owner = call.inherent_owner()?;
    let ty::Adt(adt_def, args) = owner.kind() else {
        return None;
    };
    let did = adt_def.did();
    if did.krate != call.definition.krate
        || tcx.item_name(did).as_str() != "Cell"
        || !super::enclosing_mods_eq(tcx, did, &["cell"])
    {
        return None;
    }
    if !args
        .types()
        .next()
        .is_some_and(|payload| payload.is_sized(tcx, typing_env()))
    {
        return None;
    }
    if !call.signature.output().is_unit() {
        return None;
    }
    matches!(
        call.signature.inputs(),
        [lhs, rhs]
            if matches!(lhs.kind(), ty::Ref(_, lhs_inner, Mutability::Not) if lhs_inner == owner)
                && matches!(rhs.kind(), ty::Ref(_, rhs_inner, Mutability::Not) if rhs_inner == owner)
    )
    .then_some(StandardOperation::CellSwap)
}

pub(super) fn refcell_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    if let Some(op) = cell_swap_op(call, name) {
        return Some(op);
    }
    let tcx = call.tcx;
    let refcell_did = tcx.get_diagnostic_item(Symbol::intern("RefCell"))?;
    if call.definition.krate != refcell_did.krate {
        return None;
    }

    match call.receiver {
        Some(RepresentationCandidate::RefCell) => return refcell_method_op(call, name),
        Some(RepresentationCandidate::RefCellRef) => {
            return guard_deref_op(call, name, StandardOperation::RefCellRefDeref, None);
        }
        Some(RepresentationCandidate::RefCellRefMut) => {
            return guard_deref_op(
                call,
                name,
                StandardOperation::RefCellRefMutDeref,
                Some(StandardOperation::RefCellRefMutDerefMut),
            );
        }
        _ => {}
    }

    if call.result_owner == Some(RepresentationCandidate::RefCell)
        && call.standard_impl() == Some(RepresentationCandidate::RefCell)
        && name == "new"
    {
        let payload = refcell_sized_payload(tcx, call.result_ty)?;
        if matches!(call.signature.inputs(), [arg] if *arg == payload) {
            return Some(StandardOperation::RefCellNew);
        }
    }
    None
}

fn refcell_method_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    let recv_ty = call.receiver_ty?;
    let payload = refcell_sized_payload(tcx, recv_ty)?;
    if call.standard_impl() != Some(RepresentationCandidate::RefCell) {
        return None;
    }
    let inputs = call.signature.inputs();
    match name {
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
            if inputs.len() == 1 && inputs[0] == recv_ty && call.signature.output() == payload =>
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
    }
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

fn returns_lock_guard<'tcx>(
    tcx: TyCtxt<'tcx>,
    output: Ty<'tcx>,
    err_name: &str,
    guard_kind: RepresentationCandidate,
    payload: Ty<'tcx>,
) -> bool {
    lock_result_ok_ty(tcx, output, err_name).is_some_and(|ok| {
        standard_owner(tcx, ok) == Some(guard_kind)
            && refcell_sized_payload(tcx, ok) == Some(payload)
    })
}

pub(super) fn mutex_rwlock_op<'tcx>(
    call: &AssocCall<'tcx>,
    name: &str,
) -> Option<StandardOperation> {
    if !matches!(
        call.tcx.crate_name(call.definition.krate).as_str(),
        "mires_std" | "std"
    ) {
        return None;
    }

    match call.receiver {
        Some(RepresentationCandidate::Mutex) => return mutex_method_op(call, name),
        Some(RepresentationCandidate::MutexGuard) => {
            return guard_deref_op(
                call,
                name,
                StandardOperation::MutexGuardDeref,
                Some(StandardOperation::MutexGuardDerefMut),
            );
        }
        Some(RepresentationCandidate::RwLock) => return rwlock_method_op(call, name),
        Some(RepresentationCandidate::RwLockReadGuard) => {
            return guard_deref_op(call, name, StandardOperation::RwLockReadGuardDeref, None);
        }
        Some(RepresentationCandidate::RwLockWriteGuard) => {
            return guard_deref_op(
                call,
                name,
                StandardOperation::RwLockWriteGuardDeref,
                Some(StandardOperation::RwLockWriteGuardDerefMut),
            );
        }
        _ => {}
    }

    lock_new_op(call, name)
}

fn mutex_method_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    let recv_ty = call.receiver_ty?;
    let payload = refcell_sized_payload(tcx, recv_ty)?;
    if call.standard_impl() != Some(RepresentationCandidate::Mutex) {
        return None;
    }
    let [input] = call.signature.inputs() else {
        return None;
    };
    let output = call.signature.output();
    let is_shared_self =
        matches!(input.kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty);
    let is_mut_self =
        matches!(input.kind(), ty::Ref(_, inner, Mutability::Mut) if inner == recv_ty);
    match name {
        "lock"
            if is_shared_self
                && returns_lock_guard(
                    tcx,
                    output,
                    "PoisonError",
                    RepresentationCandidate::MutexGuard,
                    payload,
                ) =>
        {
            Some(StandardOperation::MutexLock)
        }
        "try_lock"
            if is_shared_self
                && returns_lock_guard(
                    tcx,
                    output,
                    "TryLockError",
                    RepresentationCandidate::MutexGuard,
                    payload,
                ) =>
        {
            Some(StandardOperation::MutexTryLock)
        }
        "into_inner"
            if *input == recv_ty
                && lock_result_ok_ty(tcx, output, "PoisonError") == Some(payload) =>
        {
            Some(StandardOperation::MutexIntoInner)
        }
        "get_mut"
            if is_mut_self
                && lock_result_ok_ty(tcx, output, "PoisonError").is_some_and(
                    |ok| matches!(ok.kind(), ty::Ref(_, out, Mutability::Mut) if out == payload),
                ) =>
        {
            Some(StandardOperation::MutexGetMut)
        }
        "is_poisoned" if is_shared_self && output.is_bool() => {
            Some(StandardOperation::MutexIsPoisoned)
        }
        "clear_poison" if is_shared_self && output.is_unit() => {
            Some(StandardOperation::MutexClearPoison)
        }
        _ => None,
    }
}

fn rwlock_method_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    let recv_ty = call.receiver_ty?;
    let payload = refcell_sized_payload(tcx, recv_ty)?;
    if call.standard_impl() != Some(RepresentationCandidate::RwLock) {
        return None;
    }
    let [input] = call.signature.inputs() else {
        return None;
    };
    let output = call.signature.output();
    let is_shared_self =
        matches!(input.kind(), ty::Ref(_, inner, Mutability::Not) if inner == recv_ty);
    let is_mut_self =
        matches!(input.kind(), ty::Ref(_, inner, Mutability::Mut) if inner == recv_ty);
    match name {
        "read"
            if is_shared_self
                && returns_lock_guard(
                    tcx,
                    output,
                    "PoisonError",
                    RepresentationCandidate::RwLockReadGuard,
                    payload,
                ) =>
        {
            Some(StandardOperation::RwLockRead)
        }
        "try_read"
            if is_shared_self
                && returns_lock_guard(
                    tcx,
                    output,
                    "TryLockError",
                    RepresentationCandidate::RwLockReadGuard,
                    payload,
                ) =>
        {
            Some(StandardOperation::RwLockTryRead)
        }
        "write"
            if is_shared_self
                && returns_lock_guard(
                    tcx,
                    output,
                    "PoisonError",
                    RepresentationCandidate::RwLockWriteGuard,
                    payload,
                ) =>
        {
            Some(StandardOperation::RwLockWrite)
        }
        "try_write"
            if is_shared_self
                && returns_lock_guard(
                    tcx,
                    output,
                    "TryLockError",
                    RepresentationCandidate::RwLockWriteGuard,
                    payload,
                ) =>
        {
            Some(StandardOperation::RwLockTryWrite)
        }
        "into_inner"
            if *input == recv_ty
                && lock_result_ok_ty(tcx, output, "PoisonError") == Some(payload) =>
        {
            Some(StandardOperation::RwLockIntoInner)
        }
        "get_mut"
            if is_mut_self
                && lock_result_ok_ty(tcx, output, "PoisonError").is_some_and(
                    |ok| matches!(ok.kind(), ty::Ref(_, out, Mutability::Mut) if out == payload),
                ) =>
        {
            Some(StandardOperation::RwLockGetMut)
        }
        "is_poisoned" if is_shared_self && output.is_bool() => {
            Some(StandardOperation::RwLockIsPoisoned)
        }
        "clear_poison" if is_shared_self && output.is_unit() => {
            Some(StandardOperation::RwLockClearPoison)
        }
        _ => None,
    }
}

fn lock_new_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    if name != "new" {
        return None;
    }
    let op = match (call.result_owner, call.standard_impl()) {
        (Some(RepresentationCandidate::Mutex), Some(RepresentationCandidate::Mutex)) => {
            StandardOperation::MutexNew
        }
        (Some(RepresentationCandidate::RwLock), Some(RepresentationCandidate::RwLock)) => {
            StandardOperation::RwLockNew
        }
        _ => return None,
    };
    let payload = refcell_sized_payload(call.tcx, call.result_ty)?;
    matches!(call.signature.inputs(), [arg] if *arg == payload).then_some(op)
}
