//! Candidate discovery, nested flat-aggregate extraction, and SoA layout assignment.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::num::NonZeroU64;

use mires_object::index_vec::IndexVec;

use crate::analysis::byte_views::build_vtable_ref_map;
use crate::analysis::heap::{global_vec_elem_ty, is_direct_global_vec_ty, HeapPlan};
use crate::analysis::reach::{self, InterceptedOpPolicy};
use crate::analysis::type_escape::{
    audit_post_ssa_boundaries_with_repr, body_mentioned_types, descriptor_escape_flags,
    for_each_child_type, func_referenced_types, is_root_or_js_boundary_item, transparent_step,
    visit_reachable_types, ChildTypeMode, PostSsaBoundaryAudit, TypeCycleGuard, TypeEscapeFlags,
};
use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{Func, Op, OpKind, Proj, RCallee, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue,
    GlobalReference, StandardOperation, VtableMethod,
};
use crate::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, EnumTagLayout, FieldKey, FloatWidth,
    IntWidth, IteratorIdentity, NominalAbi, PinnedBoundary, RepresentationCandidate,
    TypeDescriptor, TypeId, TypeKind, TypeTable,
};
use crate::lower::js::value;
use crate::opts::Opts;
use crate::plan::flat_common::{
    collect_post_o_live_set, expand_non_fn_or_fallback_refs, expand_post_o_func_refs,
    is_synthesized_opaque, PostOFuncRefPolicy, ReprBodyEdges,
};
use crate::plan::names::NamePool;
use crate::plan::pod_flat::PodFlatPlan;
use crate::ptr_key::InternsKey;

use super::audit::{audit_const_tree_with, ConstTreeAuditCx, SoaFuncAuditOutcome, SoaFuncAuditor};
use super::profitability::filter_profitable_candidates;
use super::{
    soa_debug, soa_explain, CandidateSet, CandidateShape, ReprBodyAudit, SoaAggregate,
    SoaAggregateKind, SoaChild, SoaChildKind, SoaColIdx, SoaField, SoaFieldKey, SoaFields,
    SoaLayout, SoaPlan, SoaScalar, MAX_SOA_DEPTH, MAX_SOA_FIELDS, MIN_SOA_FIELDS,
};

/// Whether `op` is a `Vec<T, Global>` method intercepted directly by SoA lowering at its call site
/// (so its original Rust stdlib fallback body becomes dead when all calls are `CallSemantic::Standard`).
pub(super) const fn is_soa_intercepted_vec_method_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::VecAsSlice
            | StandardOperation::VecResize
            | StandardOperation::VecClear
            | StandardOperation::VecTruncate
            | StandardOperation::VecSwapRemove
    )
}

fn item_fn_sig<'a, F: std::borrow::Borrow<Func>>(
    item: &'a LinkItem,
    func_opt: Option<&'a Result<F, Decline>>,
) -> Option<(&'a [TypeId], TypeId)> {
    if let Some(Ok(func)) = func_opt {
        let f = func.borrow();
        return Some((&f.sig.arguments, f.sig.result));
    }
    if let Some(Body::Function(fbody)) = item.jir.body() {
        return Some((&fbody.signature.arguments, fbody.signature.result));
    }
    None
}

/// Collects `TypeId`s whose drop is proven a pure no-op by `repr_bodies` (no-op `DropGlue`/
/// `RcDrop`/`BoxDrop`/`VecDrop`/`BTreeMapDrop`/`StringDrop` stubs, plus `rcfree`-committed `Rc`/
/// `Arc` types whose replacement ops never use `$rc` and have no non-noop drop body).
pub(super) fn collect_noop_drop_types<F: std::borrow::Borrow<Func>, V: ReprBodyAudit>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
) -> BTreeSet<TypeId> {
    let mut non_noop_drop_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut noop_drop_types: BTreeSet<TypeId> = BTreeSet::new();
    if repr_bodies.is_empty() {
        return noop_drop_types;
    }

    // Pass 1: record any type that has an active (non-noop) drop replacement so `rc_counted`
    // types can never be mistaken for `rcfree`.
    for (name, repr_body) in repr_bodies {
        if repr_body.is_noop_drop_body() {
            continue;
        }
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let types = &interns.types;
        match item.jir.semantic() {
            Some(BodySemantic::DropGlue { ty, .. }) => {
                non_noop_drop_types.insert(ty);
                non_noop_drop_types.insert(types.peeled(ty));
            }
            Some(BodySemantic::Standard(
                StandardOperation::RcDrop
                | StandardOperation::BoxDrop
                | StandardOperation::VecDrop
                | StandardOperation::BTreeMapDrop
                | StandardOperation::StringDrop,
            )) => {
                if let Some((args, _)) = item_fn_sig(item, funcs.get(name)) {
                    if let Some(&arg0) = args.first() {
                        if let Some(pt) = value::pointee_of(types, arg0) {
                            non_noop_drop_types.insert(pt);
                            non_noop_drop_types.insert(types.peeled(pt));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Pass 2: collect proven no-op drop types and committed `rcfree` `Rc`/`Arc` types.
    for (name, repr_body) in repr_bodies {
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let types = &interns.types;
        match item.jir.semantic() {
            Some(BodySemantic::DropGlue { ty, .. }) if repr_body.is_noop_drop_body() => {
                let peeled = types.peeled(ty);
                if !non_noop_drop_types.contains(&ty) && !non_noop_drop_types.contains(&peeled) {
                    noop_drop_types.insert(ty);
                    noop_drop_types.insert(peeled);
                }
            }
            Some(BodySemantic::Standard(
                StandardOperation::RcDrop
                | StandardOperation::BoxDrop
                | StandardOperation::VecDrop
                | StandardOperation::BTreeMapDrop
                | StandardOperation::StringDrop,
            )) if repr_body.is_noop_drop_body() => {
                if let Some((args, _)) = item_fn_sig(item, funcs.get(name)) {
                    if let Some(&arg0) = args.first() {
                        if let Some(pt) = value::pointee_of(types, arg0) {
                            let peeled = types.peeled(pt);
                            if !non_noop_drop_types.contains(&pt)
                                && !non_noop_drop_types.contains(&peeled)
                            {
                                noop_drop_types.insert(pt);
                                noop_drop_types.insert(peeled);
                            }
                        }
                    }
                }
            }
            Some(BodySemantic::Standard(
                StandardOperation::RcFromStr
                | StandardOperation::RcFromString
                | StandardOperation::RcFromVec
                | StandardOperation::RcFromSliceCopy,
            )) => {
                if let Some((_, ret)) = item_fn_sig(item, funcs.get(name)) {
                    let peeled = types.peeled(ret);
                    if !non_noop_drop_types.contains(&ret) && !non_noop_drop_types.contains(&peeled)
                    {
                        noop_drop_types.insert(ret);
                        noop_drop_types.insert(peeled);
                    }
                }
            }
            Some(BodySemantic::Standard(StandardOperation::RcNew | StandardOperation::RcClone))
                if !repr_body.mentions_rc_counter() =>
            {
                if let Some((_, ret)) = item_fn_sig(item, funcs.get(name)) {
                    let peeled = types.peeled(ret);
                    if !non_noop_drop_types.contains(&ret) && !non_noop_drop_types.contains(&peeled)
                    {
                        noop_drop_types.insert(ret);
                        noop_drop_types.insert(peeled);
                    }
                }
            }
            _ => {}
        }
    }

    noop_drop_types
}

/// Collects every `TypeKind::Dynamic` principal `DefinitionId` reachable from `roots`.
/// Returns `false` if any reachable `TypeKind::Dynamic` lacks a principal trait (e.g. `dyn Send`),
/// signalling the caller to fail closed across all trait objects.
fn collect_dyn_principals_in_types(
    types: &TypeTable,
    interns: &Interns,
    roots: impl IntoIterator<Item = TypeId>,
    out: &mut BTreeSet<DefinitionId>,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut all_have_principal = true;
    visit_reachable_types(
        roots,
        |ty| types.get(ty),
        Some(interns),
        ChildTypeMode::Full,
        &mut visited,
        |_ty, desc| {
            if let Some(d) = desc {
                if let TypeKind::Dynamic { principal, .. } = &d.kind {
                    match principal {
                        Some(key) => {
                            out.insert(key.def);
                        }
                        None => {
                            all_have_principal = false;
                        }
                    }
                }
            }
            true
        },
    );
    all_have_principal
}

/// Extracts the principal trait `DefinitionId` if `ty` (directly or through a pointer/Box)
/// names a `TypeKind::Dynamic { principal: Some(def), .. }`.
fn direct_dyn_principal(types: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let mut cur = ty;
    let mut seen = TypeCycleGuard::default();
    while seen.insert(cur) {
        let peeled = types.peeled(cur);
        let desc = types.get(peeled)?;
        if desc.candidate() == RepresentationCandidate::Box {
            if let TypeKind::Adt { args, .. } = &desc.kind {
                if let Some(&inner) = args.first() {
                    cur = inner;
                    continue;
                }
            }
            return None;
        }
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                cur = *pointee;
            }
            TypeKind::Dynamic { principal, .. } => {
                return principal.map(mires_object::jir::semantic::TraitRefKey::def)
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Pattern(_)
            | TypeKind::Adt { .. }
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => return None,
        }
    }
    None
}

/// Whether `from` and `to` both peel through transparent wrappers to a pointer/reference/`Box`
/// targeting the **exact same** `TypeKind::Dynamic { principal: Some(_), .. }` pointee `TypeId`
/// (e.g. `NonNull<dyn Trait>` -> `*const dyn Trait`, or `*mut dyn Trait` -> `*const dyn Trait`).
/// Such a wrapper/mutability transmute preserves the fat-pointer vtable and concrete value
/// identically and cannot introduce an external or unverified concrete trait object.
fn same_dyn_pointee_pointer(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    fn direct_dyn_pointee(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
        let peeled = types.peeled(ty);
        let desc = types.get(peeled)?;
        let inner = if desc.candidate() == RepresentationCandidate::Box {
            if let TypeKind::Adt { args, .. } = &desc.kind {
                *args.first()?
            } else {
                return None;
            }
        } else {
            match &desc.kind {
                TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                    *pointee
                }
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::Tuple(_)
                | TypeKind::Array { .. }
                | TypeKind::Slice(_)
                | TypeKind::Pattern(_)
                | TypeKind::Adt { .. }
                | TypeKind::Opaque
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Closure { .. }
                | TypeKind::Coroutine(_)
                | TypeKind::CoroutineClosure { .. }
                | TypeKind::Foreign(_) => return None,
            }
        };
        let inner_peeled = types.peeled(inner);
        matches!(
            types.get(inner_peeled).map(|d| &d.kind),
            Some(TypeKind::Dynamic {
                principal: Some(_),
                ..
            })
        )
        .then_some(inner_peeled)
    }
    matches!(
        (direct_dyn_pointee(types, from), direct_dyn_pointee(types, to)),
        (Some(pf), Some(pt)) if pf == pt
    )
}

/// Scans one lowered live function for foreign/host/transmute/upcast uses of `dyn Trait`.
/// Returns `false` if any reachable `TypeKind::Dynamic` lacks a principal (fail closed).
fn scan_func_for_dyn_principals(
    func: &Func,
    interns: &Interns,
    is_boundary: bool,
    disqualified: &mut BTreeSet<DefinitionId>,
    upcast_edges: &mut Vec<(DefinitionId, DefinitionId)>,
) -> bool {
    let types = &interns.types;
    if is_boundary {
        let sig_tys = func
            .sig
            .arguments
            .iter()
            .copied()
            .chain(std::iter::once(func.sig.result));
        if !collect_dyn_principals_in_types(types, interns, sig_tys, disqualified) {
            return false;
        }
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Host { args, .. } => {
                    let tys = args
                        .iter()
                        .filter_map(|v| func.values.get(*v).map(|d| d.ty))
                        .chain(op.result.and_then(|r| func.values.get(r).map(|d| d.ty)));
                    if !collect_dyn_principals_in_types(types, interns, tys, disqualified) {
                        return false;
                    }
                }
                OpKind::Call { callee, args, .. } => match callee {
                    RCallee::Foreign { .. } | RCallee::Runtime { .. } => {
                        let tys = args
                            .iter()
                            .filter_map(|v| func.values.get(*v).map(|d| d.ty))
                            .chain(op.result.and_then(|r| func.values.get(r).map(|d| d.ty)));
                        if !collect_dyn_principals_in_types(types, interns, tys, disqualified) {
                            return false;
                        }
                    }
                    RCallee::Direct { .. }
                    | RCallee::Indirect { .. }
                    | RCallee::Virtual { .. }
                    | RCallee::Nop => {}
                },
                OpKind::Cast { kind, from, to, .. } => match kind {
                    CastKind::Transmute => {
                        if !same_dyn_pointee_pointer(types, *from, *to)
                            && !collect_dyn_principals_in_types(
                                types,
                                interns,
                                [*from, *to],
                                disqualified,
                            )
                        {
                            return false;
                        }
                    }
                    CastKind::PointerWithExposedProvenance => {
                        if !collect_dyn_principals_in_types(
                            types,
                            interns,
                            [*from, *to],
                            disqualified,
                        ) {
                            return false;
                        }
                    }
                    CastKind::PtrToPtr => {
                        let from_p = direct_dyn_principal(types, *from);
                        let to_p = direct_dyn_principal(types, *to);
                        // Thinning `*mut dyn Trait -> *mut u8` discards the vtable and cannot
                        // introduce a forged `dyn Trait`; only casting into a different `dyn`
                        // principal (or into a compound type containing `dyn`) can forge one.
                        if (to_p.is_none() || from_p != to_p)
                            && !collect_dyn_principals_in_types(types, interns, [*to], disqualified)
                        {
                            return false;
                        }
                    }
                    CastKind::DynUpcast { .. } => match (
                        direct_dyn_principal(types, *from),
                        direct_dyn_principal(types, *to),
                    ) {
                        (Some(f), Some(t)) => upcast_edges.push((f, t)),
                        _ => {
                            if !collect_dyn_principals_in_types(
                                types,
                                interns,
                                [*from, *to],
                                disqualified,
                            ) {
                                return false;
                            }
                        }
                    },
                    CastKind::PointerExposeProvenance
                    | CastKind::PointerCoercion
                    | CastKind::IntToInt
                    | CastKind::FloatToInt
                    | CastKind::FloatToFloat
                    | CastKind::IntToFloat
                    | CastKind::FnPtrToPtr
                    | CastKind::Subtype => {}
                },
                OpKind::Intrinsic {
                    name: iname,
                    types: ity,
                    args,
                    ..
                } => {
                    if matches!(
                        interns.str(*iname),
                        Some("transmute" | "transmute_unchecked")
                    ) {
                        let tys = args
                            .iter()
                            .filter_map(|v| func.values.get(*v).map(|d| d.ty))
                            .chain(op.result.and_then(|r| func.values.get(r).map(|d| d.ty)))
                            .chain(ity.iter().copied());
                        if !collect_dyn_principals_in_types(types, interns, tys, disqualified) {
                            return false;
                        }
                    }
                }
                OpKind::NativeRc(rc) => {
                    if matches!(
                        rc.action,
                        mires_jir_ssa::repr::NativeRcAction::FromRaw { .. }
                            | mires_jir_ssa::repr::NativeRcAction::WeakFromRaw { .. }
                    ) {
                        let mut tys = Vec::new();
                        rc.for_each_type(|ty| tys.push(ty));
                        if let Some(res) = op.result.and_then(|r| func.values.get(r)) {
                            tys.push(res.ty);
                        }
                        if !collect_dyn_principals_in_types(types, interns, tys, disqualified) {
                            return false;
                        }
                    }
                }
                OpKind::NativeVec(nv) => {
                    if matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::FromRawParts { .. }
                    ) {
                        let mut tys = Vec::new();
                        nv.for_each_type(|ty| tys.push(ty));
                        if let Some(res) = op.result.and_then(|r| func.values.get(r)) {
                            tys.push(res.ty);
                        }
                        if !collect_dyn_principals_in_types(types, interns, tys, disqualified) {
                            return false;
                        }
                    }
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    true
}

/// Closed-world proof collecting trait-object principal `DefinitionId`s whose every reachable
/// vtable has an empty/no-op `drop_in_place` glue and cannot receive a foreign, exported,
/// transmuted, or unverified concrete trait object.
fn collect_noop_drop_dyn_principals<F: std::borrow::Borrow<Func>, V: ReprBodyAudit>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    effective_live: &BTreeSet<JsName>,
    opts: &Opts,
) -> BTreeSet<DefinitionId> {
    let mut seen_principals: BTreeSet<DefinitionId> = BTreeSet::new();
    let mut disqualified: BTreeSet<DefinitionId> = BTreeSet::new();
    let mut non_noop_supertrait_vtables: Vec<JsName> = Vec::new();
    let mut live_items: Vec<(&JsName, &LinkItem)> = Vec::with_capacity(effective_live.len());

    // Pass 1: inspect vtables first. When zero candidate principals survive (e.g. programs with
    // no vtables or only non-noop vtables), skip scanning all live functions and statics.
    for name in effective_live {
        let Some(item) = table.get(name) else {
            return BTreeSet::new();
        };
        if item.kind == ItemKind::Vtable {
            let (Some(Body::Vtable(vb)), Some(interns)) = (item.jir.body(), item.jir.interns())
            else {
                return BTreeSet::new();
            };
            let is_noop = match &vb.drop_in_place {
                None => true,
                Some(drop_ref) => interns
                    .str(drop_ref.link_name)
                    .and_then(|sym| repr_bodies.get(sym))
                    .is_some_and(ReprBodyAudit::is_noop_drop_body),
            };
            if let Some(def) = vb.trait_def() {
                seen_principals.insert(def);
                if !is_noop {
                    disqualified.insert(def);
                    for m in &vb.methods {
                        match m {
                            VtableMethod::TraitVPtr(super_name) => {
                                let Some(s) = interns.str(*super_name) else {
                                    return BTreeSet::new();
                                };
                                non_noop_supertrait_vtables.push(JsName::new(s.to_owned()));
                            }
                            VtableMethod::Method(_) | VtableMethod::Vacant => {}
                        }
                    }
                }
            } else if !is_noop {
                return BTreeSet::new();
            }
        } else if matches!(item.kind, ItemKind::Static | ItemKind::Fn) {
            live_items.push((name, item));
        }
    }

    for super_vtable_name in non_noop_supertrait_vtables {
        let Some(super_item) = table.get(&super_vtable_name) else {
            return BTreeSet::new();
        };
        let Some(Body::Vtable(super_vb)) = super_item.jir.body() else {
            return BTreeSet::new();
        };
        let Some(super_def) = super_vb.trait_def() else {
            return BTreeSet::new();
        };
        disqualified.insert(super_def);
    }

    if seen_principals.iter().all(|def| disqualified.contains(def)) {
        return BTreeSet::new();
    }

    let mut fn_scan_work: Vec<(&LinkItem, Option<&Func>, bool)> = Vec::new();
    for (name, item) in live_items {
        match item.kind {
            ItemKind::Static => {
                let (Some(static_body), Some(interns)) = (
                    item.jir.body().and_then(Body::as_static),
                    item.jir.interns(),
                ) else {
                    return BTreeSet::new();
                };
                if is_root_or_js_boundary_item(item, opts)
                    && !collect_dyn_principals_in_types(
                        &interns.types,
                        interns,
                        [static_body.ty],
                        &mut disqualified,
                    )
                {
                    return BTreeSet::new();
                }
            }
            ItemKind::Fn => {
                let is_boundary = is_root_or_js_boundary_item(item, opts);
                if let Some(repr_body) = repr_bodies.get(name) {
                    if !is_boundary && (repr_body.is_inert_stub() || repr_body.is_noop_drop_body())
                    {
                        continue;
                    }
                    let Some(interns) = item.jir.interns() else {
                        return BTreeSet::new();
                    };
                    let mentioned: Vec<TypeId> = if let Some(body) = item.jir.body() {
                        body_mentioned_types(body).into_iter().collect()
                    } else if let Some(Ok(func)) = funcs.get(name) {
                        func_referenced_types(func.borrow()).into_iter().collect()
                    } else {
                        return BTreeSet::new();
                    };
                    if !collect_dyn_principals_in_types(
                        &interns.types,
                        interns,
                        mentioned,
                        &mut disqualified,
                    ) {
                        return BTreeSet::new();
                    }
                    continue;
                }
                let func_opt = funcs
                    .get(name)
                    .and_then(|r| r.as_ref().ok())
                    .map(std::borrow::Borrow::borrow);
                fn_scan_work.push((item, func_opt, is_boundary));
            }
            ItemKind::Alloc | ItemKind::Const | ItemKind::Import | ItemKind::Vtable => {}
        }
    }

    let scan_one = |(item, func_opt, is_boundary): &(&LinkItem, Option<&Func>, bool),
                    disq: &mut BTreeSet<DefinitionId>,
                    edges: &mut Vec<(DefinitionId, DefinitionId)>|
     -> bool {
        let Some(interns) = item.jir.interns() else {
            return false;
        };
        if let Some(func) = *func_opt {
            scan_func_for_dyn_principals(func, interns, *is_boundary, disq, edges)
        } else if let Some(body) = item.jir.body() {
            collect_dyn_principals_in_types(
                &interns.types,
                interns,
                body_mentioned_types(body),
                disq,
            )
        } else {
            false
        }
    };

    type DynPrincipalScanChunk =
        Option<(BTreeSet<DefinitionId>, Vec<(DefinitionId, DefinitionId)>)>;
    let mut upcast_edges: Vec<(DefinitionId, DefinitionId)> = Vec::new();
    let workers = crate::par::num_threads();
    if workers > 1 && fn_scan_work.len() >= 32 {
        let n_chunks = (workers * 4).clamp(1, fn_scan_work.len());
        let chunk_size = fn_scan_work.len().div_ceil(n_chunks);
        let chunks: Vec<&[(&LinkItem, Option<&Func>, bool)]> =
            fn_scan_work.chunks(chunk_size).collect();
        let partials: Vec<DynPrincipalScanChunk> = crate::par::map(&chunks, |chunk| {
            let mut local_disq = BTreeSet::new();
            let mut local_edges = Vec::new();
            for entry in *chunk {
                if !scan_one(entry, &mut local_disq, &mut local_edges) {
                    return None;
                }
            }
            Some((local_disq, local_edges))
        });
        for partial in partials {
            let Some((local_disq, local_edges)) = partial else {
                return BTreeSet::new();
            };
            disqualified.extend(local_disq);
            upcast_edges.extend(local_edges);
        }
    } else {
        for entry in &fn_scan_work {
            if !scan_one(entry, &mut disqualified, &mut upcast_edges) {
                return BTreeSet::new();
            }
        }
    }

    loop {
        let mut changed = false;
        for &(from_def, to_def) in &upcast_edges {
            if disqualified.contains(&from_def) && disqualified.insert(to_def) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    seen_principals
        .into_iter()
        .filter(|def| !disqualified.contains(def))
        .collect()
}

/// Coinductive iterative proof that dropping `root_ty` performs zero observable drop side effects
/// under the active [`HeapPlan`], proven no-op drop types (`rcfree`, no-op `Box`/`DropGlue`
/// stubs), and closed-world no-op `dyn Trait` principals. Fails closed on any custom `impl Drop`
/// (`has_own_drop`), `Box<dyn Trait>` with active/unknown drops, or unknown opaque/union drop.
pub(super) fn is_coinductively_drop_free(
    types: &TypeTable,
    root_ty: TypeId,
    heap: &HeapPlan,
    noop_drop_types: &BTreeSet<TypeId>,
    noop_drop_dyn_principals: &BTreeSet<DefinitionId>,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut work = vec![root_ty];
    while let Some(cur) = work.pop() {
        if !visited.insert(cur) {
            continue;
        }
        let Some(desc) = types.get(cur) else {
            return false;
        };
        if !desc.layout.needs_drop()
            || noop_drop_types.contains(&cur)
            || noop_drop_types.contains(&types.peeled(cur))
        {
            continue;
        }
        if desc.candidate() == RepresentationCandidate::String {
            if heap.native_string_enabled() {
                continue;
            }
            return false;
        }
        if desc.candidate() == RepresentationCandidate::Vec {
            if desc.allocator() == AllocatorIdentity::Global
                && heap.type_is_free_of_non_rc_raw_alloc(types, cur)
                && heap.is_native_vec_ty(types, cur)
            {
                let TypeKind::Adt { args, .. } = &desc.kind else {
                    return false;
                };
                let Some(&inner) = args.first() else {
                    return false;
                };
                work.push(inner);
                continue;
            }
            return false;
        }
        if desc.candidate() == RepresentationCandidate::Box {
            if desc.allocator() == AllocatorIdentity::Global
                && heap.typed_heap_enabled()
                && heap.type_is_free_of_non_rc_raw_alloc(types, cur)
            {
                let TypeKind::Adt { args, .. } = &desc.kind else {
                    return false;
                };
                let Some(&inner) = args.first() else {
                    return false;
                };
                let inner_peeled = types.peeled(inner);
                if let Some(d) = types.get(inner_peeled) {
                    if d.layout.is_sized() || matches!(d.kind, TypeKind::Slice(_) | TypeKind::Str) {
                        work.push(inner);
                        continue;
                    }
                    if let TypeKind::Dynamic {
                        principal: Some(key),
                        ..
                    } = &d.kind
                    {
                        if noop_drop_dyn_principals.contains(&key.def) {
                            continue;
                        }
                    }
                }
            }
            return false;
        }
        if desc.layout.has_own_drop() {
            return false;
        }
        match &desc.kind {
            TypeKind::Tuple(elems) => {
                if elems.is_empty() {
                    return false;
                }
                work.extend(elems.iter().copied());
            }
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                work.push(*element);
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                if fields.is_empty() {
                    return false;
                }
                work.extend(fields.iter().map(|f| f.ty));
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if variants.iter().all(|v| v.fields.is_empty()) {
                    return false;
                }
                for v in variants {
                    work.extend(v.fields.iter().map(|f| f.ty));
                }
            }
            TypeKind::Closure { upvars, .. } => {
                if upvars.is_empty() {
                    return false;
                }
                work.extend(upvars.iter().copied());
            }
            TypeKind::Dynamic {
                principal: Some(key),
                ..
            } if noop_drop_dyn_principals.contains(&key.def) => {}
            TypeKind::Str => {}
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => return false,
        }
    }
    true
}

/// Whether `field_ty` peels through transparent wrappers directly to `u32` (excluding `char` and
/// `IntTag` enums).
pub(super) fn is_plain_u32_leaf(types: &TypeTable, field_ty: TypeId) -> bool {
    let mut cur = field_ty;
    let mut seen = TypeCycleGuard::default();
    while seen.insert(cur) {
        let Some(desc) = types.get(cur) else {
            return false;
        };
        if let Some(next) = transparent_step(desc) {
            cur = next;
            continue;
        }
        if desc.js.transparent.is_some() || matches!(desc.kind, TypeKind::Pattern(_)) {
            return false;
        }
        return matches!(
            desc.kind,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32
            }
        );
    }
    false
}

/// Visits every [`TypeId`] referenced directly by `func` (matching `func_referenced_types`)
/// without allocating a per-function set.
pub(super) fn for_each_func_referenced_type(func: &Func, mut f: impl FnMut(TypeId)) {
    for &arg in &func.sig.arguments {
        f(arg);
    }
    f(func.sig.result);
    for v in &func.values {
        f(v.ty);
    }
    for c in &func.cells {
        f(c.ty);
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Aggregate { ty, .. } => f(*ty),
                OpKind::Cast { from, to, .. } => {
                    f(*from);
                    f(*to);
                }
                OpKind::Intrinsic { types, .. } => {
                    for &ty in types {
                        f(ty);
                    }
                }
                OpKind::NativeRc(rc) => {
                    rc.for_each_type(&mut f);
                }
                OpKind::NativeVec(nv) => {
                    nv.for_each_type(&mut f);
                }
                OpKind::SoaVec(soa) => {
                    soa.for_each_type(&mut f);
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Call { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
}

/// Phase 1: discover every structurally eligible `T` appearing as `Vec<T, Global>` in an
/// effective-live JIR function.
pub(super) fn discover_candidates<F: std::borrow::Borrow<Func>, V: ReprBodyAudit>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    effective_live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
) -> CandidateSet {
    discover_candidates_with_pod_flat(table, funcs, repr_bodies, effective_live, opts, heap, None)
}

/// Phase 1 with optional [`PodFlatPlan`] exclusions so `PodFlat` element types stay packed byte
/// arrays instead of being split into SoA columns.
pub(super) fn discover_candidates_with_pod_flat<F: std::borrow::Borrow<Func>, V: ReprBodyAudit>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    effective_live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
    pod_flat: Option<&PodFlatPlan>,
) -> CandidateSet {
    let op_policy = InterceptedOpPolicy::from_heap(heap, heap.fat_str());
    let debug = soa_debug();
    let noop_drop_types = collect_noop_drop_types(table, funcs, repr_bodies);
    let noop_drop_dyn_principals =
        collect_noop_drop_dyn_principals(table, funcs, repr_bodies, effective_live, opts);
    let mut state = CandidateSet {
        noop_drop_types,
        noop_drop_dyn_principals,
        ..CandidateSet::default()
    };

    let mut universes: Vec<&Interns> = Vec::new();
    let mut universe_idx: HashMap<InternsKey<'_>, usize> = HashMap::new();
    let mut fn_work: Vec<(&JsName, &Func, usize)> = Vec::new();
    for name in effective_live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if repr_bodies.contains_key(name) || item.kind != ItemKind::Fn {
            continue;
        }
        let Some(Ok(func)) = funcs.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if reach::item_standard_op(item).is_some_and(|op| op_policy.is_intercepted_native_vec(op)) {
            continue;
        }
        let u_idx = *universe_idx
            .entry(InternsKey::of(interns))
            .or_insert_with(|| {
                let idx = universes.len();
                universes.push(interns);
                idx
            });
        fn_work.push((name, func.borrow(), u_idx));
    }
    if fn_work.is_empty() {
        return state;
    }

    let build_vec_map = |interns: &Interns| -> HashMap<TypeId, TypeId> {
        let types = &interns.types;
        let mut map = HashMap::new();
        for desc in types.iter() {
            if is_direct_global_vec_ty(types, desc.id) {
                if let Some(raw_elem) = global_vec_elem_ty(types, desc.id) {
                    map.insert(desc.id, types.peeled(raw_elem));
                }
            }
        }
        map
    };
    let workers = crate::par::num_threads();
    let universe_vecs: Vec<HashMap<TypeId, TypeId>> = if workers > 1 && universes.len() >= 4 {
        crate::par::map(&universes, |&interns| build_vec_map(interns))
    } else {
        universes
            .iter()
            .map(|&interns| build_vec_map(interns))
            .collect()
    };

    let scan_chunk = |range: std::ops::Range<usize>| -> Vec<(usize, TypeId, usize)> {
        let mut local_seen: HashSet<(usize, TypeId)> = HashSet::new();
        let mut found = Vec::new();
        for fn_idx in range {
            let (_, func, u_idx) = fn_work[fn_idx];
            let vec_map = &universe_vecs[u_idx];
            if vec_map.is_empty() {
                continue;
            }
            for_each_func_referenced_type(func, |ty| {
                if let Some(&elem_ty) = vec_map.get(&ty) {
                    if local_seen.insert((u_idx, elem_ty)) {
                        found.push((u_idx, elem_ty, fn_idx));
                    }
                }
            });
        }
        found
    };
    let discovered: Vec<(usize, TypeId, usize)> = if workers > 1 && fn_work.len() >= 64 {
        let n_chunks = (workers * 4).clamp(1, fn_work.len());
        let chunk_size = fn_work.len().div_ceil(n_chunks);
        let ranges: Vec<std::ops::Range<usize>> = (0..fn_work.len())
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(fn_work.len()))
            .collect();
        crate::par::map(&ranges, |range| scan_chunk(range.clone()))
            .into_iter()
            .flatten()
            .collect()
    } else {
        scan_chunk(0..fn_work.len())
    };

    let mut checked_in_universe: HashSet<(usize, TypeId)> = HashSet::new();
    for (u_idx, elem_ty, fn_idx) in discovered {
        let name = fn_work[fn_idx].0;
        if state.disqualified.contains(&elem_ty) || !checked_in_universe.insert((u_idx, elem_ty)) {
            continue;
        }
        let interns = universes[u_idx];
        let types = &interns.types;
        match extract_candidate_shape_with_pod_flat(
            types,
            interns,
            elem_ty,
            heap,
            pod_flat,
            &state.noop_drop_types,
            &state.noop_drop_dyn_principals,
        ) {
            Some(shape) => {
                if let Some(existing) = state.candidates.get(&elem_ty) {
                    if existing != &shape {
                        if debug {
                            eprintln!(
                                "[soa] disqualify {:?} (shape mismatch in {})",
                                elem_ty, name
                            );
                        }
                        state.disqualify(elem_ty);
                    }
                } else {
                    if debug {
                        let fields_dbg: Vec<String> = shape
                            .fields
                            .iter()
                            .map(|f| format!("{}:{:?}", f.col_name, f.scalar))
                            .collect();
                        let ty_name = types
                            .get(elem_ty)
                            .and_then(|d| d.name)
                            .and_then(|s| interns.str(s))
                            .unwrap_or("<anon>");
                        eprintln!(
                            "[soa] candidate {} ({:?}) from {} ({} cols: [{}])",
                            ty_name,
                            elem_ty,
                            name,
                            shape.fields.len(),
                            fields_dbg.join(", ")
                        );
                    }
                    state.candidates.insert(elem_ty, shape);
                }
            }
            None => state.disqualify(elem_ty),
        }
    }

    state
}

fn audit_static_item(
    name: &JsName,
    item: &LinkItem,
    table: &BTreeMap<JsName, LinkItem>,
    opts: &Opts,
    op_policy: InterceptedOpPolicy,
    debug: bool,
    state: &mut CandidateSet,
) {
    if is_root_or_js_boundary_item(item, opts) {
        return;
    }
    let (Some(static_body), Some(interns)) = (
        item.jir.body().and_then(Body::as_static),
        item.jir.interns(),
    ) else {
        return;
    };
    let types = &interns.types;
    let mut to_disqualify = BTreeSet::new();
    let res_ty = static_body.ty;
    if let Some(t) = is_soa_elem(types, res_ty, &state.candidates)
        .or_else(|| is_soa_slice(types, res_ty, &state.candidates))
        .or_else(|| is_soa_array(types, res_ty, &state.candidates).map(|(t, _)| t))
        .or_else(|| is_soa_vec(types, res_ty, &state.candidates))
        .or_else(|| is_soa_elem_ptr(types, res_ty, &state.candidates))
        .or_else(|| is_soa_slice_ptr(types, res_ty, &state.candidates))
        .or_else(|| is_soa_array_ptr(types, res_ty, &state.candidates).map(|(t, _)| t))
    {
        to_disqualify.insert(t);
    } else {
        audit_const_tree_with(
            ConstTreeAuditCx {
                table,
                fn_lookup: None,
                dep_callees: None,
                types,
                interns,
                candidates: &state.candidates,
                op_policy,
                touching_types: None,
            },
            &static_body.init,
            res_ty,
            1,
            &mut to_disqualify,
        );
    }
    for t in to_disqualify {
        if debug {
            eprintln!("[soa] disqualify {:?} (static init in {})", t, name);
        }
        state.disqualify(t);
    }
}

/// Checks cross-crate shape consistency once per unique `Interns` universe rather than once per
/// function, preserving exact determinism via `effective_live` universe discovery order.
fn check_universe_shape_consistency(
    universes: &[(&Interns, &JsName)],
    heap: &HeapPlan,
    pod_flat: Option<&PodFlatPlan>,
    debug: bool,
    state: &mut CandidateSet,
) {
    for &(interns, sample_name) in universes {
        let types = &interns.types;
        let mismatch: Vec<TypeId> = state
            .candidates
            .iter()
            .filter_map(|(&elem_ty, expected)| {
                types.get(elem_ty)?;
                let got = extract_candidate_shape_with_pod_flat(
                    types,
                    interns,
                    elem_ty,
                    heap,
                    pod_flat,
                    &state.noop_drop_types,
                    &state.noop_drop_dyn_principals,
                );
                (got.as_ref() != Some(expected)).then_some(elem_ty)
            })
            .collect();
        for ty in mismatch {
            if debug {
                eprintln!(
                    "[soa] disqualify {:?} (cross-crate shape mismatch in {})",
                    ty, sample_name
                );
            }
            state.disqualify(ty);
        }
        if state.candidates.is_empty() {
            return;
        }
    }
}

/// Precomputes the set of every [`TypeId`] in `interns.types` that transitively mentions any
/// candidate in `candidates` (under `ChildTypeMode::Full`, a strict superset of every structural,
/// pointer, slice, ADT-arg, and signature walk performed by [`SoaFuncAuditor`]).
fn compute_candidate_mentioning_types(
    interns: &Interns,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> HashSet<TypeId> {
    let mut reverse_edges: HashMap<TypeId, Vec<TypeId>> =
        HashMap::with_capacity(interns.types.len());
    let mut queue: Vec<TypeId> = Vec::with_capacity(candidates.len() * 4);
    let mut touching: HashSet<TypeId> = HashSet::with_capacity(candidates.len() * 4);

    for &cand in candidates.keys() {
        if touching.insert(cand) {
            queue.push(cand);
        }
    }
    for desc in interns.types.iter() {
        let id = desc.id;
        if candidates.contains_key(&desc.js.peeled) && touching.insert(id) {
            queue.push(id);
        }
        for_each_child_type(desc, Some(interns), ChildTypeMode::Full, |child| {
            reverse_edges.entry(child).or_default().push(id);
        });
    }
    while let Some(cur) = queue.pop() {
        if let Some(parents) = reverse_edges.get(&cur) {
            for &parent in parents {
                if touching.insert(parent) {
                    queue.push(parent);
                }
            }
        }
    }
    touching
}

/// Iterative check for whether `tree` contains any `ConstTree::Global(Function)` reference, which
/// `audit_const_tree_with` inspects via the global item table independently of the const's type.
fn const_tree_has_fn_global(tree: &ConstTree) -> bool {
    let mut stack = vec![tree];
    while let Some(cur) = stack.pop() {
        match cur {
            ConstTree::Global {
                target: GlobalReference::Function(_),
                ..
            } => return true,
            ConstTree::Aggregate(subs)
            | ConstTree::ConstSlot { elements: subs, .. }
            | ConstTree::Variant { fields: subs, .. }
            | ConstTree::Slice(subs) => {
                stack.extend(subs.iter());
            }
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::Global {
                target: GlobalReference::Static(_) | GlobalReference::Type(_),
                ..
            }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. }
            | ConstTree::Dyn { .. } => {}
        }
    }
    false
}

/// Sound O(values + cells + ops) pre-filter returning `false` only when `func` references zero
/// candidate-mentioning types and zero function-pointer constants, proving [`SoaFuncAuditor`]
/// cannot disqualify any candidate.
fn func_may_touch_soa_candidates(func: &Func, touching_types: &HashSet<TypeId>) -> bool {
    if func
        .sig
        .arguments
        .iter()
        .any(|t| touching_types.contains(t))
        || touching_types.contains(&func.sig.result)
        || func.values.iter().any(|v| touching_types.contains(&v.ty))
        || func.cells.iter().any(|c| touching_types.contains(&c.ty))
    {
        return true;
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Aggregate { ty, .. } => {
                    if touching_types.contains(ty) {
                        return true;
                    }
                }
                OpKind::Cast { from, to, .. } => {
                    if touching_types.contains(from) || touching_types.contains(to) {
                        return true;
                    }
                }
                OpKind::Intrinsic { types, .. } => {
                    if types.iter().any(|t| touching_types.contains(t)) {
                        return true;
                    }
                }
                OpKind::BorrowView { path, .. }
                | OpKind::RawView { path, .. }
                | OpKind::Drop { path, .. } => {
                    if path
                        .iter()
                        .any(|p| matches!(p, Proj::Field { ty, .. } if touching_types.contains(ty)))
                    {
                        return true;
                    }
                }
                OpKind::Const(tree) => {
                    if const_tree_has_fn_global(tree) {
                        return true;
                    }
                }
                OpKind::NativeRc(rc) => {
                    let mut touched = false;
                    rc.for_each_type(|ty| {
                        if touching_types.contains(&ty) {
                            touched = true;
                        }
                    });
                    if touched {
                        return true;
                    }
                }
                OpKind::NativeVec(nv) => {
                    let mut touched = false;
                    nv.for_each_type(|ty| {
                        if touching_types.contains(&ty) {
                            touched = true;
                        }
                    });
                    if touched {
                        return true;
                    }
                }
                OpKind::SoaVec(soa) => {
                    let mut touched = false;
                    soa.for_each_type(|ty| {
                        if touching_types.contains(&ty) {
                            touched = true;
                        }
                    });
                    if touched {
                        return true;
                    }
                }
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Call { .. }
                | OpKind::Host { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    false
}

/// Refines `base_live` to items actually reachable from roots/exports in the **current post-SSA
/// IR** (resolving unsize vtables via [`collect_unsize_vtables_with`], skipping intercepted
/// `NativeVec`/`NativeStr`/typed-heap hooks, no-op `NativeVec`/`NativeStr` drops, and inert
/// `repr_bodies` stubs, and avoiding stale pre-inlining `LinkItem::refs` on post-SSA functions).
///
/// Standalone unrooted unit-test graphs (no root/exported seeds) keep `base_live` unchanged.
pub(super) fn refine_live_for_soa<F: std::borrow::Borrow<Func>, V: ReprBodyAudit>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    base_live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
) -> BTreeSet<JsName> {
    let skip_fast_str_hooks = heap.typed_heap_enabled() && (!heap.fat_str() || opts.is_optimized());
    let op_policy = InterceptedOpPolicy::from_heap(heap, heap.fat_str())
        .with_skip_fast_str_hooks(skip_fast_str_hooks);
    let visited = collect_post_o_live_set(
        table,
        funcs,
        repr_bodies,
        base_live,
        opts,
        PostOFuncRefPolicy::Soa { heap, op_policy },
        |repr_body| {
            if repr_body.is_inert_stub() {
                ReprBodyEdges::Inert
            } else if let Some(idents) = repr_body.referenced_idents() {
                ReprBodyEdges::Idents(idents)
            } else {
                ReprBodyEdges::Fallback
            }
        },
    );

    if soa_debug() && visited.len() != base_live.len() {
        eprintln!(
            "[soa] refined post-SSA live set: {} -> {} items",
            base_live.len(),
            visited.len()
        );
    }
    visited
}

/// Whole-program borrowed inputs for Phase 2 SoA auditing.
pub(super) struct SoaAuditInputs<'a, F, V> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub(super) repr_bodies: &'a BTreeMap<JsName, V>,
    pub(super) effective_live: &'a BTreeSet<JsName>,
    pub(super) opts: &'a Opts,
    pub(super) heap: &'a HeapPlan,
    pub(super) pod_flat: Option<&'a PodFlatPlan>,
    pub(super) ram_cache: Option<&'a crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    pub(super) digests: Option<&'a crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
}

impl<F, V> Clone for SoaAuditInputs<'_, F, V> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F, V> Copy for SoaAuditInputs<'_, F, V> {}

struct CollectedLiveAuditItems<'a> {
    universes: Vec<(&'a Interns, &'a JsName)>,
    slice_sort_fns: Vec<(&'a JsName, &'a Func, &'a TypeTable)>,
    fn_items: Vec<(&'a JsName, &'a Func, &'a Interns, usize)>,
}

fn collect_live_audit_items<'a, F: std::borrow::Borrow<Func>, V>(
    inputs: SoaAuditInputs<'a, F, V>,
    op_policy: InterceptedOpPolicy,
    state: &mut CandidateSet,
) -> CollectedLiveAuditItems<'a> {
    let debug = soa_debug();
    let mut universes: Vec<(&'a Interns, &'a JsName)> = Vec::new();
    let mut universe_idx: HashMap<InternsKey<'a>, usize> = HashMap::new();
    let mut slice_sort_fns: Vec<(&'a JsName, &'a Func, &'a TypeTable)> = Vec::new();
    let mut fn_items: Vec<(&'a JsName, &'a Func, &'a Interns, usize)> = Vec::new();

    for name in inputs.effective_live {
        if state.candidates.is_empty() {
            break;
        }
        let Some(item) = inputs.table.get(name) else {
            continue;
        };
        if inputs.repr_bodies.contains_key(name) {
            continue;
        }
        if item.kind == ItemKind::Static {
            audit_static_item(
                name,
                item,
                inputs.table,
                inputs.opts,
                op_policy,
                debug,
                state,
            );
            continue;
        }
        if item.kind != ItemKind::Fn {
            continue;
        }
        let Some(Ok(func)) = inputs.funcs.get(name) else {
            continue;
        };
        let func: &'a Func = func.borrow();
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let u_idx = *universe_idx
            .entry(InternsKey::of(interns))
            .or_insert_with(|| {
                let idx = universes.len();
                universes.push((interns, name));
                idx
            });
        if let Some(BodySemantic::Standard(
            StandardOperation::SliceSort | StandardOperation::SliceSortCmp,
        )) = item.jir.semantic()
        {
            slice_sort_fns.push((name, func, &interns.types));
        } else {
            fn_items.push((name, func, interns, u_idx));
        }
    }

    CollectedLiveAuditItems {
        universes,
        slice_sort_fns,
        fn_items,
    }
}

/// Checks whether every transitive occurrence of `cand_ty` inside `root_tys` is strictly wrapped
/// inside `Vec<cand_ty, Global>` (never bare `cand_ty`, `&cand_ty`, `[cand_ty]`, `[cand_ty; N]`,
/// `Box<[cand_ty]>`, or inside a `BTreeMap` key `args[0]`), proving an opaque container
/// `repr_body` that never touches `.buf` cannot observe `cand_ty`'s SoA column layout.
fn is_opaque_vec_container_only(
    types: &TypeTable,
    interns: &Interns,
    root_tys: &[TypeId],
    cand_ty: TypeId,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack: Vec<TypeId> = root_tys.to_vec();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if types.peeled(cur) == cand_ty {
            return false;
        }
        if is_direct_global_vec_ty(types, cur)
            && global_vec_elem_ty(types, cur).is_some_and(|e| types.peeled(e) == cand_ty)
        {
            continue;
        }
        let Some(desc) = types.get(cur) else {
            return false;
        };
        if desc.layout.is_zst() {
            continue;
        }
        if desc.candidate() == RepresentationCandidate::BTreeMap {
            if let TypeKind::Adt { args, .. } = &desc.kind {
                if let Some(&key_ty) = args.first() {
                    let mut key_mentions = false;
                    visit_soa_meaningful_types(types, key_ty, &mut |t| {
                        if types.peeled(t) == cand_ty {
                            key_mentions = true;
                        }
                    });
                    if key_mentions {
                        return false;
                    }
                }
            }
        }
        let child_mode =
            if matches!(desc.kind, TypeKind::Adt { .. }) && !adt_may_type_erase_args(types, desc) {
                ChildTypeMode::Structural
            } else {
                ChildTypeMode::Full
            };
        for_each_child_type(desc, Some(interns), child_mode, |child| {
            stack.push(child);
        });
    }
    true
}

/// Checks whether `sig_tys` (an opaque `repr_body`'s ABI signature, or `NativeMap` operands/result)
/// mentions `cand_ty` ONLY strictly inside `Vec<cand_ty, Global>` OR strictly by value (directly,
/// inside `Option`/`Result`/tuples/plain structs, or as a `HashMap`/`BTreeMap` value `args[1]`).
///
/// Fails closed if `cand_ty` appears anywhere under a reference (`&T`, `&mut T`, `Option<&T>`),
/// raw pointer (`*const T`, `*mut T`), slice (`[T]`), array (`[T; N]`), `Box`/`Rc`/`Arc`/
/// `UnsafeCell` indirection, or map/set key (`args[0]`), because `lower/js/soa.rs` uniformly
/// represents `&T` / `&mut T` / `*const T` / `*mut T` as `{ $b: SoaCols, $o: off }`.
pub(super) fn is_opaque_vec_or_by_value_sig_only(
    types: &TypeTable,
    interns: &Interns,
    sig_tys: &[TypeId],
    cand_ty: TypeId,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack: Vec<(TypeId, bool)> = sig_tys.iter().map(|&ty| (ty, false)).collect();
    while let Some((cur, under_ref)) = stack.pop() {
        if !visited.insert((cur, under_ref)) {
            continue;
        }
        if is_direct_global_vec_ty(types, cur)
            && global_vec_elem_ty(types, cur).is_some_and(|e| types.peeled(e) == cand_ty)
        {
            continue;
        }
        if types.peeled(cur) == cand_ty {
            if under_ref {
                return false;
            }
            continue;
        }
        let Some(desc) = types.get(cur) else {
            return false;
        };
        if desc.layout.is_zst() {
            continue;
        }
        // `&HashMap<K, V>` / `&mut HashMap<K, V>` / `&BTreeMap<K, V>` / `&mut BTreeMap<K, V>`
        // passes the container by reference without itself producing `&V` (any returned `&V` /
        // `&mut V` is caught separately on the return type!). Unwrap the container reference
        // without setting `under_ref`, then inspect key (must not mention `cand_ty`) and value
        // (checked recursively so `HashMap<K, &T>` still fails closed!).
        let is_map_container = |d: &mires_object::jir::types::TypeDescriptor| {
            matches!(
                d.boundary_kind(),
                mires_object::jir::types::BoundaryKind::StdHashMap
                    | mires_object::jir::types::BoundaryKind::HostHashMap
                    | mires_object::jir::types::BoundaryKind::BTreeMap
            ) || d.candidate() == RepresentationCandidate::BTreeMap
        };
        if let TypeKind::Reference { pointee, .. } = &desc.kind {
            if let Some(target_desc) = types.get(types.peeled(*pointee)) {
                if is_map_container(target_desc) {
                    stack.push((*pointee, false));
                    continue;
                }
            }
            stack.push((*pointee, true));
            continue;
        }
        if is_map_container(desc) {
            let TypeKind::Adt { args, .. } = &desc.kind else {
                return false;
            };
            if let Some(&key_ty) = args.first() {
                let mut key_mentions = false;
                visit_soa_meaningful_types(types, key_ty, &mut |t| {
                    if types.peeled(t) == cand_ty {
                        key_mentions = true;
                    }
                });
                if key_mentions {
                    return false;
                }
            }
            if let Some(&val_ty) = args.get(1) {
                stack.push((val_ty, under_ref));
            }
            continue;
        }
        let enters_ref_or_seq =
            matches!(
                desc.kind,
                TypeKind::RawPointer { .. }
                    | TypeKind::Slice { .. }
                    | TypeKind::Array { .. }
                    | TypeKind::Opaque
                    | TypeKind::Foreign(_)
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Closure { .. }
                    | TypeKind::FnDef { .. }
                    | TypeKind::FnPtr { .. }
            ) || matches!(
                desc.candidate(),
                RepresentationCandidate::Box
                    | RepresentationCandidate::Rc
                    | RepresentationCandidate::Arc
            ) || matches!(
                desc.boundary_kind(),
                mires_object::jir::types::BoundaryKind::StdHashSet
                    | mires_object::jir::types::BoundaryKind::HostHashSet
                    | mires_object::jir::types::BoundaryKind::BTreeSet
            ) || crate::analysis::heap::is_unsafe_cell_descriptor(desc, interns);
        let next_under_ref = under_ref || enters_ref_or_seq;
        let child_mode =
            if matches!(desc.kind, TypeKind::Adt { .. }) && !adt_may_type_erase_args(types, desc) {
                ChildTypeMode::Structural
            } else {
                ChildTypeMode::Full
            };
        for_each_child_type(desc, Some(interns), child_mode, |child| {
            stack.push((child, next_under_ref));
        });
    }
    true
}

fn repr_body_semantic_allows_opaque_vec(semantic: Option<BodySemantic>) -> bool {
    match semantic {
        None | Some(BodySemantic::Ordinary) => true,
        Some(BodySemantic::Standard(op)) => !matches!(
            op,
            StandardOperation::RcFromVec
                | StandardOperation::RcFromSliceCopy
                | StandardOperation::RcMakeMut
                | StandardOperation::BTreeMapClone
                | StandardOperation::BoxDrop
                | StandardOperation::RcDrop
                | StandardOperation::VecDrop
        ),
        Some(
            BodySemantic::DropGlue { .. }
            | BodySemantic::StdContainerDrop
            | BodySemantic::PanicImpl
            | BodySemantic::JsExport
            | BodySemantic::JsExportOut
            | BodySemantic::JsExportUnchecked
            | BodySemantic::JsMarshalToJs
            | BodySemantic::JsMarshalFromJs
            | BodySemantic::JsCodecToJs
            | BodySemantic::JsCodecFromJs,
        ) => false,
    }
}

/// Audits live `repr_bodies` items with SoA-aware precision:
/// - Inert stubs (`[]`, `[return;]`, constant-Error traps) never taint any candidate.
/// - Non-exported, non-root active `repr_bodies` that never access `.buf` (and contain no raw JS)
///   are accepted as opaque-value-safe for any candidate `T` appearing strictly inside
///   `Vec<T, Global>` (e.g. `HashMap<ClientID, Vec<Struct>>`, `RefCell<Store>`, `Rc<Graph>`).
/// - All other active `repr_bodies` mentions disqualify the mentioned candidate fail-closed.
///
/// Returns `None` if an active `repr_body` lacks inspectable JIR metadata (caller clears all).
fn audit_repr_bodies_for_soa<'a, F: std::borrow::Borrow<Func>, V: ReprBodyAudit>(
    inputs: SoaAuditInputs<'a, F, V>,
    debug: bool,
    state: &mut CandidateSet,
) -> Option<HashMap<&'a str, BTreeSet<TypeId>>> {
    let mut repr_opaque_ok_fns: HashMap<&'a str, BTreeSet<TypeId>> = HashMap::new();
    for name in inputs.effective_live {
        if state.candidates.is_empty() {
            break;
        }
        let Some(repr_body) = inputs.repr_bodies.get(name) else {
            continue;
        };
        let Some(item) = inputs.table.get(name) else {
            continue;
        };
        if repr_body.is_inert_stub() && !is_root_or_js_boundary_item(item, inputs.opts) {
            continue;
        }
        let Some(interns) = item.jir.interns() else {
            if debug {
                eprintln!("[soa] CLEAR ALL: repr_body lacks interns ({name})");
            }
            return None;
        };
        let (root_tys, sig_tys): (Vec<TypeId>, Option<Vec<TypeId>>) =
            if let Some(body) = item.jir.body() {
                let sig = match body {
                    mires_object::jir::semantic::Body::Function(fn_body) => {
                        let mut s = fn_body.signature.arguments.clone();
                        s.push(fn_body.signature.result);
                        Some(s)
                    }
                    mires_object::jir::semantic::Body::Static(_)
                    | mires_object::jir::semantic::Body::Vtable(_) => None,
                };
                (body_mentioned_types(body).into_iter().collect(), sig)
            } else if let Some(Ok(func)) = inputs.funcs.get(name) {
                let f = func.borrow();
                let mut sig = f.sig.arguments.clone();
                sig.push(f.sig.result);
                (func_referenced_types(f).into_iter().collect(), Some(sig))
            } else {
                if debug {
                    eprintln!("[soa] CLEAR ALL: repr_body lacks body/func metadata ({name})");
                }
                return None;
            };
        let types = &interns.types;
        let mut mentioned = BTreeSet::new();
        for &ty in &root_tys {
            collect_any_soa_mentions(types, ty, &state.candidates, &mut mentioned);
        }
        if mentioned.is_empty() {
            continue;
        }
        let boundary_item = is_root_or_js_boundary_item(item, inputs.opts);
        let body_structurally_opaque = !boundary_item
            && !repr_body.accesses_buf_prop()
            && repr_body.referenced_idents().is_some()
            && repr_body_semantic_allows_opaque_vec(item.jir.semantic());

        // For by-value signature acceptance (e.g. `HashMap<K, T>::insert` / `remove`), ensure the
        // `NativeBody` does not call any table function whose own signature takes `&T`/`*mut T`
        // (such as `T::clone(&T)` or `drop_in_place::<T>(*mut T)`), since a `NativeBody` passes
        // canonical JS objects rather than SoA `{ $b, $o }` pointers.
        let calls_ref_taking_table_fn = |cand_ty: TypeId| -> bool {
            let Some(idents) = repr_body.referenced_idents() else {
                return true;
            };
            idents.iter().any(|ident| {
                if ident.as_str() == name.as_str() {
                    return false;
                }
                let Some(callee_item) = inputs.table.get(ident.as_str()) else {
                    return false;
                };
                let Some(callee_interns) = callee_item.jir.interns() else {
                    return true;
                };
                let callee_sig: Vec<TypeId> = if let Some(b) = callee_item.jir.body() {
                    match b {
                        mires_object::jir::semantic::Body::Function(fn_body) => {
                            let mut s = fn_body.signature.arguments.clone();
                            s.push(fn_body.signature.result);
                            s
                        }
                        mires_object::jir::semantic::Body::Static(_)
                        | mires_object::jir::semantic::Body::Vtable(_) => return true,
                    }
                } else if let Some(Ok(f)) = inputs.funcs.get(ident.as_str()) {
                    let f = f.borrow();
                    let mut s = f.sig.arguments.clone();
                    s.push(f.sig.result);
                    s
                } else {
                    return true;
                };
                !is_opaque_vec_or_by_value_sig_only(
                    &callee_interns.types,
                    callee_interns,
                    &callee_sig,
                    cand_ty,
                )
            })
        };

        let mut safe_for_this_fn = BTreeSet::new();
        for cand_ty in mentioned {
            let opaque_vec_only = body_structurally_opaque
                && is_opaque_vec_container_only(types, interns, &root_tys, cand_ty);
            let opaque_by_val_sig = body_structurally_opaque
                && sig_tys.as_deref().is_some_and(|sig| {
                    is_opaque_vec_or_by_value_sig_only(types, interns, sig, cand_ty)
                })
                && !calls_ref_taking_table_fn(cand_ty);
            if opaque_vec_only || opaque_by_val_sig {
                safe_for_this_fn.insert(cand_ty);
            } else {
                if debug {
                    eprintln!("[soa] disqualify {:?} (repr_body in {})", cand_ty, name);
                }
                state.disqualify(cand_ty);
            }
        }
        if !safe_for_this_fn.is_empty() {
            repr_opaque_ok_fns.insert(name.as_str(), safe_for_this_fn);
        }
    }
    Some(repr_opaque_ok_fns)
}

struct SoaDeadHelperCx<'a, 'b, F, V> {
    input: SoaAuditInputs<'a, F, V>,
    op_policy: InterceptedOpPolicy,
    fn_items: &'b [(&'a JsName, &'a Func, &'a Interns, usize)],
    fn_lookup: &'b HashMap<&'a str, (&'a Func, &'a Interns)>,
    candidates: &'b BTreeMap<TypeId, CandidateShape>,
    soa_noop_drop_fns: &'b BTreeMap<JsName, TypeId>,
    candidate_intercepted_methods: &'b BTreeMap<JsName, TypeId>,
    debug: bool,
}

/// Expands outgoing non-intercepted symbol references from one post-O JIR-R function for dead
/// SoA drop/method pruning, skipping calls to SoA-intercepted `Vec` methods on candidate `Vec<T>`
/// and drops targeting candidate drop-free `T`/`[T]`/`Vec<T>`/`Box<[T]>` or `soa_noop_drop_fns`.
fn expand_soa_non_intercepted_refs<F, V>(
    cx: &SoaDeadHelperCx<'_, '_, F, V>,
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    vtables: &BTreeMap<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>), &JsName>,
    policy: PostOFuncRefPolicy<'_>,
    enqueue: &mut impl FnMut(&str),
) {
    let candidates = cx.candidates;
    let soa_noop_drop_fns = cx.soa_noop_drop_fns;
    let mut intercepted_callees: HashSet<&str> = HashSet::new();
    let types = &interns.types;
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic: CallSemantic::Standard(std_op),
                    args,
                    ..
                } if is_soa_intercepted_vec_method_op(*std_op) => {
                    if let Some(vt) = call_vec_ty(func, types, op, *std_op, args) {
                        if let Some(elem_ty) = is_soa_vec(types, vt, candidates) {
                            let resize_ok = *std_op != StandardOperation::VecResize
                                || candidates
                                    .get(&elem_ty)
                                    .is_some_and(|s| s.supports_soa_vec_resize(types));
                            if resize_ok {
                                if let Some(s) = interns.str(*link_name) {
                                    intercepted_callees.insert(s);
                                }
                            }
                        }
                    }
                }
                OpKind::Drop {
                    root,
                    path,
                    glue: DropGlue::Direct(target),
                } => {
                    if let Some(s) = interns.str(target.link_name) {
                        if soa_noop_drop_fns.contains_key(s)
                            || place_final_ty(func, types, *root, path).is_some_and(|ty| {
                                is_soa_drop_target(types, ty, candidates).is_some()
                            })
                        {
                            intercepted_callees.insert(s);
                        }
                    }
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }
    if intercepted_callees.is_empty() {
        expand_post_o_func_refs(item, func, interns, vtables, policy, enqueue);
        return;
    }

    // Re-check whether any symbol in `intercepted_callees` is ALSO referenced non-interceptedly
    // inside `func` (e.g. as an ordinary call or function-pointer constant).
    let mut non_intercepted_refs: HashSet<&str> = HashSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic,
                    args,
                    ..
                } => {
                    let is_intercepted = matches!(
                        semantic,
                        CallSemantic::Standard(std_op)
                            if is_soa_intercepted_vec_method_op(*std_op)
                                && call_vec_ty(func, types, op, *std_op, args)
                                    .and_then(|vt| is_soa_vec(types, vt, candidates))
                                    .is_some_and(|elem_ty| {
                                        *std_op != StandardOperation::VecResize
                                            || candidates
                                                .get(&elem_ty)
                                                .is_some_and(|s| s.supports_soa_vec_resize(types))
                                    })
                    );
                    if !is_intercepted {
                        if let Some(s) = interns.str(*link_name) {
                            non_intercepted_refs.insert(s);
                        }
                    }
                }
                OpKind::Const(tree) => {
                    collect_const_fn_names(tree, interns, &mut non_intercepted_refs);
                }
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
    }

    expand_post_o_func_refs(item, func, interns, vtables, policy, &mut |sym| {
        if !intercepted_callees.contains(sym) || non_intercepted_refs.contains(sym) {
            enqueue(sym);
        }
    });
}

fn collect_const_fn_names<'a>(tree: &ConstTree, interns: &'a Interns, out: &mut HashSet<&'a str>) {
    let mut stack = vec![tree];
    while let Some(cur) = stack.pop() {
        match cur {
            ConstTree::Global {
                target: GlobalReference::Function(target),
                ..
            } => {
                if let Some(s) = interns.str(target.link_name) {
                    out.insert(s);
                }
            }
            ConstTree::Aggregate(subs)
            | ConstTree::ConstSlot { elements: subs, .. }
            | ConstTree::Variant { fields: subs, .. }
            | ConstTree::Slice(subs) => stack.extend(subs.iter()),
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::Global {
                target: GlobalReference::Static(_) | GlobalReference::Type(_),
                ..
            }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. }
            | ConstTree::Dyn { .. } => {}
        }
    }
}

/// Identifies (1) intercepted stdlib `Vec` method bodies (`VecClear`/`VecTruncate`/
/// `VecSwapRemove`/`VecResize`/`VecAsSlice`) that are never called non-interceptedly, and
/// (2) pure dealloc-only helper callees (e.g. `RawVec::deallocate`) reachable ONLY from
/// `soa_noop_drop_fns` or dead intercepted `Vec` methods.
fn collect_dead_soa_helpers<'a, F: std::borrow::Borrow<Func>, V: ReprBodyAudit>(
    cx: &SoaDeadHelperCx<'a, '_, F, V>,
) -> (BTreeMap<JsName, TypeId>, HashSet<&'a str>) {
    let SoaDeadHelperCx {
        input,
        op_policy,
        fn_items,
        fn_lookup,
        soa_noop_drop_fns,
        candidate_intercepted_methods,
        debug,
        ..
    } = *cx;
    let mut dead_intercepted_methods: BTreeMap<JsName, TypeId> = BTreeMap::new();
    let mut dead_dealloc_helpers: HashSet<&'a str> = HashSet::new();
    if soa_noop_drop_fns.is_empty() && candidate_intercepted_methods.is_empty() {
        return (dead_intercepted_methods, dead_dealloc_helpers);
    }

    let policy = PostOFuncRefPolicy::Soa {
        heap: input.heap,
        op_policy,
    };
    let vtables = build_vtable_ref_map(input.table);
    let mut called_by_non_noop: HashSet<&'a str> = HashSet::new();
    for name in input.effective_live {
        if soa_noop_drop_fns.contains_key(name) || candidate_intercepted_methods.contains_key(name)
        {
            continue;
        }
        if let Some(item) = input.table.get(name) {
            if item.linkage.is_root()
                || item.linkage.is_exported()
                || input.opts.roots().iter().any(|r| r == name.as_str())
            {
                called_by_non_noop.insert(name.as_str());
            }
        }
        if let Some(repr_body) = input.repr_bodies.get(name) {
            if !repr_body.is_inert_stub() {
                if let Some(idents) = repr_body.referenced_idents() {
                    for id in idents {
                        if let Some(k) = input.effective_live.get(id.as_str()) {
                            called_by_non_noop.insert(k.as_str());
                        }
                    }
                } else if let Some(item) = input.table.get(name) {
                    for r in &item.refs {
                        if let Some(k) = input.effective_live.get(r.as_str()) {
                            called_by_non_noop.insert(k.as_str());
                        }
                    }
                }
            }
            continue;
        }
        let Some(item) = input.table.get(name) else {
            continue;
        };
        let mut note = |sym: &str| {
            if let Some(k) = input.effective_live.get(sym) {
                called_by_non_noop.insert(k.as_str());
            }
        };
        if item.kind == ItemKind::Fn {
            if let (Some(Ok(func)), Some(interns)) = (input.funcs.get(name), item.jir.interns()) {
                expand_soa_non_intercepted_refs(
                    cx,
                    item,
                    func.borrow(),
                    interns,
                    &vtables,
                    policy,
                    &mut note,
                );
                continue;
            }
        }
        expand_non_fn_or_fallback_refs(item, &mut note);
    }

    let mut work: Vec<&'a str> = called_by_non_noop.iter().copied().collect();
    while let Some(cur) = work.pop() {
        if soa_noop_drop_fns.contains_key(cur) {
            continue;
        }
        if let (Some(item), Some(&(func, interns))) = (input.table.get(cur), fn_lookup.get(cur)) {
            let mut note = |sym: &str| {
                if let Some(k) = input.effective_live.get(sym) {
                    if called_by_non_noop.insert(k.as_str()) {
                        work.push(k.as_str());
                    }
                }
            };
            expand_soa_non_intercepted_refs(cx, item, func, interns, &vtables, policy, &mut note);
        }
    }

    for (name, &elem_ty) in candidate_intercepted_methods {
        if !called_by_non_noop.contains(name.as_str()) {
            dead_intercepted_methods.insert(name.clone(), elem_ty);
        }
    }

    let mut checker = DeallocBodyChecker::new(
        input.table,
        fn_lookup,
        soa_noop_drop_fns,
        input.repr_bodies,
        debug,
    );
    for &(name, func, interns, _) in fn_items {
        if !soa_noop_drop_fns.contains_key(name)
            && !dead_intercepted_methods.contains_key(name)
            && !called_by_non_noop.contains(name.as_str())
            && checker.check_root(func, interns, name.as_str())
        {
            dead_dealloc_helpers.insert(name.as_str());
        }
    }
    (dead_intercepted_methods, dead_dealloc_helpers)
}

/// Phase 2: whole-program fail-closed audit across every effective-live item, with optional
/// [`PodFlatPlan`] exclusions threaded into cross-crate consistency checks.
#[expect(
    clippy::too_many_lines,
    reason = "sequentially executes the SoA whole-program audit, fixed-point pruning, and U32->SmiU32 promotion phases over shared state"
)]
pub(super) fn audit_live_items_with_pod_flat<F: std::borrow::Borrow<Func>, V: ReprBodyAudit>(
    inputs: SoaAuditInputs<'_, F, V>,
    state: &mut CandidateSet,
) {
    let SoaAuditInputs {
        table,
        funcs,
        repr_bodies,
        effective_live,
        opts,
        heap,
        pod_flat,
        ram_cache,
        digests,
    } = inputs;
    let debug = soa_debug();

    // 2a. Whole-program item-boundary audit via shared `TypeEscapeAudit` (exports, roots,
    //     imports, vtables, boundary statics, declined functions, missing interns).
    //     `repr_bodies` are skipped here and audited immediately below by `audit_repr_bodies_for_soa`
    //     so inert `[return;]` drop stubs and opaque `Vec<T>`-value containers (`HashMap<K, Vec<T>>`,
    //     `RefCell<Store>`, `Rc<Graph>`) do not falsely taint `T` with `UNLOWERED_REF`.
    let boundary_audit = match audit_post_ssa_boundaries_with_repr(
        table,
        funcs,
        repr_bodies,
        effective_live,
        opts,
        is_synthesized_opaque,
        |_| true,
    ) {
        PostSsaBoundaryAudit::Complete(audit) => audit,
        PostSsaBoundaryAudit::OpaqueItem { item, reason } => {
            if debug {
                eprintln!("[soa] CLEAR ALL: {reason} ({item})");
            }
            state.candidates.clear();
            return;
        }
    };
    let boundary_flagged: Vec<TypeId> = state
        .candidates
        .keys()
        .copied()
        .filter(|&ty| boundary_audit.is_soa_boundary_disqualified(ty))
        .collect();
    for ty in boundary_flagged {
        if debug {
            eprintln!(
                "[soa] disqualify {:?} (boundary audit: {:?})",
                ty,
                boundary_audit.flags(ty)
            );
        }
        state.disqualify(ty);
    }
    if state.candidates.is_empty() {
        return;
    }

    let Some(mut repr_opaque_ok_fns) = audit_repr_bodies_for_soa(inputs, debug, state) else {
        state.candidates.clear();
        return;
    };
    if state.candidates.is_empty() {
        return;
    }

    // 2b. Audit internal `Static` initializers and collect eligible live functions + unique
    //     `Interns` universes in deterministic `effective_live` order.
    let op_policy = InterceptedOpPolicy::from_heap(heap, heap.fat_str());
    let CollectedLiveAuditItems {
        universes,
        slice_sort_fns,
        fn_items,
    } = collect_live_audit_items(inputs, op_policy, state);
    if state.candidates.is_empty() {
        return;
    }

    // 2c. Cross-crate shape consistency check once per unique `Interns` universe.
    check_universe_shape_consistency(&universes, heap, pod_flat, debug, state);
    if state.candidates.is_empty() {
        return;
    }

    // 2d. Disqualify any candidate whose container/slice/array/pointer representation appears in
    //     `SliceSort` / `SliceSortCmp` bodies. By-value `T` (e.g. an unrelated `(usize, usize)`
    //     local inside a sort of `&mut [Other]`) keeps its canonical JS tuple/object shape.
    for (name, func, types) in slice_sort_fns {
        state.disqualify_func_container_or_ptr_mentions(name, func, types, "slice_sort_body");
        if state.candidates.is_empty() {
            return;
        }
    }

    // 2e. Audit live vtables before per-function auditing so `RCallee::Virtual` &
    //     `DropGlue::Dynamic` only ever dispatch into audited SoA-lowered bodies.
    //     Inert `repr_bodies` stubs execute zero reads/writes of arguments, so calling or
    //     dispatching to them through a vtable is also safe.
    let mut direct_ok_fns: HashSet<&str> =
        fn_items.iter().map(|&(name, ..)| name.as_str()).collect();
    for (name, body) in repr_bodies {
        if effective_live.contains(name) && body.is_inert_stub() {
            direct_ok_fns.insert(name.as_str());
        }
    }

    // Verify that every table symbol called by an opaque-safe `repr_body` is itself audited
    // (`direct_ok_fns`) or opaque-safe (fail closed otherwise).
    if !repr_opaque_ok_fns.is_empty() {
        let opaque_names: Vec<&str> = repr_opaque_ok_fns.keys().copied().collect();
        for name_str in opaque_names {
            let Some(body) = repr_bodies.get(name_str) else {
                continue;
            };
            let callees_ok = body.referenced_idents().is_some_and(|idents| {
                idents.iter().all(|id| {
                    !table.contains_key(id.as_str())
                        || direct_ok_fns.contains(id.as_str())
                        || repr_opaque_ok_fns.contains_key(id.as_str())
                })
            });
            if !callees_ok {
                if let Some(cands) = repr_opaque_ok_fns.remove(name_str) {
                    for ty in cands {
                        if debug {
                            eprintln!(
                                "[soa] disqualify {:?} (opaque repr_body {} calls non-audited symbol)",
                                ty, name_str
                            );
                        }
                        state.disqualify(ty);
                    }
                }
            }
        }
        if state.candidates.is_empty() {
            return;
        }
    }

    let fn_lookup: HashMap<&str, (&Func, &Interns)> = fn_items
        .iter()
        .map(|&(name, func, interns, _)| (name.as_str(), (func, interns)))
        .collect();

    audit_vtable_items(
        table,
        inputs.funcs,
        effective_live,
        &direct_ok_fns,
        debug,
        state,
    );
    if state.candidates.is_empty() {
        return;
    }

    // 2f. Precompute per-universe candidate-mentioning `TypeId` sets once per unique `Interns`,
    //     filter to functions that can actually reference a candidate, and audit them in parallel.
    let universe_touching: Vec<HashSet<TypeId>> = if universes.len() >= 4 {
        crate::par::map(&universes, |&(interns, _)| {
            compute_candidate_mentioning_types(interns, &state.candidates)
        })
    } else {
        universes
            .iter()
            .map(|&(interns, _)| compute_candidate_mentioning_types(interns, &state.candidates))
            .collect()
    };

    let mut soa_noop_drop_fns: BTreeMap<JsName, TypeId> = BTreeMap::new();
    let mut candidate_intercepted_methods: BTreeMap<JsName, TypeId> = BTreeMap::new();
    for &(name, func, interns, _) in &fn_items {
        let Some(item) = table.get(name) else {
            continue;
        };
        if let Some(elem_ty) = is_soa_noop_drop_fn(
            item,
            func,
            interns,
            table,
            &fn_lookup,
            repr_bodies,
            &state.candidates,
        ) {
            soa_noop_drop_fns.insert(name.clone(), elem_ty);
            continue;
        }
        if !item.linkage.is_exported()
            && !item.linkage.is_root()
            && !opts.roots().iter().any(|r| r == name.as_str())
        {
            if let Some(BodySemantic::Standard(std_op)) = item.jir.semantic() {
                if is_soa_intercepted_vec_method_op(std_op) {
                    if let Some(&arg0) = func.sig.arguments.first() {
                        if let Some(vt) = value::pointee_of(&interns.types, arg0) {
                            if let Some(elem_ty) = is_soa_vec(&interns.types, vt, &state.candidates)
                            {
                                let resize_ok = std_op != StandardOperation::VecResize
                                    || state
                                        .candidates
                                        .get(&elem_ty)
                                        .is_some_and(|s| s.supports_soa_vec_resize(&interns.types));
                                if resize_ok {
                                    candidate_intercepted_methods.insert(name.clone(), elem_ty);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let (dead_intercepted_methods, dead_dealloc_helpers) =
        collect_dead_soa_helpers(&SoaDeadHelperCx {
            input: inputs,
            op_policy,
            fn_items: &fn_items,
            fn_lookup: &fn_lookup,
            candidates: &state.candidates,
            soa_noop_drop_fns: &soa_noop_drop_fns,
            candidate_intercepted_methods: &candidate_intercepted_methods,
            debug,
        });

    let mut skipped_by_owner: Vec<(&JsName, &Func, &Interns, usize, TypeId)> = Vec::new();
    let to_audit: Vec<(&JsName, &Func, &Interns, usize)> = fn_items
        .iter()
        .copied()
        .filter(|&(name, func, interns, u_idx)| {
            if let Some(&owner) = soa_noop_drop_fns
                .get(name)
                .or_else(|| dead_intercepted_methods.get(name))
            {
                if func_may_touch_soa_candidates(func, &universe_touching[u_idx]) {
                    skipped_by_owner.push((name, func, interns, u_idx, owner));
                }
                return false;
            }
            !dead_dealloc_helpers.contains(name.as_str())
                && func_may_touch_soa_candidates(func, &universe_touching[u_idx])
        })
        .collect();
    state.noop_drop_fns = soa_noop_drop_fns;

    let mut merged = SoaFuncAuditOutcome::default();
    if !to_audit.is_empty() {
        let candidates_snap = &state.candidates;
        let per_fn_outcomes: Vec<SoaFuncAuditOutcome> = if let (Some(cache), Some(d)) =
            (ram_cache, digests)
        {
            if !debug {
                use crate::link::thin_lto::stage2::post_o_cache::{
                    combine_hash, CachedDelta, CachedDepFnScan,
                };
                use mires_object::jir::hash::Hash128;
                use std::sync::Arc;

                let env_hash = compute_soa_fn_audit_env_digest(
                    table,
                    op_policy,
                    candidates_snap,
                    &direct_ok_fns,
                    &repr_opaque_ok_fns,
                );
                let keys: Vec<Option<Hash128>> = to_audit
                    .iter()
                    .map(|&(name, _, _, _)| {
                        d.exact_of(name)
                            .map(|fh| combine_hash(b"mires.soa.fn.v2\0", fh, env_hash))
                    })
                    .collect();
                let probe_keys: Vec<Hash128> = keys.iter().copied().flatten().collect();
                let cached_hits = cache.get_soa_fn_batch(&probe_keys);
                let mut hit_iter = cached_hits.into_iter();
                let mut misses: Vec<(usize, Option<Hash128>)> = Vec::new();
                for (idx, key_opt) in keys.into_iter().enumerate() {
                    let hit = key_opt.and_then(|_| hit_iter.next().flatten());
                    match hit {
                        Some(CachedDelta::Empty) => {}
                        Some(CachedDelta::NonEmpty(entry)) if entry.deps_valid(&d.exact) => {
                            merged.merge_ref(&entry.value);
                        }
                        _ => misses.push((idx, key_opt)),
                    }
                }
                if !misses.is_empty() {
                    let audit_miss = |&(idx, key_opt): &(usize, Option<Hash128>)| {
                        let (name, func, interns, u_idx) = to_audit[idx];
                        let dep_callees = std::cell::RefCell::new(BTreeSet::new());
                        let outcome = SoaFuncAuditor {
                            fn_name: name,
                            func,
                            types: &interns.types,
                            interns,
                            table,
                            fn_lookup: &fn_lookup,
                            direct_ok_fns: &direct_ok_fns,
                            repr_opaque_ok_fns: &repr_opaque_ok_fns,
                            op_policy,
                            candidates: candidates_snap,
                            touching_types: &universe_touching[u_idx],
                            dep_callees: Some(&dep_callees),
                        }
                        .audit();
                        (key_opt, outcome, dep_callees.into_inner())
                    };
                    let scanned: Vec<(Option<Hash128>, SoaFuncAuditOutcome, BTreeSet<JsName>)> =
                        if misses.len() > 16 && crate::par::num_threads() > 1 {
                            crate::par::map(&misses, audit_miss)
                        } else {
                            misses.iter().map(audit_miss).collect()
                        };
                    let mut to_insert: Vec<(
                        Hash128,
                        CachedDelta<CachedDepFnScan<SoaFuncAuditOutcome>>,
                    )> = Vec::with_capacity(scanned.len());
                    for (key_opt, outcome, deps) in scanned {
                        let is_empty = outcome.is_empty();
                        if !is_empty {
                            merged.merge_ref(&outcome);
                        }
                        if let Some(k) = key_opt {
                            if is_empty && deps.is_empty() {
                                to_insert.push((k, CachedDelta::Empty));
                            } else {
                                let dep_pairs: Option<Vec<(JsName, Hash128)>> = deps
                                    .into_iter()
                                    .map(|dn| d.exact_of(&dn).map(|dh| (dn, dh)))
                                    .collect();
                                if let Some(dep_callees) = dep_pairs {
                                    to_insert.push((
                                        k,
                                        CachedDelta::NonEmpty(Arc::new(CachedDepFnScan {
                                            value: outcome,
                                            dep_callees,
                                        })),
                                    ));
                                }
                            }
                        }
                    }
                    if !to_insert.is_empty() {
                        cache.insert_soa_fn_batch(to_insert);
                    }
                }
                Vec::new()
            } else {
                let audit_one =
                    |&(name, func, interns, u_idx): &(&JsName, &Func, &Interns, usize)| {
                        SoaFuncAuditor {
                            fn_name: name,
                            func,
                            types: &interns.types,
                            interns,
                            table,
                            fn_lookup: &fn_lookup,
                            direct_ok_fns: &direct_ok_fns,
                            repr_opaque_ok_fns: &repr_opaque_ok_fns,
                            op_policy,
                            candidates: candidates_snap,
                            touching_types: &universe_touching[u_idx],
                            dep_callees: None,
                        }
                        .audit()
                    };
                if to_audit.len() > 16 {
                    crate::par::map(&to_audit, audit_one)
                } else {
                    to_audit.iter().map(audit_one).collect()
                }
            }
        } else {
            let audit_one = |&(name, func, interns, u_idx): &(&JsName, &Func, &Interns, usize)| {
                SoaFuncAuditor {
                    fn_name: name,
                    func,
                    types: &interns.types,
                    interns,
                    table,
                    fn_lookup: &fn_lookup,
                    direct_ok_fns: &direct_ok_fns,
                    repr_opaque_ok_fns: &repr_opaque_ok_fns,
                    op_policy,
                    candidates: candidates_snap,
                    touching_types: &universe_touching[u_idx],
                    dep_callees: None,
                }
                .audit()
            };
            if to_audit.len() > 16 {
                crate::par::map(&to_audit, audit_one)
            } else {
                to_audit.iter().map(audit_one).collect()
            }
        };

        for ty in std::mem::take(&mut merged.disqualified) {
            state.disqualify(ty);
        }
        for outcome in per_fn_outcomes {
            for ty in outcome.disqualified {
                state.disqualify(ty);
            }
            merged
                .non_from_array_arr_cands
                .extend(outcome.non_from_array_arr_cands);
            merged.const_array_cands.extend(outcome.const_array_cands);
            merged
                .zero_niche_col_view_blocked
                .extend(outcome.zero_niche_col_view_blocked);
            merged
                .zero_niche_raw_view_blocked
                .extend(outcome.zero_niche_raw_view_blocked);
        }
    }

    if state.candidates.is_empty() {
        return;
    }

    // Resolve escaping/raw `ZeroNicheU32` field views (demoting to `JsRef` when safe or
    // disqualifying fail-closed) BEFORE profitability so `has_js_ref_cols()` is exact.
    resolve_blocked_zero_niche_columns(&merged, debug, state);
    if state.candidates.is_empty() {
        return;
    }

    // 2g. Whole-program profitability filter: reject small-vector and loop-stack churn.
    filter_profitable_candidates(&fn_items, &to_audit, &universes, opts, state);
    if state.candidates.is_empty() {
        return;
    }

    // 2h. Cross-candidate soundness fixpoint for any skipped functions whose owner disqualified.
    audit_disqualified_owner_fallbacks(
        &skipped_by_owner,
        &universe_touching,
        table,
        &fn_lookup,
        &direct_ok_fns,
        &repr_opaque_ok_fns,
        op_policy,
        state,
        &mut merged,
    );
    resolve_blocked_zero_niche_columns(&merged, debug, state);
}

fn hash_soa_aggregate(h: &mut mires_object::jir::hash::Hasher128, agg: &SoaAggregate) {
    h.write(&agg.ty.0.to_le_bytes());
    match agg.kind {
        SoaAggregateKind::Struct => h.write(&[0]),
        SoaAggregateKind::Tuple { total_fields } => {
            h.write(&[1]);
            h.write(&(total_fields as u64).to_le_bytes());
        }
    }
    h.write(&(agg.children.len() as u64).to_le_bytes());
    for child in &agg.children {
        h.write(&child.field_idx.to_le_bytes());
        match &child.key {
            SoaFieldKey::TuplePos(p) => {
                h.write(&[0]);
                h.write(&p.to_le_bytes());
            }
            SoaFieldKey::StructProp(s) => {
                h.write(&[1]);
                h.write(&(s.len() as u64).to_le_bytes());
                h.write(s.as_bytes());
            }
        }
        h.write(&child.ty.0.to_le_bytes());
        match &child.kind {
            SoaChildKind::Leaf { col_idx } => {
                h.write(&[0]);
                h.write(&col_idx.as_u32().to_le_bytes());
            }
            SoaChildKind::Nested(sub) => {
                h.write(&[1]);
                hash_soa_aggregate(h, sub);
            }
        }
    }
}

fn compute_soa_fn_audit_env_digest(
    table: &BTreeMap<JsName, LinkItem>,
    op_policy: InterceptedOpPolicy,
    candidates: &BTreeMap<TypeId, CandidateShape>,
    direct_ok_fns: &HashSet<&str>,
    repr_opaque_ok_fns: &HashMap<&str, BTreeSet<TypeId>>,
) -> mires_object::jir::hash::Hash128 {
    use mires_object::jir::hash::Hasher128;

    let mut h = Hasher128::new();
    h.write(b"mires.soa.fn_env.v1\0");
    h.write(&[
        u8::from(op_policy.typed_heap()),
        u8::from(op_policy.native_string()),
        u8::from(op_policy.native_vec()),
        u8::from(op_policy.fat_str()),
        u8::from(op_policy.rc_alloc_slice()),
        u8::from(op_policy.skip_fast_str_hooks()),
    ]);
    h.write(&(candidates.len() as u64).to_le_bytes());
    for (&ty, shape) in candidates {
        h.write(&ty.0.to_le_bytes());
        h.write(&shape.elem_ty.0.to_le_bytes());
        h.write(&shape.elem_size.get().to_le_bytes());
        hash_soa_aggregate(&mut h, &shape.root);
        h.write(&(shape.fields.len() as u64).to_le_bytes());
        for f in &shape.fields {
            h.write(&(f.field_path.len() as u64).to_le_bytes());
            for &fi in &f.field_path {
                h.write(&fi.to_le_bytes());
            }
            h.write(&f.ty.0.to_le_bytes());
            h.write(&[
                f.scalar as u8,
                u8::from(f.is_heap_smi_u32),
                u8::from(f.null_zeroed),
            ]);
            match f.non_zero_zeroed {
                Some(v) => {
                    h.write(&[1]);
                    h.write(&v.to_le_bytes());
                }
                None => h.write(&[0]),
            }
        }
    }
    let mut sorted_direct: Vec<&str> = direct_ok_fns.iter().copied().collect();
    sorted_direct.sort_unstable();
    h.write(&(sorted_direct.len() as u64).to_le_bytes());
    for s in sorted_direct {
        h.write(&(s.len() as u64).to_le_bytes());
        h.write(s.as_bytes());
    }
    let mut sorted_opaque: Vec<(&str, &BTreeSet<TypeId>)> =
        repr_opaque_ok_fns.iter().map(|(&k, v)| (k, v)).collect();
    sorted_opaque.sort_unstable_by_key(|(k, _)| *k);
    h.write(&(sorted_opaque.len() as u64).to_le_bytes());
    for (k, set) in sorted_opaque {
        h.write(&(k.len() as u64).to_le_bytes());
        h.write(k.as_bytes());
        h.write(&(set.len() as u64).to_le_bytes());
        for &ty in set {
            h.write(&ty.0.to_le_bytes());
        }
    }
    // Hash any `table` items with intercepted native-vec `StandardOperation`s whose metadata
    // `audit_const_tree_with_arrays` inspects directly from `table`.
    for (name, item) in table {
        if reach::item_standard_op(item).is_some_and(|op| {
            op_policy.is_intercepted_native_vec(op) || is_soa_intercepted_vec_method_op(op)
        }) {
            h.write(&[1]);
            h.write(&(name.as_str().len() as u64).to_le_bytes());
            h.write(name.as_str().as_bytes());
            if let Some(body) = item.jir.body() {
                let mut tys: Vec<TypeId> = body_mentioned_types(body).into_iter().collect();
                tys.sort_unstable();
                tys.dedup();
                h.write(&[1]);
                h.write(&(tys.len() as u64).to_le_bytes());
                for ty in tys {
                    h.write(&ty.0.to_le_bytes());
                }
            } else {
                h.write(&[0]);
            }
        }
    }
    h.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal fixpoint helper borrowing Phase 2 audit tables directly"
)]
fn audit_disqualified_owner_fallbacks(
    skipped_by_owner: &[(&JsName, &Func, &Interns, usize, TypeId)],
    universe_touching: &[HashSet<TypeId>],
    table: &BTreeMap<JsName, LinkItem>,
    fn_lookup: &HashMap<&str, (&Func, &Interns)>,
    direct_ok_fns: &HashSet<&str>,
    repr_opaque_ok_fns: &HashMap<&str, BTreeSet<TypeId>>,
    op_policy: InterceptedOpPolicy,
    state: &mut CandidateSet,
    merged: &mut SoaFuncAuditOutcome,
) {
    if skipped_by_owner.is_empty() {
        return;
    }
    let mut audited_skipped: HashSet<&str> = HashSet::new();
    loop {
        let pending: Vec<(&JsName, &Func, &Interns, usize)> = skipped_by_owner
            .iter()
            .filter(|&&(name, _, _, _, owner)| {
                !state.candidates.contains_key(&owner) && !audited_skipped.contains(name.as_str())
            })
            .map(|&(name, func, interns, u_idx, _)| (name, func, interns, u_idx))
            .collect();
        if pending.is_empty() || state.candidates.is_empty() {
            break;
        }
        let mut newly_disqualified = Vec::new();
        for (name, func, interns, u_idx) in pending {
            audited_skipped.insert(name.as_str());
            let outcome = SoaFuncAuditor {
                fn_name: name,
                func,
                types: &interns.types,
                interns,
                table,
                fn_lookup,
                direct_ok_fns,
                repr_opaque_ok_fns,
                op_policy,
                candidates: &state.candidates,
                touching_types: &universe_touching[u_idx],
                dep_callees: None,
            }
            .audit();
            newly_disqualified.extend(outcome.disqualified);
            merged
                .non_from_array_arr_cands
                .extend(outcome.non_from_array_arr_cands);
            merged.const_array_cands.extend(outcome.const_array_cands);
            merged
                .zero_niche_col_view_blocked
                .extend(outcome.zero_niche_col_view_blocked);
            merged
                .zero_niche_raw_view_blocked
                .extend(outcome.zero_niche_raw_view_blocked);
        }
        if newly_disqualified.is_empty() {
            break;
        }
        for ty in newly_disqualified {
            state.disqualify(ty);
        }
    }
}

/// Resolves any `ZeroNicheU32` column whose field borrow escaped or used `RawView`: demotes the
/// column cleanly to `SoaScalar::JsRef` (`null_zeroed = true`) when no raw view, fixed `[T; N]`
/// array, or const `[T; N]` array conflicts and at least one other TypedArray column remains;
/// otherwise disqualifies the candidate fail-closed.
fn resolve_blocked_zero_niche_columns(
    merged: &SoaFuncAuditOutcome,
    debug: bool,
    state: &mut CandidateSet,
) {
    if merged.zero_niche_col_view_blocked.is_empty() {
        return;
    }
    let mut to_disqualify = BTreeSet::new();
    for &(elem_ty, col_idx) in &merged.zero_niche_col_view_blocked {
        let Some(shape) = state.candidates.get_mut(&elem_ty) else {
            continue;
        };
        if shape
            .fields
            .get(col_idx)
            .is_none_or(|f| f.scalar != SoaScalar::ZeroNicheU32)
        {
            continue;
        }
        let can_demote = !merged
            .zero_niche_raw_view_blocked
            .contains(&(elem_ty, col_idx))
            && !merged.non_from_array_arr_cands.contains(&elem_ty)
            && !merged.const_array_cands.contains(&elem_ty)
            && shape
                .fields
                .iter_enumerated()
                .any(|(ci, f)| ci != col_idx && !f.scalar.is_js_ref());
        let field = &mut shape.fields[col_idx];
        if can_demote {
            if debug {
                eprintln!(
                    "[soa] demote {:?}.{} ZeroNicheU32 -> JsRef (escaping field view)",
                    elem_ty, field.col_name
                );
            }
            field.scalar = SoaScalar::JsRef;
            field.null_zeroed = true;
        } else {
            if debug {
                eprintln!(
                    "[soa] disqualify {:?} (ZeroNicheU32 field view blocked on {})",
                    elem_ty, field.col_name
                );
            }
            to_disqualify.insert(elem_ty);
        }
    }
    for ty in to_disqualify {
        state.disqualify(ty);
    }
}

fn audit_vtable_items<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    effective_live: &BTreeSet<JsName>,
    direct_ok_fns: &HashSet<&str>,
    debug: bool,
    state: &mut CandidateSet,
) {
    let mut to_disqualify: BTreeSet<TypeId> = BTreeSet::new();
    for name in effective_live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Vtable {
            continue;
        }
        let (Some(Body::Vtable(vb)), Some(interns)) = (item.jir.body(), item.jir.interns()) else {
            if debug {
                eprintln!("[soa] CLEAR ALL: vtable {name} missing Vtable body or interns");
            }
            state.candidates.clear();
            return;
        };
        let types = &interns.types;
        if let Some(t) = is_soa_elem(types, vb.concrete, &state.candidates)
            .or_else(|| is_soa_slice(types, vb.concrete, &state.candidates))
            .or_else(|| is_soa_vec(types, vb.concrete, &state.candidates))
            .or_else(|| is_soa_elem_ptr(types, vb.concrete, &state.candidates))
            .or_else(|| is_soa_slice_ptr(types, vb.concrete, &state.candidates))
        {
            if debug {
                eprintln!("[soa] disqualify {t:?} (direct vtable concrete in {name})");
            }
            to_disqualify.insert(t);
        }
        if let Some(desc) = types.get(types.peeled(vb.concrete)) {
            if desc.candidate() == RepresentationCandidate::Box {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if let Some(&inner) = args.first() {
                        if let Some(t) = is_soa_elem(types, inner, &state.candidates)
                            .or_else(|| is_soa_slice(types, inner, &state.candidates))
                        {
                            if debug {
                                eprintln!(
                                    "[soa] disqualify {t:?} (direct Box vtable concrete in {name})"
                                );
                            }
                            to_disqualify.insert(t);
                        }
                    }
                }
            }
        }

        let mut check_target = |link_name: StrId, slot_desc: &str| -> bool {
            let Some(target_str) = interns.str(link_name) else {
                return false;
            };
            if direct_ok_fns.contains(target_str) {
                return true;
            }
            if let Some(target_item) = table.get(target_str) {
                if let Some(tinterns) = target_item.jir.interns() {
                    let target_tys: Option<Vec<TypeId>> =
                        if let Some(tbody) = target_item.jir.body() {
                            Some(body_mentioned_types(tbody).into_iter().collect())
                        } else if let Some(Ok(tfunc)) = funcs.get(target_str) {
                            Some(func_referenced_types(tfunc.borrow()).into_iter().collect())
                        } else {
                            None
                        };
                    if let Some(target_tys) = target_tys {
                        let mut bad = BTreeSet::new();
                        for mty in target_tys {
                            collect_any_soa_mentions(
                                &tinterns.types,
                                mty,
                                &state.candidates,
                                &mut bad,
                            );
                        }
                        collect_any_soa_mentions(types, vb.concrete, &state.candidates, &mut bad);
                        for t in bad {
                            if debug {
                                eprintln!(
                                    "[soa] disqualify {t:?} (non-audited vtable {slot_desc} {target_str} in {name})"
                                );
                            }
                            to_disqualify.insert(t);
                        }
                        return true;
                    }
                }
            }
            false
        };

        if let Some(drop_ref) = &vb.drop_in_place {
            if !check_target(drop_ref.link_name, "drop") {
                if debug {
                    eprintln!("[soa] CLEAR ALL: opaque vtable drop in {name}");
                }
                state.candidates.clear();
                return;
            }
        }
        for m in &vb.methods {
            if let VtableMethod::Method(mref) = m {
                if !check_target(mref.link_name, "method") {
                    if debug {
                        eprintln!("[soa] CLEAR ALL: opaque vtable method in {name}");
                    }
                    state.candidates.clear();
                    return;
                }
            }
        }
    }
    for t in to_disqualify {
        state.disqualify(t);
    }
}

/// Phase 3: allocate collision-free helper names via [`NamePool`] and build [`SoaPlan`].
pub(super) fn assign_soa_layouts(
    table: &BTreeMap<JsName, LinkItem>,
    candidates: BTreeMap<TypeId, CandidateShape>,
    candidate_noop_drops: BTreeMap<JsName, TypeId>,
) -> SoaPlan {
    if soa_explain() {
        for (ty, shape) in &candidates {
            let fields_dbg: Vec<String> = shape
                .fields
                .iter()
                .map(|f| format!("{}:{:?}", f.col_name, f.scalar))
                .collect();
            eprintln!("[soa] SELECTED {:?}: [{}]", ty, fields_dbg.join(", "));
        }
    }

    let prefix = NamePool::from_table(table).alloc_unused_prefix("$__mires_soa_");
    let mut layouts = BTreeMap::new();
    for (idx, (elem_ty, shape)) in candidates.into_iter().enumerate() {
        let id = idx as u32;
        let elem_bytes = shape.elem_size.get();
        let min_cap: u64 = if elem_bytes == 1 {
            8
        } else if elem_bytes <= 1024 {
            4
        } else {
            1
        };
        let max_elems: u64 = 2_147_483_647u64 / elem_bytes;
        let layout = SoaLayout {
            elem_ty,
            root: shape.root,
            fields: SoaFields::from(shape.fields),
            elem_size: shape.elem_size,
            min_cap,
            max_elems,
            id,
            empty_name: JsName::new(format!("{prefix}e{id}")),
            alloc_name: JsName::new(format!("{prefix}alloc_{id}")),
            zeroed_name: JsName::new(format!("{prefix}zeroed_{id}")),
            grow_name: JsName::new(format!("{prefix}grow_{id}")),
            reserve_name: JsName::new(format!("{prefix}res_{id}")),
            try_reserve_name: JsName::new(format!("{prefix}try_res_{id}")),
            shrink_name: JsName::new(format!("{prefix}shrink_{id}")),
            copy_name: JsName::new(format!("{prefix}copy_{id}")),
        };
        layouts.insert(elem_ty, layout);
    }

    let noop_drop_fns: BTreeSet<JsName> = candidate_noop_drops
        .into_iter()
        .filter(|(_, elem_ty)| layouts.contains_key(elem_ty))
        .map(|(name, _)| name)
        .collect();
    SoaPlan::with_noop_drops(layouts, noop_drop_fns)
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy wrapper preserved for SoA unit tests without PodFlatPlan"
    )
)]
pub(super) fn extract_candidate_shape(
    types: &TypeTable,
    interns: &Interns,
    elem_ty: TypeId,
    heap: &HeapPlan,
) -> Option<CandidateShape> {
    extract_candidate_shape_with_pod_flat(
        types,
        interns,
        elem_ty,
        heap,
        None,
        &BTreeSet::new(),
        &BTreeSet::new(),
    )
}

pub(super) fn extract_candidate_shape_with_pod_flat(
    types: &TypeTable,
    interns: &Interns,
    elem_ty: TypeId,
    heap: &HeapPlan,
    pod_flat: Option<&PodFlatPlan>,
    noop_drop_types: &BTreeSet<TypeId>,
    noop_drop_dyn_principals: &BTreeSet<DefinitionId>,
) -> Option<CandidateShape> {
    if pod_flat.is_some_and(|pf| pf.contains(types, elem_ty)) {
        return None;
    }
    if heap.ptr_world().is_some() && !heap.type_is_free_of_non_rc_raw_alloc(types, elem_ty) {
        return None;
    }
    let desc = types.get(elem_ty)?;
    let elem_size = NonZeroU64::new(desc.layout.size()?)?;

    let mut extractor = AggregateExtractor {
        types,
        interns,
        heap,
        pod_flat,
        noop_drop_types,
        noop_drop_dyn_principals,
        cols: IndexVec::new(),
        path: Vec::new(),
        visiting: BTreeSet::new(),
    };
    let root = extractor.extract(elem_ty, 0)?;
    let fields = extractor.cols;

    if !(MIN_SOA_FIELDS..=MAX_SOA_FIELDS).contains(&fields.len())
        || !fields.iter().any(|f| !f.scalar.is_js_ref())
    {
        return None;
    }

    Some(CandidateShape {
        elem_ty,
        root,
        fields,
        elem_size,
    })
}

struct AggregateExtractor<'a> {
    types: &'a TypeTable,
    interns: &'a Interns,
    heap: &'a HeapPlan,
    pod_flat: Option<&'a PodFlatPlan>,
    noop_drop_types: &'a BTreeSet<TypeId>,
    noop_drop_dyn_principals: &'a BTreeSet<DefinitionId>,
    cols: IndexVec<SoaColIdx, SoaField>,
    path: Vec<u32>,
    visiting: BTreeSet<TypeId>,
}

impl AggregateExtractor<'_> {
    fn extract(&mut self, agg_ty: TypeId, depth: usize) -> Option<SoaAggregate> {
        if depth >= MAX_SOA_DEPTH
            || self
                .pod_flat
                .is_some_and(|pf| pf.contains(self.types, agg_ty))
            || !self.visiting.insert(agg_ty)
        {
            return None;
        }
        let desc = self.types.get(agg_ty)?;
        if !desc.layout.is_sized()
            || desc.layout.is_zst()
            || desc.layout.has_own_drop()
            || !is_coinductively_drop_free(
                self.types,
                agg_ty,
                self.heap,
                self.noop_drop_types,
                self.noop_drop_dyn_principals,
            )
            || !desc.js.is_indirect
            || desc.js.unsized_tail().is_some()
            || desc.js.transparent.is_some()
            || desc.js.crosses_transparent_union
            || desc.candidate().is_special_repr()
            || desc.iterator() != IteratorIdentity::None
            || desc.boundary_kind() != BoundaryKind::None
            || !matches!(desc.abi(), NominalAbi::Rust | NominalAbi::C)
            || descriptor_escape_flags(desc, self.interns)
                .intersects(TypeEscapeFlags::HOST_BOUNDARY | TypeEscapeFlags::UNSAFE_CELL)
        {
            self.visiting.remove(&agg_ty);
            return None;
        }

        let (agg_kind, raw_fields) = match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => (SoaAggregateKind::Struct, fields.as_slice()),
            TypeKind::Tuple(elems) => (
                SoaAggregateKind::Tuple {
                    total_fields: elems.len(),
                },
                desc.aggregate_fields(),
            ),
            TypeKind::Adt {
                kind: AdtKind::Union { .. } | AdtKind::Enum { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => {
                self.visiting.remove(&agg_ty);
                return None;
            }
        };

        if let SoaAggregateKind::Tuple { total_fields } = agg_kind {
            if raw_fields.len() != total_fields {
                self.visiting.remove(&agg_ty);
                return None;
            }
        }

        let mut children = Vec::new();
        let mut field_to_child = BTreeMap::new();
        for (fi, field) in raw_fields.iter().enumerate() {
            if self.types.is_zst(field.ty) {
                continue;
            }
            // Reject aggregates whose canonical representation splits a 64-bit integer field into
            // synthetic `f$lo`/`f$hi` properties, since SoA materialization expects canonical `f`.
            if self.heap.split_i64_fields().contains(&(agg_ty, fi as u32)) {
                self.visiting.remove(&agg_ty);
                return None;
            }
            let key = match agg_kind {
                SoaAggregateKind::Tuple { .. } => SoaFieldKey::TuplePos(fi as u32),
                SoaAggregateKind::Struct => {
                    let key_name = match field.key {
                        FieldKey::Name(id) => self.interns.str(id)?.to_owned(),
                        FieldKey::Index(i) => format!("_{i}"),
                        FieldKey::Transparent => {
                            self.visiting.remove(&agg_ty);
                            return None;
                        }
                    };
                    SoaFieldKey::StructProp(key_name)
                }
            };
            self.path.push(fi as u32);
            let child_kind = if let Some(scalar) = classify_raw_scalar(
                self.types,
                self.interns,
                field.ty,
                agg_ty,
                fi as u32,
                self.heap,
            ) {
                if self.cols.len() >= MAX_SOA_FIELDS {
                    self.path.pop();
                    self.visiting.remove(&agg_ty);
                    return None;
                }
                let non_zero_zeroed = match value::zero_value_for_heap(
                    self.types,
                    self.interns,
                    field.ty,
                    false,
                    false,
                ) {
                    Some(mires_jsast::jsast::Expr::Num(n)) if n != 0.0 && n.is_finite() => {
                        Some(n as i64)
                    }
                    _ => None,
                };
                let next_col = self.cols.next_idx();
                let col_idx = self.cols.push(SoaField {
                    field_path: self.path.clone(),
                    col_name: format!("f{}", next_col.as_u32()),
                    ty: field.ty,
                    scalar,
                    non_zero_zeroed,
                    is_heap_smi_u32: scalar == SoaScalar::SmiU32,
                    null_zeroed: false,
                });
                SoaChildKind::Leaf { col_idx }
            } else {
                let saved_cols = self.cols.len();
                let nested = if depth + 1 < MAX_SOA_DEPTH {
                    self.extract(field.ty, depth + 1)
                } else {
                    None
                };
                if let Some(sub) = nested {
                    SoaChildKind::Nested(Box::new(sub))
                } else {
                    self.cols.truncate(saved_cols);
                    if self.cols.len() >= MAX_SOA_FIELDS
                        || !classify_js_ref_column(
                            self.types,
                            self.interns,
                            field.ty,
                            self.heap,
                            self.noop_drop_types,
                            self.noop_drop_dyn_principals,
                        )
                    {
                        self.path.pop();
                        self.visiting.remove(&agg_ty);
                        return None;
                    }
                    let null_zeroed = !self.types.needs_clone(field.ty)
                        && matches!(
                            value::zero_value_for_heap(
                                self.types,
                                self.interns,
                                field.ty,
                                false,
                                false
                            ),
                            Some(mires_jsast::jsast::Expr::Null)
                        );
                    let next_col = self.cols.next_idx();
                    let col_idx = self.cols.push(SoaField {
                        field_path: self.path.clone(),
                        col_name: format!("f{}", next_col.as_u32()),
                        ty: field.ty,
                        scalar: SoaScalar::JsRef,
                        non_zero_zeroed: None,
                        is_heap_smi_u32: false,
                        null_zeroed,
                    });
                    SoaChildKind::Leaf { col_idx }
                }
            };
            self.path.pop();
            let child_idx = children.len();
            field_to_child.insert(fi as u32, child_idx);
            children.push(SoaChild {
                field_idx: fi as u32,
                key,
                ty: field.ty,
                kind: child_kind,
            });
        }

        self.visiting.remove(&agg_ty);
        if children.is_empty() {
            return None;
        }

        Some(SoaAggregate {
            ty: agg_ty,
            kind: agg_kind,
            children,
            field_to_child,
        })
    }
}

/// Whether `kind` is a pure-Rust standard-library boundary classification (never a JS host handle,
/// promise, callback, opaque handle, or wire adapter) that may live inside an SoA `JsRef` column
/// once proven drop-free and free of `PinnedBoundary::Host`.
const fn is_pure_rust_boundary_kind(kind: BoundaryKind) -> bool {
    match kind {
        BoundaryKind::None
        | BoundaryKind::String
        | BoundaryKind::Vec
        | BoundaryKind::Option
        | BoundaryKind::Result
        | BoundaryKind::Box
        | BoundaryKind::StdHashMap
        | BoundaryKind::HostHashMap
        | BoundaryKind::BTreeMap
        | BoundaryKind::StdHashSet
        | BoundaryKind::HostHashSet
        | BoundaryKind::BTreeSet => true,
        BoundaryKind::JsMapEntries
        | BoundaryKind::JsBTreeMapEntries
        | BoundaryKind::JsSetEntries
        | BoundaryKind::JsBTreeSetEntries
        | BoundaryKind::HostAny
        | BoundaryKind::JsString
        | BoundaryKind::JsArray
        | BoundaryKind::JsUint8Array
        | BoundaryKind::JsFn
        | BoundaryKind::Promise
        | BoundaryKind::TypedPromise
        | BoundaryKind::Opaque
        | BoundaryKind::JsObject
        | BoundaryKind::HostBox
        | BoundaryKind::DisposableCallback
        | BoundaryKind::JsCallback => false,
    }
}

/// Checks whether a non-ZST field type that did not classify as a TypedArray scalar or flatten
/// into a nested flat aggregate can be stored soundly in a packed JS `Array` (`SoaScalar::JsRef`)
/// column.
fn classify_js_ref_column(
    types: &TypeTable,
    interns: &Interns,
    field_ty: TypeId,
    heap: &HeapPlan,
    noop_drop_types: &BTreeSet<TypeId>,
    noop_drop_dyn_principals: &BTreeSet<DefinitionId>,
) -> bool {
    if !is_coinductively_drop_free(
        types,
        field_ty,
        heap,
        noop_drop_types,
        noop_drop_dyn_principals,
    ) {
        return false;
    }
    let mut cur = field_ty;
    let mut seen = TypeCycleGuard::default();
    while seen.insert(cur) {
        let Some(desc) = types.get(cur) else {
            return false;
        };
        if !desc.layout.is_sized()
            || desc.layout.is_zst()
            || desc.js.crosses_transparent_union
            || !is_pure_rust_boundary_kind(desc.boundary_kind())
            || desc.boundary() != PinnedBoundary::None
            || matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Union { .. } | AdtKind::Opaque,
                    ..
                } | TypeKind::Opaque
                    | TypeKind::Foreign(_)
                    | TypeKind::Never
                    | TypeKind::Str
                    | TypeKind::Slice(_)
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Coroutine(_)
                    | TypeKind::CoroutineClosure { .. }
            )
            || descriptor_escape_flags(desc, interns)
                .intersects(TypeEscapeFlags::HOST_BOUNDARY | TypeEscapeFlags::UNSAFE_CELL)
        {
            return false;
        }
        // Fail closed on custom `impl Drop` unless proven a no-op drop (`rcfree`, `Box`, `Vec`,
        // `String`, etc. already vetted by `is_coinductively_drop_free`).
        if desc.layout.has_own_drop()
            && !noop_drop_types.contains(&cur)
            && !noop_drop_types.contains(&types.peeled(cur))
            && !matches!(
                desc.candidate(),
                RepresentationCandidate::String
                    | RepresentationCandidate::Vec
                    | RepresentationCandidate::Box
            )
        {
            return false;
        }
        if let Some(next) = transparent_step(desc) {
            cur = next;
            continue;
        }
        return true;
    }
    false
}

/// Whether `desc` is a 2-variant `NullNiche` enum whose `None` variant has no non-ZST fields,
/// whose `Some` variant has one non-ZST field peeling directly to `u32`, and whose rustc
/// `TagEncoding::Niche` layout proves `0` is the exact niche bit pattern (`niche_start == 0`) so
/// `0` can never occur as a valid `Some` value (e.g. `Option<NonZeroU32>` or `Option<NodeId>`
/// where `struct NodeId(NonZeroU32)`).
///
/// Note: rustc's `Variants::Multiple.tag.valid_range` describes the combined enum tag scalar
/// (including the `None` niche value `0`), so `valid_range` is `(0, u32::MAX)` for real
/// `Option<NonZeroU32>` / `Option<Newtype(NonZeroU32)>`. Soundness comes from `TagEncoding::Niche`
/// with `untagged_variant == some_variant` and `niche_start == 0`, which guarantees `0` is
/// exclusively the `none_variant` niche.
fn is_zero_niche_u32_enum(types: &TypeTable, desc: &TypeDescriptor) -> bool {
    if desc.layout.size() != Some(4) || desc.js.is_indirect || desc.js.needs_clone {
        return false;
    }
    let TypeKind::Adt {
        kind:
            AdtKind::Enum {
                variants,
                tag_layout: EnumTagLayout::Niche(niche),
                ..
            },
        ..
    } = &desc.kind
    else {
        return false;
    };
    if variants.len() != 2 {
        return false;
    }
    let Some(EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::NullNiche {
        none_variant,
        some_variant,
    })) = types.enum_repr(desc.id)
    else {
        return false;
    };
    if none_variant == some_variant
        || niche.untagged_variant != some_variant
        || niche.niche_start != 0
        || niche.valid_range.0 > niche.valid_range.1
        || niche.valid_range.1 > u128::from(u32::MAX)
    {
        return false;
    }
    let Some(none_v) = variants.get(none_variant) else {
        return false;
    };
    if !none_v.fields.iter().all(|f| types.is_zst(f.ty)) {
        return false;
    }
    let Some(some_v) = variants.get(some_variant) else {
        return false;
    };
    let mut non_zst_fields = some_v
        .fields
        .iter()
        .enumerate()
        .filter(|(_, f)| !types.is_zst(f.ty));
    let (Some((payload_idx, payload)), None) = (non_zst_fields.next(), non_zst_fields.next())
    else {
        return false;
    };
    if !niche
        .niche_field
        .first()
        .is_some_and(|fi| fi.0 == payload_idx as u32)
    {
        return false;
    }
    is_plain_u32_leaf(types, payload.ty)
}

pub(super) fn classify_raw_scalar(
    types: &TypeTable,
    interns: &Interns,
    field_ty: TypeId,
    owner_struct_ty: TypeId,
    field_idx: u32,
    heap: &HeapPlan,
) -> Option<SoaScalar> {
    let mut cur = field_ty;
    let mut leaf = None;
    let mut seen = TypeCycleGuard::default();
    while seen.insert(cur) {
        let desc = types.get(cur)?;
        if !desc.layout.is_sized()
            || desc.layout.is_zst()
            || desc.layout.needs_drop()
            || desc.layout.has_own_drop()
            || desc.js.crosses_transparent_union
            || !matches!(
                desc.boundary_kind(),
                BoundaryKind::None | BoundaryKind::Option
            )
            || desc.boundary() != PinnedBoundary::None
            || desc.candidate().is_special_repr()
            || matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                }
            )
            || descriptor_escape_flags(desc, interns)
                .intersects(TypeEscapeFlags::HOST_BOUNDARY | TypeEscapeFlags::UNSAFE_CELL)
        {
            return None;
        }
        if let Some(next) = transparent_step(desc) {
            cur = next;
            continue;
        }
        if desc.js.transparent.is_some() || matches!(desc.kind, TypeKind::Pattern(_)) {
            return None;
        }
        leaf = Some(desc);
        break;
    }
    let desc = leaf?;
    if desc.layout.size() == Some(4)
        && !desc.js.is_indirect
        && !desc.js.needs_clone
        && matches!(
            types.enum_repr(desc.id),
            Some(EnumRepr::Specialized(
                mires_object::jir::types::SpecializedEnumRepr::ZeroNicheU32 { .. }
            ))
        )
    {
        return Some(SoaScalar::U32);
    }
    if is_zero_niche_u32_enum(types, desc) {
        return Some(SoaScalar::ZeroNicheU32);
    }
    if desc.boundary_kind() != BoundaryKind::None {
        return None;
    }
    match (&desc.kind, types.enum_repr(desc.id)) {
        (TypeKind::Float(FloatWidth::F64), _) => Some(SoaScalar::F64),
        (TypeKind::Float(FloatWidth::F32), _) => Some(SoaScalar::F32),
        (
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            _,
        ) => Some(SoaScalar::I32),
        (
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            _,
        ) => {
            if heap
                .smi_u32_fields()
                .contains(&(owner_struct_ty, field_idx))
            {
                Some(SoaScalar::SmiU32)
            } else {
                Some(SoaScalar::U32)
            }
        }
        (
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W16,
            },
            _,
        ) => Some(SoaScalar::I16),
        (
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            _,
        ) => Some(SoaScalar::U16),
        (
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            },
            _,
        ) => Some(SoaScalar::I8),
        (
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            _,
        ) => Some(SoaScalar::U8),
        (TypeKind::Bool, _) => Some(SoaScalar::Bool),
        (TypeKind::Char, _) => Some(SoaScalar::U32),
        (
            TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            },
            Some(EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Number { width, signed })),
        ) => match (width, signed) {
            (IntWidth::W8, false) => Some(SoaScalar::U8),
            (IntWidth::W8, true) => Some(SoaScalar::I8),
            (IntWidth::W16, false) => Some(SoaScalar::U16),
            (IntWidth::W16, true) => Some(SoaScalar::I16),
            (IntWidth::W32, false) => Some(SoaScalar::U32),
            (IntWidth::W32, true) => Some(SoaScalar::I32),
            _ => None,
        },
        (
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            },
            Some(EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::IntTag {
                fieldless: true,
            })),
        ) => match desc.layout.size() {
            Some(1) if variants.len() <= u8::MAX as usize + 1 => Some(SoaScalar::U8),
            Some(2) if variants.len() <= u16::MAX as usize + 1 => Some(SoaScalar::U16),
            Some(4) if variants.len() <= u32::MAX as usize => Some(SoaScalar::U32),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn is_soa_elem(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    let p = types.peeled(ty);
    candidates.contains_key(&p).then_some(p)
}

pub(super) fn is_soa_vec(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    if !is_direct_global_vec_ty(types, ty) {
        return None;
    }
    let elem = global_vec_elem_ty(types, ty)?;
    is_soa_elem(types, elem, candidates)
}

pub(super) fn is_soa_slice(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    match value::kind(types, types.peeled(ty)) {
        Some(TypeKind::Slice(elem)) => is_soa_elem(types, *elem, candidates),
        _ => None,
    }
}

pub(super) fn is_soa_elem_ptr(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    let pointee = value::pointee_of(types, ty)?;
    is_soa_elem(types, pointee, candidates)
}

pub(super) fn is_soa_slice_ptr(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    let pointee = value::pointee_of(types, ty)?;
    is_soa_slice(types, pointee, candidates)
}

pub(super) fn is_soa_array(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<(TypeId, u64)> {
    match value::kind(types, types.peeled(ty)) {
        Some(TypeKind::Array { element, length }) if *length > 0 => {
            Some((is_soa_elem(types, *element, candidates)?, *length))
        }
        _ => None,
    }
}

pub(super) fn is_soa_array_ptr(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<(TypeId, u64)> {
    let pointee = value::pointee_of(types, ty)?;
    is_soa_array(types, pointee, candidates)
}

pub(super) fn is_soa_global_boxed_slice(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    let desc = types.get(ty)?;
    if desc.candidate() != RepresentationCandidate::Box
        || desc.allocator() != AllocatorIdentity::Global
    {
        return None;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let &inner = args.first()?;
    is_soa_slice(types, inner, candidates)
}

/// Returns `Some(elem_ty)` if `ty` is a drop-free SoA element type `T`, `[T]`, `Vec<T, Global>`,
/// or `Box<[T], Global>` whose drop is a pure no-op under GC.
pub(super) fn is_soa_drop_target(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    is_soa_global_boxed_slice(types, ty, candidates)
        .or_else(|| is_soa_vec(types, ty, candidates))
        .or_else(|| is_soa_slice(types, ty, candidates))
        .or_else(|| is_soa_elem(types, ty, candidates))
}

/// Returns `Some(elem_ty)` when `item`/`func` is an internal `Drop::drop` or `drop_in_place`
/// glue for `Box<[T], Global>`, `Vec<T, Global>`, `[T]`, or `T` on a candidate `T`. Because every
/// SoA element `T` is proven coinductively drop-free, `lower/js/function.rs` lowers this body to
/// an empty no-op function when `T` is committed.
pub(super) fn is_soa_noop_drop_fn<V: ReprBodyAudit>(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    fn_lookup: &HashMap<&str, (&Func, &Interns)>,
    repr_bodies: &BTreeMap<JsName, V>,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    let types = &interns.types;
    if item.linkage.is_exported() || !types.is_zst(func.sig.result) {
        return None;
    }
    match item.jir.semantic() {
        Some(BodySemantic::DropGlue { ty, .. }) => is_soa_drop_target(types, ty, candidates),
        Some(BodySemantic::StdContainerDrop) => {
            let [arg0] = func.sig.arguments.as_slice() else {
                return None;
            };
            let pt = value::pointee_of(types, *arg0)?;
            is_soa_global_boxed_slice(types, pt, candidates)
                .or_else(|| is_soa_vec(types, pt, candidates))
        }
        Some(BodySemantic::Standard(StandardOperation::VecDrop)) => {
            let [arg0] = func.sig.arguments.as_slice() else {
                return None;
            };
            let pt = value::pointee_of(types, *arg0)?;
            is_soa_vec(types, pt, candidates)
        }
        Some(BodySemantic::Ordinary | BodySemantic::Standard(StandardOperation::BoxDrop)) => {
            let [arg0] = func.sig.arguments.as_slice() else {
                return None;
            };
            let pt = value::pointee_of(types, *arg0)?;
            let elem_ty = is_soa_global_boxed_slice(types, pt, candidates)?;
            let empty_drops = BTreeMap::new();
            let mut checker =
                DeallocBodyChecker::new(table, fn_lookup, &empty_drops, repr_bodies, soa_debug());
            let ok = checker.check_root(func, interns, item.name.as_str());
            ok.then_some(elem_ty)
        }
        _ => None,
    }
}

struct DeallocBodyChecker<'a, 'b, V> {
    table: &'a BTreeMap<JsName, LinkItem>,
    fn_lookup: &'b HashMap<&'a str, (&'a Func, &'a Interns)>,
    soa_noop_drop_fns: &'b BTreeMap<JsName, TypeId>,
    repr_bodies: &'a BTreeMap<JsName, V>,
    visiting: BTreeSet<&'a str>,
    debug: bool,
}

impl<'a, 'b, V: ReprBodyAudit> DeallocBodyChecker<'a, 'b, V> {
    fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        fn_lookup: &'b HashMap<&'a str, (&'a Func, &'a Interns)>,
        soa_noop_drop_fns: &'b BTreeMap<JsName, TypeId>,
        repr_bodies: &'a BTreeMap<JsName, V>,
        debug: bool,
    ) -> Self {
        Self {
            table,
            fn_lookup,
            soa_noop_drop_fns,
            repr_bodies,
            visiting: BTreeSet::new(),
            debug,
        }
    }

    fn check_root(&mut self, func: &Func, interns: &Interns, fn_label: &str) -> bool {
        self.visiting.clear();
        self.check(func, interns, 4, fn_label)
    }

    fn check(&mut self, func: &Func, interns: &Interns, depth: u8, fn_label: &str) -> bool {
        if func.blocks.len() > 24 || crate::opt::cfg::Cfg::of(func).has_cycle() {
            if self.debug {
                eprintln!(
                    "[soa] box_drop reject {fn_label}: blocks={} or cycle",
                    func.blocks.len()
                );
            }
            return false;
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                let ok = match &op.kind {
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Const(_)
                    | OpKind::Discriminant(_)
                    | OpKind::Field { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Unary { .. } => true,
                    OpKind::Binary { op, .. } => !matches!(op, BinaryOp::Div | BinaryOp::Rem),
                    OpKind::Intrinsic { name, .. } => interns.str(*name).is_some_and(|m| {
                        matches!(
                            m,
                            "wrapping_add"
                                | "wrapping_sub"
                                | "wrapping_mul"
                                | "integer_min"
                                | "integer_max"
                                | "unchecked_add"
                                | "unchecked_sub"
                                | "unchecked_mul"
                                | "arith_offset"
                                | "offset"
                                | "ptr_offset_from"
                                | "ptr_offset_from_unsigned"
                                | "size_of_val"
                                | "align_of_val"
                                | "min_align_of_val"
                                | "ptr_metadata"
                                | "ub_checks"
                                | "is_val_statically_known"
                                | "contract_checks"
                                | "likely"
                                | "unlikely"
                                | "cold_path"
                                | "assume"
                                | "assert_inhabited"
                                | "assert_zero_valid"
                                | "assert_mem_uninitialized_valid"
                        )
                    }),
                    OpKind::Drop { glue, .. } => match glue {
                        DropGlue::None => true,
                        DropGlue::Direct(target) => {
                            interns.str(target.link_name).is_some_and(|sym| {
                                self.soa_noop_drop_fns.contains_key(sym)
                                    || self
                                        .repr_bodies
                                        .get(sym)
                                        .is_some_and(ReprBodyAudit::is_noop_drop_body)
                                    || (depth > 0
                                        && self.table.get_key_value(sym).is_some_and(|(key, _)| {
                                            if !self.visiting.insert(key.as_str()) {
                                                return false;
                                            }
                                            let nested_ok = self.fn_lookup.get(sym).is_some_and(
                                                |&(callee_func, callee_interns)| {
                                                    self.check(
                                                        callee_func,
                                                        callee_interns,
                                                        depth - 1,
                                                        sym,
                                                    )
                                                },
                                            );
                                            self.visiting.remove(key.as_str());
                                            nested_ok
                                        }))
                            })
                        }
                        DropGlue::Dynamic => false,
                    },
                    OpKind::Call {
                        callee, semantic, ..
                    } => self.check_call_op(callee, semantic, interns, depth),
                    OpKind::SetField { .. }
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::StoreThrough { .. }
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => false,
                };
                if !ok {
                    if self.debug {
                        eprintln!("[soa] box_drop reject {fn_label}: op={:?}", op.kind);
                    }
                    return false;
                }
            }
            let term_ok = matches!(
                &block.term,
                RTerm::Return(_)
                    | RTerm::Goto(_)
                    | RTerm::Switch { .. }
                    | RTerm::Invoke { .. }
                    | RTerm::Unreachable
                    | RTerm::Throw(None)
            );
            if !term_ok {
                if self.debug {
                    eprintln!("[soa] box_drop reject {fn_label}: term={:?}", block.term);
                }
                return false;
            }
        }
        true
    }

    fn check_call_op(
        &mut self,
        callee: &RCallee,
        semantic: &CallSemantic,
        interns: &Interns,
        depth: u8,
    ) -> bool {
        if semantic.is_host() {
            return false;
        }
        if matches!(
            semantic,
            CallSemantic::Standard(
                StandardOperation::TypedDealloc
                    | StandardOperation::TypedDeallocRaw
                    | StandardOperation::BoxDrop
            )
        ) {
            return true;
        }
        match callee {
            RCallee::Nop => true,
            RCallee::Foreign { symbol, .. } => interns
                .str(*symbol)
                .is_some_and(|s| matches!(s, "__rust_dealloc" | "__rdl_dealloc")),
            RCallee::Runtime { member, sysroot } => {
                *sysroot
                    && interns.str(*member).is_some_and(|m| {
                        matches!(
                            m,
                            "sfp"
                                | "slice_from_parts"
                                | "offset"
                                | "offset_from"
                                | "thin"
                                | "addr"
                                | "unwindow"
                                | "unwindow_slice"
                                | "prefix"
                                | "unproject"
                                | "erase"
                                | "unref"
                                | "dealloc"
                                | "t_dealloc"
                                | "t_dealloc_maybe"
                        )
                    })
            }
            RCallee::Direct { link_name, .. } => {
                depth > 0
                    && interns.str(*link_name).is_some_and(|target| {
                        let Some((key, target_item)) = self.table.get_key_value(target) else {
                            return false;
                        };
                        if matches!(
                            target_item.jir.semantic(),
                            Some(BodySemantic::Standard(
                                StandardOperation::TypedDealloc
                                    | StandardOperation::TypedDeallocRaw
                                    | StandardOperation::BoxDrop
                            ))
                        ) {
                            return true;
                        }
                        if !self.visiting.insert(key.as_str()) {
                            return false;
                        }
                        let nested_ok = self.fn_lookup.get(target).is_some_and(
                            |&(callee_func, callee_interns)| {
                                self.check(callee_func, callee_interns, depth - 1, target)
                            },
                        );
                        self.visiting.remove(key.as_str());
                        nested_ok
                    })
            }
            RCallee::Indirect { .. } | RCallee::Virtual { .. } => false,
        }
    }
}

/// Returns `true` when an ADT's generic `args` may represent runtime storage erased behind an
/// opaque body, stdlib container/boundary/iterator, union, raw pointer, function pointer, or trait
/// object (e.g. `Vec<T>`, `Box<T>`, `HashMap<K, V>`, `RawTable<T>`, `RawVec<T>`, `NodeRef<K, V>`).
///
/// Returns `false` for ZST markers (`PhantomData<T>`) and pure value/handle structs whose non-ZST
/// structural fields hold no type-erased pointers or opaque data (e.g. `Handle<T>(u32, PhantomData<T>)`).
fn adt_may_type_erase_args(types: &TypeTable, desc: &TypeDescriptor) -> bool {
    if desc.layout.is_zst() {
        return false;
    }
    if desc.candidate() != RepresentationCandidate::None
        || desc.boundary_kind() != BoundaryKind::None
        || desc.iterator() != IteratorIdentity::None
    {
        return true;
    }
    let TypeKind::Adt { kind, .. } = &desc.kind else {
        return false;
    };
    let mut work: Vec<TypeId> = Vec::new();
    match kind {
        AdtKind::Opaque | AdtKind::Union { .. } => return true,
        AdtKind::Struct { fields, .. } => {
            if fields.is_empty() {
                // Non-ZST struct with omitted fields (e.g. synthetic opaque descriptor): fail closed.
                return true;
            }
            work.extend(fields.iter().map(|f| f.ty));
        }
        AdtKind::Enum { variants, .. } => {
            if variants.is_empty() {
                return true;
            }
            for v in variants {
                work.extend(v.fields.iter().map(|f| f.ty));
            }
        }
    }
    let mut seen = BTreeSet::new();
    seen.insert(desc.id);
    while let Some(cur) = work.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let Some(d) = types.get(cur) else {
            return true;
        };
        if d.layout.is_zst() {
            continue;
        }
        if d.candidate() != RepresentationCandidate::None
            || d.boundary_kind() != BoundaryKind::None
            || d.iterator() != IteratorIdentity::None
        {
            return true;
        }
        match &d.kind {
            TypeKind::RawPointer { .. }
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_)
            | TypeKind::Adt {
                kind: AdtKind::Opaque | AdtKind::Union { .. },
                ..
            } => return true,
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                if fields.is_empty() {
                    return true;
                }
                work.extend(fields.iter().map(|f| f.ty));
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                for v in variants {
                    work.extend(v.fields.iter().map(|f| f.ty));
                }
            }
            TypeKind::Tuple(elems) => work.extend(elems.iter().copied()),
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element)
            | TypeKind::Reference {
                pointee: element, ..
            } => work.push(*element),
            TypeKind::Closure { upvars, .. } => work.extend(upvars.iter().copied()),
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never => {}
        }
    }
    false
}

/// Walks every runtime-meaningful type reachable from `ty`, skipping ZST marker structs
/// (`PhantomData<T>`) and phantom generic `args` on pure value handles (`Handle<T>(u32, PhantomData<T>)`)
/// while preserving full fail-closed `args` traversal on containers, raw-pointer wrappers, unions,
/// and opaque ADTs.
fn visit_soa_meaningful_types(types: &TypeTable, ty: TypeId, f: &mut impl FnMut(TypeId)) {
    let mut seen = BTreeSet::new();
    let mut stack = vec![ty];
    while let Some(current) = stack.pop() {
        if !seen.insert(current) {
            continue;
        }
        f(current);
        let Some(descriptor) = types.get(current) else {
            continue;
        };
        if descriptor.layout.is_zst() {
            continue;
        }
        match &descriptor.kind {
            TypeKind::Tuple(elements) => {
                for &elem in elements.iter().rev() {
                    stack.push(elem);
                }
            }
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element)
            | TypeKind::Reference {
                pointee: element, ..
            }
            | TypeKind::RawPointer {
                pointee: element, ..
            } => stack.push(*element),
            TypeKind::Adt { args, kind, .. } => {
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        for field in fields.iter().rev() {
                            stack.push(field.ty);
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        for variant in variants.iter().rev() {
                            for field in variant.fields.iter().rev() {
                                stack.push(field.ty);
                            }
                        }
                    }
                    AdtKind::Opaque => {}
                }
                if adt_may_type_erase_args(types, descriptor) {
                    for &arg in args.iter().rev() {
                        stack.push(arg);
                    }
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for &upvar in upvars.iter().rev() {
                    stack.push(upvar);
                }
            }
            TypeKind::Coroutine(coro) => {
                for saved in coro.saved_locals.iter().rev() {
                    stack.push(saved.ty);
                }
                for &upvar in coro.upvars.iter().rev() {
                    stack.push(upvar);
                }
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => {}
        }
    }
}

/// Collects every candidate `T` reachable in runtime storage of `ty` (by value, pointer, slice,
/// or container), ignoring zero-sized phantom markers (`PhantomData<T>`) and phantom generic
/// parameters on non-type-erasing handles.
pub(super) fn collect_any_soa_mentions(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
    out: &mut BTreeSet<TypeId>,
) {
    visit_soa_meaningful_types(types, ty, &mut |current| {
        let peeled = types.peeled(current);
        if candidates.contains_key(&peeled) {
            out.insert(peeled);
        }
    });
}

/// Collects every candidate `T` appearing in `ty` through an SoA-represented form (`Vec<T>`,
/// `[T]`, `&T`, `&mut T`, `*const T`, `*mut T`), excluding standalone by-value `T` and ZST phantom
/// markers (`PhantomData<T>`).
pub(super) fn collect_soa_container_or_ptr_mentions(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
    out: &mut BTreeSet<TypeId>,
) {
    let mut visited = BTreeSet::new();
    visit_reachable_types(
        [ty],
        |cur| types.get(cur),
        None,
        ChildTypeMode::Structural,
        &mut visited,
        |cur, desc| {
            if let Some(desc) = desc {
                if desc.layout.is_zst() {
                    return false;
                }
            }
            if let Some(t) = is_soa_vec(types, cur, candidates)
                .or_else(|| is_soa_slice(types, cur, candidates))
                .or_else(|| is_soa_array(types, cur, candidates).map(|(t, _)| t))
                .or_else(|| is_soa_elem_ptr(types, cur, candidates))
                .or_else(|| is_soa_slice_ptr(types, cur, candidates))
                .or_else(|| is_soa_array_ptr(types, cur, candidates).map(|(t, _)| t))
            {
                out.insert(t);
                return false;
            }
            if let Some(desc) = desc {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if desc.candidate() == RepresentationCandidate::Vec
                        || desc.candidate() == RepresentationCandidate::Box
                    {
                        if let Some(&first) = args.first() {
                            collect_any_soa_mentions(types, first, candidates, out);
                        }
                    }
                }
            }
            true
        },
    );
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VecTySource {
    Result,
    FirstArgByValue,
    FirstArgPointee,
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive StandardOperation match required by wildcard_enum_match_arm"
)]
fn call_vec_ty_source(operation: StandardOperation) -> VecTySource {
    use StandardOperation as S;
    match operation {
        S::NativeVecNew
        | S::NativeVecWithCapacity
        | S::NativeVecFromElemZeroed
        | S::NativeVecFromArray
        | S::NativeVecFromRawParts => VecTySource::Result,
        S::NativeVecIntoBoxedSlice => VecTySource::FirstArgByValue,
        S::VecNew
        | S::VecWithCapacity
        | S::VecLen
        | S::VecCapacity
        | S::VecPush
        | S::VecClear
        | S::VecReserve
        | S::VecAsSlice
        | S::VecAsMutSlice
        | S::VecPop
        | S::VecIsEmpty
        | S::VecRemove
        | S::VecInsert
        | S::VecSplitOff
        | S::VecAppend
        | S::CellSwap
        | S::SliceCopyFromSlice
        | S::ManagedDealloc
        | S::DropInPlace
        | S::NoAllocShimMarker
        | S::NativeRcNew
        | S::NativeRcClone
        | S::NativeRcDeref
        | S::NativeRcDrop
        | S::NativeRcStrongCount
        | S::NativeRcWeakCount
        | S::NativeRcDowngrade
        | S::NativeRcGetMutUnchecked
        | S::NativeRcIsUnique
        | S::NativeRcDetachWeak
        | S::NativeRcTryTake
        | S::NativeRcFromVec
        | S::NativeRcFromSliceCopy
        | S::NativeRcFromStr
        | S::NativeRcFromString
        | S::NativeRcAsPtr
        | S::NativeRcIntoRaw
        | S::NativeRcFromRaw
        | S::NativeRcIncStrong
        | S::NativeRcDecStrong
        | S::NativeRcNewCyclicAlloc
        | S::NativeRcNewCyclicInit
        | S::NativeRcDowncastUnchecked
        | S::NativeWeakNew
        | S::NativeWeakClone
        | S::NativeWeakDrop
        | S::NativeWeakUpgrade
        | S::NativeWeakStrongCount
        | S::NativeWeakWeakCount
        | S::NativeWeakPtrEq
        | S::NativeWeakAsPtr
        | S::NativeWeakIntoRaw
        | S::NativeWeakFromRaw
        | S::RcStrongCount
        | S::RcGetMut
        | S::RcMakeMut
        | S::RcTryUnwrap
        | S::VecIndex
        | S::VecIndexMut
        | S::VecDrop
        | S::StringNew
        | S::StringWithCapacity
        | S::StringLen
        | S::StringCapacity
        | S::StringPush
        | S::StringPushStr
        | S::StringClear
        | S::StringAsStr
        | S::StringDrop
        | S::SliceSwap
        | S::StringFmtWriteStr
        | S::StringFmtWriteChar
        | S::StringFmtWriteFmt
        | S::F64SpecToString
        | S::IntToString
        | S::BoolToString
        | S::CharToString
        | S::FormatArgumentNewDisplay
        | S::FormatArgsNew
        | S::FormatArgsToString
        | S::BoxDrop
        | S::StrLen
        | S::StrIsCharBoundary
        | S::StrStartsWith
        | S::StrEndsWith
        | S::StrFind
        | S::StrRFind
        | S::StrContains
        | S::StrIndex
        | S::StrEq
        | S::StrCmp
        | S::StrStripPrefix
        | S::StrStripSuffix
        | S::StrTrim
        | S::StrTrimStart
        | S::StrTrimEnd
        | S::StrGet
        | S::StrPartialCmp
        | S::StrIsAscii
        | S::SliceIsAscii
        | S::FormatArgumentNewLowerHex
        | S::FormatArgumentNewUpperHex
        | S::F64FromStr
        | S::F32FromStr
        | S::SliceSort
        | S::SliceSortCmp
        | S::StrToLowercase
        | S::StrToUppercase
        | S::StrByteAt
        | S::StrSliceUnchecked
        | S::VecPushMut
        | S::VecReserveExact
        | S::VecShrinkToFit
        | S::VecTruncate
        | S::VecResize
        | S::VecSwapRemove
        | S::VecFromElem
        | S::VecExtendFromSlice
        | S::VecClone
        | S::SliceToVec
        | S::VecRangeIndex
        | S::VecRangeIndexMut
        | S::VecFromBoxArray
        | S::VecIter
        | S::VecIterMut
        | S::VecReplace
        | S::VecMemSwap
        | S::BTreeMapNew
        | S::BTreeMapLen
        | S::BTreeMapIsEmpty
        | S::BTreeMapClear
        | S::BTreeMapContainsKey
        | S::BTreeMapGet
        | S::BTreeMapGetMut
        | S::BTreeMapInsert
        | S::BTreeMapRemove
        | S::BTreeMapDrop
        | S::TypedAlloc
        | S::TypedRealloc
        | S::TypedDealloc
        | S::BoxNew
        | S::TypedDeallocRaw
        | S::NativeStrNew
        | S::NativeStrWithCapacity
        | S::NativeStrFromStr
        | S::NativeStrAsStr
        | S::NativeStrLen
        | S::NativeStrCapacity
        | S::NativeStrPushStr
        | S::NativeStrPush
        | S::NativeStrClear
        | S::NativeStrTruncate
        | S::NativeStrReserve
        | S::NativeStrShrinkTo
        | S::NativeStrFromVec
        | S::NativeStrIntoBytes
        | S::NativeStrReplaceSlice
        | S::NativeStrExtendWithin
        | S::NativeStrCloneFrom
        | S::NativeStrToAsciiLowercase
        | S::NativeStrToAsciiUppercase
        | S::NativeStrRepeat
        | S::BstrEq
        | S::BstrCmp
        | S::BstrStartsWith
        | S::BstrEndsWith
        | S::BstrContains
        | S::BstrFindChar
        | S::BstrRfindChar
        | S::BstrFindStr
        | S::BstrRfindStr
        | S::RcAllocSlice
        | S::ArcAllocSlice
        | S::NativeVecCapacity
        | S::NativeVecAsPtr
        | S::NativeVecAsMutPtr
        | S::NativeVecAsSlice
        | S::NativeVecAsMutSlice
        | S::NativeVecReserve
        | S::NativeVecReserveExact
        | S::NativeVecTryReserve
        | S::NativeVecTryReserveExact
        | S::NativeVecShrinkTo
        | S::NativeVecTryShrinkTo
        | S::NativeVecGrowOne
        | S::NativeVecPush
        | S::NativeVecPushMut
        | S::NativeVecPop
        | S::BTreeMapIter
        | S::BTreeMapIterNext
        | S::BTreeMapIterNextBack
        | S::BTreeMapIterSizeHint
        | S::BTreeMapIterLen
        | S::BTreeMapIterClone
        | S::BTreeMapIterDefault
        | S::BTreeMapKeys
        | S::BTreeMapKeysNext
        | S::BTreeMapKeysNextBack
        | S::BTreeMapKeysSizeHint
        | S::BTreeMapKeysLen
        | S::BTreeMapKeysClone
        | S::BTreeMapKeysDefault
        | S::BTreeMapValues
        | S::BTreeMapValuesNext
        | S::BTreeMapValuesNextBack
        | S::BTreeMapValuesSizeHint
        | S::BTreeMapValuesLen
        | S::BTreeMapValuesClone
        | S::BTreeMapValuesDefault
        | S::BTreeMapIntoIter
        | S::BTreeMapIntoIterNext
        | S::BTreeMapIntoIterNextBack
        | S::BTreeMapIntoIterSizeHint
        | S::BTreeMapIntoIterLen
        | S::BTreeMapIntoIterDrop
        | S::BTreeMapIntoIterDefault
        | S::BTreeMapClone
        | S::TypeIdEq
        | S::TypeIdPartialEq
        | S::TypeIdPartialNe
        | S::RcNew
        | S::RcClone
        | S::RcDeref
        | S::RcDrop
        | S::RefCellNew
        | S::RefCellBorrow
        | S::RefCellBorrowMut
        | S::RefCellIntoInner
        | S::RefCellGetMut
        | S::RefCellReplace
        | S::RefCellRefDeref
        | S::RefCellRefMutDeref
        | S::RefCellRefMutDerefMut
        | S::StrFromUtf16
        | S::StrEncodeUtf16
        | S::EncodeUtf16Next
        | S::EncodeUtf16SizeHint
        | S::EncodeUtf16Count
        | S::VecFromEncodeUtf16
        | S::VecExtendEncodeUtf16
        | S::MutexNew
        | S::MutexLock
        | S::MutexTryLock
        | S::MutexIntoInner
        | S::MutexGetMut
        | S::MutexIsPoisoned
        | S::MutexClearPoison
        | S::MutexGuardDeref
        | S::MutexGuardDerefMut
        | S::RwLockNew
        | S::RwLockRead
        | S::RwLockTryRead
        | S::RwLockWrite
        | S::RwLockTryWrite
        | S::RwLockIntoInner
        | S::RwLockGetMut
        | S::RwLockIsPoisoned
        | S::RwLockClearPoison
        | S::RwLockReadGuardDeref
        | S::RwLockWriteGuardDeref
        | S::RwLockWriteGuardDerefMut
        | S::StrFromUtf16Lossy
        | S::StrEqIgnoreAsciiCase
        | S::StrTrimAscii
        | S::StrTrimAsciiStart
        | S::StrTrimAsciiEnd
        | S::StrReplace
        | S::StrReplacen
        | S::StrSplitOnce
        | S::StrRsplitOnce
        | S::StrChars
        | S::CharsNext
        | S::CharsNextBack
        | S::CharsCount
        | S::CharsAsStr
        | S::CharsSizeHint
        | S::SliceContainsU8
        | S::SliceStartsWithU8
        | S::SliceEndsWithU8
        | S::RcFromVec
        | S::RcFromSliceCopy
        | S::RcFromBox
        | S::RcFromStr
        | S::RcFromString
        | S::RcSameAlloc
        | S::RcPtrEq
        | S::NativeStrPop
        | S::SliceReverse
        | S::SliceStartsWithU16
        | S::SliceEndsWithU16
        | S::SliceEqU16
        | S::SliceCmpU16
        | S::VecExtendFromVec
        | S::PanicHasCustomHook
        | S::PanicHookInstall
        | S::SliceRevSwap
        | S::SliceAlignTo
        | S::SliceCmp
        | S::PtrSwapNonOverlapping
        | S::PartialOrdLt
        | S::ZipNew => VecTySource::FirstArgPointee,
    }
}

/// Resolves the `Vec<T, Global>` type targeted by a `StandardOperation` call.
pub(super) fn call_vec_ty(
    func: &Func,
    types: &TypeTable,
    op: &Op,
    operation: StandardOperation,
    args: &[ValueId],
) -> Option<TypeId> {
    match call_vec_ty_source(operation) {
        VecTySource::Result => {
            let res = op.result?;
            Some(func.values.get(res)?.ty)
        }
        VecTySource::FirstArgByValue => {
            let &v0 = args.first()?;
            Some(func.values.get(v0)?.ty)
        }
        VecTySource::FirstArgPointee => {
            let &v0 = args.first()?;
            let arg_ty = func.values.get(v0)?.ty;
            value::pointee_of(types, arg_ty)
        }
    }
}

pub(super) fn place_final_ty(
    func: &Func,
    types: &TypeTable,
    root: Root,
    path: &[Proj],
) -> Option<TypeId> {
    let mut cur = func.root_ty(root)?;
    for step in path {
        match step {
            Proj::Deref => cur = value::pointee_of(types, cur)?,
            Proj::Field { ty, .. } => cur = *ty,
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                cur = match value::kind(types, types.peeled(cur)) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
            }
            Proj::Subslice { .. } | Proj::Downcast { .. } => {}
        }
    }
    Some(cur)
}
