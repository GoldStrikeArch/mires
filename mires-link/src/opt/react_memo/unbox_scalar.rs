//! Whole-program unboxed immutable `HostBox<T>` pass.
//!
//! Identifies immutable `HostBox<T>` payload types whose handles are never mutably borrowed
//! (`BoxMut`), taken (`BoxTake`), explicitly dropped (`BoxDrop`), liveness-probed (`BoxAlive`),
//! or replaced in place (2-arg `BoxNew`) anywhere in the live program, and atomically rewrites
//! every remaining site for each eligible target `T`:
//! - Plain JS-primitive `Copy` scalars (`bool`, `char`, `i8..u32`, `f32`, `f64`), thin non-fat
//!   `&str` (`PointerForm::Str`), and specialized `Option<P>` (`NullNiche`/`SentinelNiche`/
//!   `ZeroNicheU32`/`TaggedInt`) over non-float primitives or thin `&str`:
//!   - `BoxNew(v)` -> `RawToJs(v)` (direct JS value, zero `{ $v, $b }` wrapper allocation)
//!   - `BoxVal(cell)` -> `RawFromJs(cell)` (direct read, zero `__rt.box_val`)
//!   - `BoxRef(cell, clos)` -> `RawFromJs(cell)` + local `&T` borrow + direct call to `clos`
//! - `alloc::string::String`, `NullNiche` `Option<String>`, committed `rcfree` `Rc<T>`/`Arc<T>`,
//!   and `NullNiche` `Option<Rc<T>>`/`Option<Arc<T>>`:
//!   - `BoxNew(v)` -> `RawToJs` tagged with [`UnboxBoxMarker`] (`s.s` / `rc` / `rc.ptr` / `null`)
//!   - `BoxVal(cell)` -> `BoxVal` tagged with [`UnboxBoxMarker`] (preserving original `host_box_val`
//!     callee for fail-closed fallback if `native_string_enabled` / `committed_rcfree` is inactive)
//!   - `BoxRef(cell, clos)` -> `RawFromJs` tagged with [`UnboxBoxMarker`] + local `&T` borrow +
//!     direct call to `clos`

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::HostIntrinsic;
use mires_object::jir::StrId;

use crate::item::{BodyRef, ItemKind, JsName, LinkItem, Linkage};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    Carrier, CellDef, Dominators, Func, InvokeOp, Op, OpKind, PreAbi, RBlockId, RCallee, RTerm,
    Root, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    BodySemantic, CallSemantic, ConstTree, DropGlue, GlobalReference, HostPayload, ItemId,
    StandardOperation, TypeId,
};
use crate::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, FloatWidth, IntWidth, NominalAbi,
    PinnedBoundary, PointerForm, RepresentationCandidate, SpecializedEnumRepr, TypeKind, TypeTable,
};
use crate::lower::js::host::ItemIndex;
use crate::lower::js::host_box::UnboxBoxMarker;
use crate::opt::memo_slots::call_host_intrinsic;
use crate::opt::tx::{try_rewrite_func_with_interns, Evidence, TxOutcome};

use super::common::{host_marker_op, is_host_handle_like, is_plain_primitive_scalar};
use super::eq_synth::{ensure_synth_interns, SynthIds};
use super::read_only::place_ty_of;

/// Canonical structural key for a JS-primitive `Copy` scalar eligible for unboxed `HostBox<T>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum UnboxableScalar {
    Bool,
    Char,
    Int { signed: bool, width: IntWidth },
    Float(FloatWidth),
}

/// Non-float primitive scalar eligible as the payload of a specialized `Option<P>`.
///
/// Floats (`f32`/`f64`) are intentionally excluded inside `Option<P>` because
/// `common::host_handle_may_be_js_float` does not peel through `Option` and would compare
/// `State<Option<f64>>` with `===` instead of `Object.is`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum UnboxableNonFloatScalar {
    Bool,
    Char,
    Int { signed: bool, width: IntWidth },
}

/// Canonical whole-program key for an unboxable immutable `HostBox<T>` payload type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum UnboxableTarget {
    Scalar(UnboxableScalar),
    ThinStrRef,
    OptionScalar(UnboxableNonFloatScalar),
    OptionThinStrRef,
    NativeString,
    OptionNativeString,
    RcFree(TypeId),
    OptionRcFree(TypeId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetRewriteMode {
    DirectRaw,
    Tagged {
        new_marker: UnboxBoxMarker,
        val_marker: UnboxBoxMarker,
        ref_marker: UnboxBoxMarker,
    },
}

impl UnboxableTarget {
    const fn rewrite_mode(self) -> TargetRewriteMode {
        match self {
            Self::Scalar(_) | Self::ThinStrRef | Self::OptionScalar(_) | Self::OptionThinStrRef => {
                TargetRewriteMode::DirectRaw
            }
            Self::NativeString => TargetRewriteMode::Tagged {
                new_marker: UnboxBoxMarker::NativeStringNew,
                val_marker: UnboxBoxMarker::NativeStringVal,
                ref_marker: UnboxBoxMarker::NativeStringRef,
            },
            Self::OptionNativeString => TargetRewriteMode::Tagged {
                new_marker: UnboxBoxMarker::OptionNativeStringNew,
                val_marker: UnboxBoxMarker::OptionNativeStringVal,
                ref_marker: UnboxBoxMarker::OptionNativeStringRef,
            },
            Self::RcFree(_) => TargetRewriteMode::Tagged {
                new_marker: UnboxBoxMarker::RcFreeNew,
                val_marker: UnboxBoxMarker::RcFreeVal,
                ref_marker: UnboxBoxMarker::RcFreeRef,
            },
            Self::OptionRcFree(_) => TargetRewriteMode::Tagged {
                new_marker: UnboxBoxMarker::OptionRcFreeNew,
                val_marker: UnboxBoxMarker::OptionRcFreeVal,
                ref_marker: UnboxBoxMarker::OptionRcFreeRef,
            },
        }
    }

    const fn new_salt(self) -> u64 {
        match self.rewrite_mode() {
            TargetRewriteMode::DirectRaw => 9,
            TargetRewriteMode::Tagged { new_marker, .. } => new_marker.salt(),
        }
    }

    const fn ref_salt(self) -> u64 {
        match self.rewrite_mode() {
            TargetRewriteMode::DirectRaw => 10,
            TargetRewriteMode::Tagged { ref_marker, .. } => ref_marker.salt(),
        }
    }
}

/// Cached whole-program Phase-1 discovery result for immutable `HostBox<T>` unboxing.
#[derive(Clone, Debug, Default)]
pub(crate) struct UnboxScalarPhase1Plan {
    eligible: BTreeSet<UnboxableTarget>,
    target_fns: BTreeMap<UnboxableTarget, BTreeSet<JsName>>,
    facts: UnboxEligibilityFacts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolvedInner {
    Unknown,
    NonEligible,
    Target(UnboxableTarget),
}

/// Whole-program drop and `rc_cell` commitment facts gathered before Phase 1 auditing.
#[derive(Clone, Debug, Default)]
struct UnboxEligibilityFacts {
    allow_native_string: bool,
    committed_rc_tys: BTreeSet<TypeId>,
    active_drop_tys: BTreeSet<TypeId>,
}

#[derive(Clone, Copy, Debug)]
enum EnvPass {
    NoneFnDef,
    ByValue,
    ByRef { env_ref_ty: TypeId, mutable: bool },
}

#[derive(Clone, Copy, Debug)]
enum RefArgPass {
    DirectRef {
        ref_ty: TypeId,
        inner_ty: TypeId,
    },
    Tuple1Ref {
        tuple_ty: TypeId,
        ref_ty: TypeId,
        inner_ty: TypeId,
    },
}

struct BoxRefPlan {
    cell: ValueId,
    clos: ValueId,
    clos_ty: TypeId,
    clos_fn: JsName,
    callee_item: ItemId,
    callee_semantic: CallSemantic,
    env_pass: EnvPass,
    ref_pass: RefArgPass,
}

enum SitePlan {
    New { val: ValueId },
    Val { cell: ValueId },
    Ref(Box<BoxRefPlan>),
}

struct PreparedBoxRef {
    plan: BoxRefPlan,
    link_name: StrId,
}

enum PreparedSite {
    New { val: ValueId },
    Val { cell: ValueId },
    Ref(Box<PreparedBoxRef>),
}

fn pointee_of(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = types.peeled(ty);
    match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            Some(*pointee)
        }
        _ => None,
    }
}

fn rc_ty_for_std_op(
    op: StandardOperation,
    arguments: &[TypeId],
    result: Option<TypeId>,
    types: &TypeTable,
) -> Option<(TypeId, bool)> {
    match op {
        StandardOperation::RcNew
        | StandardOperation::RcClone
        | StandardOperation::RcFromVec
        | StandardOperation::RcFromSliceCopy
        | StandardOperation::RcFromBox
        | StandardOperation::RcFromStr
        | StandardOperation::RcFromString => result.map(|ty| (ty, false)),
        StandardOperation::RcDeref
        | StandardOperation::RcDrop
        | StandardOperation::RcSameAlloc
        | StandardOperation::RcPtrEq => arguments
            .first()
            .and_then(|&a| pointee_of(types, a))
            .map(|ty| (ty, false)),
        StandardOperation::RcStrongCount
        | StandardOperation::RcGetMut
        | StandardOperation::RcMakeMut => arguments
            .first()
            .and_then(|&a| pointee_of(types, a))
            .map(|ty| (ty, true)),
        StandardOperation::RcTryUnwrap => arguments
            .first()
            .map(|&a| (pointee_of(types, a).unwrap_or(a), true)),
        _ => None,
    }
}

fn rc_payload_is_deeply_freeze(interns: &Interns, rc_ty: TypeId) -> bool {
    let Some(desc) = interns.types.get(rc_ty) else {
        return false;
    };
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return false;
    };
    args.first()
        .is_some_and(|&payload_ty| super::common::is_freeze_box_payload(interns, payload_ty, 24))
}

struct DeadHostMarkerStubs {
    /// Internal functions only ever targeted by unconditionally intercepted host calls
    /// (`Extern`, `Block`, `Map`, or `HostPayload::Marker` other than `BoxVal`/`VecArr`). Their
    /// Rust fallback bodies (e.g. `host_box_ref`'s dead `host_box_alive` probe or `host_box_new`'s
    /// dead `drop(value)`) never execute at runtime in JS.
    dead_intercepted: BTreeSet<JsName>,
    /// Internal `host_box_val::<T>` fallback stubs whose only callers are `HostIntrinsic::BoxVal`
    /// markers and whose bodies only perform `HostIntrinsic::BoxRef` on their `HostBox<T>`
    /// parameter. Leaving these bodies untouched avoids both false disqualification and rewriting
    /// a `Tagged` boxed fallback body into unboxed `RawFromJs`.
    pure_boxval: BTreeSet<JsName>,
}

fn mark_const_tree_fn_refs(
    tree: &ConstTree,
    interns: &Interns,
    non_intercepted: &mut BTreeSet<JsName>,
) -> bool {
    let mut stack: Vec<&ConstTree> = vec![tree];
    while let Some(cur) = stack.pop() {
        match cur {
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. } => {}
            ConstTree::Aggregate(items)
            | ConstTree::Variant { fields: items, .. }
            | ConstTree::Slice(items)
            | ConstTree::ConstSlot {
                elements: items, ..
            } => {
                stack.extend(items.iter());
            }
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Dyn { data, vtable, .. } => {
                let Some(s) = interns.str(*vtable) else {
                    return false;
                };
                non_intercepted.insert(JsName::new(s.to_owned()));
                stack.push(data);
            }
            ConstTree::Global { target, .. } => {
                if let GlobalReference::Function(d) = target {
                    let Some(s) = interns.str(d.link_name) else {
                        return false;
                    };
                    non_intercepted.insert(JsName::new(s.to_owned()));
                }
            }
        }
    }
    true
}

fn mark_type_fn_refs(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    non_intercepted: &mut BTreeSet<JsName>,
) -> bool {
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = Vec::with_capacity(func.values.len() + func.cells.len());
    for v in func.values.iter() {
        stack.push(v.ty);
    }
    for c in func.cells.iter() {
        stack.push(c.ty);
    }
    let mark_item = |item: ItemId, out: &mut BTreeSet<JsName>| {
        if let Some(entry) = items.get(&item) {
            out.insert(JsName::new(entry.name.clone()));
        }
    };
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let Some(desc) = interns.types.get(ty) else {
            continue;
        };
        if desc.js.peeled != ty {
            stack.push(desc.js.peeled);
        }
        if let Some(tf) = desc.js.transparent {
            stack.push(tf.ty);
        }
        match &desc.kind {
            TypeKind::Closure {
                def,
                upvars,
                fn_pointer_shim,
            } => {
                mark_item(
                    ItemId {
                        definition: *def,
                        instantiation: ty.0,
                    },
                    non_intercepted,
                );
                if let Some(shim) = fn_pointer_shim {
                    let Some(s) = interns.str(shim.link_name) else {
                        return false;
                    };
                    non_intercepted.insert(JsName::new(s.to_owned()));
                    mark_item(shim.item, non_intercepted);
                }
                stack.extend_from_slice(upvars);
            }
            TypeKind::CoroutineClosure { def, upvars } => {
                mark_item(
                    ItemId {
                        definition: *def,
                        instantiation: ty.0,
                    },
                    non_intercepted,
                );
                stack.extend_from_slice(upvars);
            }
            TypeKind::FnDef { def, instance, .. } => {
                mark_item(
                    ItemId {
                        definition: *def,
                        instantiation: ty.0,
                    },
                    non_intercepted,
                );
                if let Some(d) = instance {
                    let Some(s) = interns.str(d.link_name) else {
                        return false;
                    };
                    non_intercepted.insert(JsName::new(s.to_owned()));
                    mark_item(d.item, non_intercepted);
                }
            }
            TypeKind::Tuple(elems) => stack.extend_from_slice(elems),
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Reference {
                pointee: element, ..
            }
            | TypeKind::RawPointer {
                pointee: element, ..
            }
            | TypeKind::Pattern(element) => stack.push(*element),
            TypeKind::Adt { args, kind, .. } => {
                stack.extend_from_slice(args);
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        for f in fields {
                            stack.push(f.ty);
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            for f in &v.fields {
                                stack.push(f.ty);
                            }
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Coroutine(coro) => {
                stack.extend_from_slice(&coro.upvars);
                for s in &coro.saved_locals {
                    stack.push(s.ty);
                }
            }
            _ => {}
        }
    }
    true
}

fn is_pure_boxval_fallback_stub(func: &Func, interns: &Interns) -> bool {
    if func.sig.arguments.len() != 1 {
        return false;
    }
    let Some(param_inner) = host_box_adt_inner_ty(&interns.types, func.sig.arguments[0]) else {
        return false;
    };
    let doms = Dominators::of(func);
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in blk.all_ops() {
            let Some(intr) = call_host_intrinsic(op, interns) else {
                continue;
            };
            match intr {
                HostIntrinsic::BoxRef => {
                    let OpKind::Call { args, .. } = &op.kind else {
                        return false;
                    };
                    if args.len() != 2
                        || host_box_adt_inner_ty(&interns.types, func.values[args[0]].ty)
                            != Some(param_inner)
                    {
                        return false;
                    }
                }
                HostIntrinsic::BoxNew
                | HostIntrinsic::BoxVal
                | HostIntrinsic::BoxMut
                | HostIntrinsic::BoxTake
                | HostIntrinsic::BoxDrop
                | HostIntrinsic::BoxAlive => return false,
                _ => {}
            }
        }
    }
    true
}

fn collect_dead_host_marker_stubs(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> Option<DeadHostMarkerStubs> {
    let mut intercepted_targets: BTreeSet<JsName> = BTreeSet::new();
    let mut boxval_targets: BTreeSet<JsName> = BTreeSet::new();
    let mut non_intercepted: BTreeSet<JsName> = BTreeSet::new();

    for fname in live {
        let Some(item) = table.get(fname) else {
            continue;
        };
        if item.kind != ItemKind::Fn {
            non_intercepted.extend(item.refs.iter().cloned());
            continue;
        }
        let Some(func_res) = funcs.get(fname) else {
            non_intercepted.extend(item.refs.iter().cloned());
            continue;
        };
        let Ok(func) = func_res else {
            return None;
        };
        let interns = item.jir.interns()?;
        if !mark_type_fn_refs(func, interns, items, &mut non_intercepted) {
            return None;
        }
        for blk in &func.blocks {
            for op in blk.all_ops() {
                match &op.kind {
                    OpKind::Call {
                        callee, semantic, ..
                    } => {
                        if let Some(payload) = semantic.host_payload() {
                            for (_, helper) in payload.helpers() {
                                let s = interns.str(helper.link_name)?;
                                non_intercepted.insert(JsName::new(s.to_owned()));
                            }
                        }
                        if let RCallee::Direct { link_name, .. } = callee {
                            let name_str = interns.str(*link_name)?;
                            let target = JsName::new(name_str.to_owned());
                            match semantic.host_payload() {
                                Some(HostPayload::Extern(bytes) | HostPayload::Block(bytes))
                                    if interns.bytes(*bytes).is_some() =>
                                {
                                    intercepted_targets.insert(target);
                                }
                                Some(HostPayload::Map { marker })
                                    if interns.str(*marker).is_some() =>
                                {
                                    intercepted_targets.insert(target);
                                }
                                Some(HostPayload::Marker { .. }) => {
                                    match call_host_intrinsic(op, interns) {
                                        Some(HostIntrinsic::BoxVal) => {
                                            boxval_targets.insert(target);
                                        }
                                        Some(intr) if intr != HostIntrinsic::VecArr => {
                                            intercepted_targets.insert(target);
                                        }
                                        _ => {
                                            non_intercepted.insert(target);
                                        }
                                    }
                                }
                                _ => {
                                    non_intercepted.insert(target);
                                }
                            }
                        }
                    }
                    OpKind::Host { payload, .. } => {
                        for (_, helper) in payload.helpers() {
                            let s = interns.str(helper.link_name)?;
                            non_intercepted.insert(JsName::new(s.to_owned()));
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    } => {
                        let s = interns.str(target.link_name)?;
                        non_intercepted.insert(JsName::new(s.to_owned()));
                    }
                    OpKind::Const(tree) => {
                        if !mark_const_tree_fn_refs(tree, interns, &mut non_intercepted) {
                            return None;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let is_internal_fn = |fname: &JsName| {
        live.contains(fname)
            && table
                .get(fname)
                .is_some_and(|it| it.kind == ItemKind::Fn && it.linkage == Linkage::Internal)
    };

    let dead_intercepted = intercepted_targets
        .iter()
        .filter(|fname| {
            !non_intercepted.contains(*fname)
                && !boxval_targets.contains(*fname)
                && is_internal_fn(fname)
        })
        .cloned()
        .collect();

    let pure_boxval = boxval_targets
        .iter()
        .filter(|fname| {
            if non_intercepted.contains(*fname)
                || intercepted_targets.contains(*fname)
                || !is_internal_fn(fname)
            {
                return false;
            }
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(*fname),
                table.get(*fname).and_then(|it| it.jir.interns()),
            ) else {
                return false;
            };
            is_pure_boxval_fallback_stub(func, interns)
        })
        .cloned()
        .collect();

    Some(DeadHostMarkerStubs {
        dead_intercepted,
        pure_boxval,
    })
}

fn compute_eligibility_facts(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    dead_intercepted: &BTreeSet<JsName>,
) -> UnboxEligibilityFacts {
    let mut has_active_string_drop = false;
    let mut has_string_capacity_observed = false;
    let mut active_drop_tys: BTreeSet<TypeId> = BTreeSet::new();
    let mut committed_rc_candidates: BTreeSet<TypeId> = BTreeSet::new();
    let mut disqualified_rc: BTreeSet<TypeId> = BTreeSet::new();

    // 1. Collect all types retaining an active `OpKind::Drop` after `PostReprPruneDrops`,
    //    and check whether any live function observes `String::capacity()`. Unboxing
    //    `HostBox<String>` / `HostBox<Option<String>>` strips `.cap` and re-wraps with
    //    `cap: s.length`, which is only observationally sound when `String::capacity` is dead.
    for fname in live {
        if dead_intercepted.contains(fname) {
            continue;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(fname),
            table.get(fname).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let types = &interns.types;
        let doms = Dominators::of(func);
        for (bi, blk) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            for op in blk.all_ops() {
                if let OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::StringCapacity
                            | StandardOperation::NativeStrCapacity,
                        ),
                    ..
                } = &op.kind
                {
                    has_string_capacity_observed = true;
                    continue;
                }
                let OpKind::Drop { root, path, glue } = &op.kind else {
                    continue;
                };
                if matches!(glue, DropGlue::None) {
                    continue;
                }
                if let Some(pty) = place_ty_of(func, types, *root, path) {
                    active_drop_tys.insert(pty);
                    active_drop_tys.insert(types.peeled(pty));
                    if types
                        .get(pty)
                        .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
                    {
                        has_active_string_drop = true;
                    }
                }
                if let DropGlue::Direct(target) = glue {
                    if let Some(gitem) = interns.str(target.link_name).and_then(|s| table.get(s)) {
                        match gitem.jir.semantic() {
                            Some(BodySemantic::Standard(StandardOperation::StringDrop)) => {
                                has_active_string_drop = true;
                            }
                            Some(BodySemantic::DropGlue { ty, .. }) => {
                                active_drop_tys.insert(ty);
                                if gitem
                                    .jir
                                    .interns()
                                    .and_then(|gi| gi.types.get(ty))
                                    .is_some_and(|d| {
                                        d.candidate() == RepresentationCandidate::String
                                    })
                                {
                                    has_active_string_drop = true;
                                }
                            }
                            Some(BodySemantic::Standard(StandardOperation::RcDrop)) => {
                                if let (Some(sig), Some(gi)) = (
                                    gitem.jir.body_ref().and_then(BodyRef::fn_signature),
                                    gitem.jir.interns(),
                                ) {
                                    if let Some((rc_ty, _)) = rc_ty_for_std_op(
                                        StandardOperation::RcDrop,
                                        &sig.arguments,
                                        Some(sig.result),
                                        &gi.types,
                                    ) {
                                        active_drop_tys.insert(rc_ty);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    // 2. Discover `Rc<T>` / `Arc<T>` types committed to `rc_cell` (`NativeBody` items removed
    //    from `funcs` by `WithoutReprBodiesGuard`) with zero refcount-observing ops.
    for fname in live {
        let Some(item) = table.get(fname) else {
            continue;
        };
        if item.kind != ItemKind::Fn {
            continue;
        }
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let is_committed_native = !funcs.contains_key(fname);
        match item.jir.semantic() {
            Some(BodySemantic::DropGlue { ty, .. }) => {
                if interns.types.get(ty).is_some_and(|d| {
                    matches!(
                        d.candidate(),
                        RepresentationCandidate::Rc | RepresentationCandidate::Arc
                    )
                }) {
                    if is_committed_native && rc_payload_is_deeply_freeze(interns, ty) {
                        committed_rc_candidates.insert(ty);
                    } else {
                        disqualified_rc.insert(ty);
                    }
                }
            }
            Some(BodySemantic::Standard(std_op)) => {
                if matches!(
                    std_op,
                    StandardOperation::StringCapacity | StandardOperation::NativeStrCapacity
                ) {
                    has_string_capacity_observed = true;
                }
                if let Some(sig) = item.jir.body_ref().and_then(BodyRef::fn_signature) {
                    if let Some((rc_ty, is_counted_op)) =
                        rc_ty_for_std_op(std_op, &sig.arguments, Some(sig.result), &interns.types)
                    {
                        if is_counted_op
                            || !is_committed_native
                            || !rc_payload_is_deeply_freeze(interns, rc_ty)
                        {
                            disqualified_rc.insert(rc_ty);
                        } else {
                            committed_rc_candidates.insert(rc_ty);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Also inspect `ItemIndex` entries for live `Rc` items (covers synthetic unit tests where
    // `ItemEntry::standard` carries `StandardOperation::Rc*` without `LinkItem::jir` bodies).
    for entry in items.values() {
        let Some(std_op) = entry.standard else {
            continue;
        };
        let name = JsName::new(entry.name.clone());
        if !live.contains(&name) {
            continue;
        }
        if matches!(
            std_op,
            StandardOperation::StringCapacity | StandardOperation::NativeStrCapacity
        ) {
            has_string_capacity_observed = true;
        }
        let Some(interns) = table.get(&name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let is_committed_native = !funcs.contains_key(&name);
        if let Some((rc_ty, is_counted_op)) =
            rc_ty_for_std_op(std_op, &entry.arguments, entry.result, &interns.types)
        {
            if is_counted_op || !is_committed_native || !rc_payload_is_deeply_freeze(interns, rc_ty)
            {
                disqualified_rc.insert(rc_ty);
            } else {
                committed_rc_candidates.insert(rc_ty);
            }
        }
    }

    let committed_rc_tys = committed_rc_candidates
        .into_iter()
        .filter(|ty| !disqualified_rc.contains(ty) && !active_drop_tys.contains(ty))
        .collect();

    UnboxEligibilityFacts {
        allow_native_string: !has_active_string_drop && !has_string_capacity_observed,
        committed_rc_tys,
        active_drop_tys,
    }
}

fn payload_is_structurally_drop_free(
    types: &TypeTable,
    payload_ty: TypeId,
    facts: &UnboxEligibilityFacts,
) -> bool {
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![payload_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        if visited.len() > 256 {
            return false;
        }
        let Some(desc) = types.get(ty) else {
            return false;
        };
        if !desc.layout.needs_drop() {
            continue;
        }
        let peeled = types.peeled(ty);
        if facts.committed_rc_tys.contains(&ty) || facts.committed_rc_tys.contains(&peeled) {
            continue;
        }
        if facts.active_drop_tys.contains(&ty) {
            return false;
        }
        if let TypeKind::Adt { args, .. } = &desc.kind {
            match desc.boundary_kind() {
                BoundaryKind::StdHashMap
                    if args.len() == 3 && desc.allocator() != AllocatorIdentity::Custom =>
                {
                    stack.extend_from_slice(&args[..3]);
                    continue;
                }
                BoundaryKind::StdHashSet
                    if args.len() == 2 && desc.allocator() != AllocatorIdentity::Custom =>
                {
                    stack.extend_from_slice(&args[..2]);
                    continue;
                }
                BoundaryKind::HostHashMap if args.len() == 2 => {
                    stack.extend_from_slice(&args[..2]);
                    continue;
                }
                BoundaryKind::HostHashSet if args.len() == 1 => {
                    stack.push(args[0]);
                    continue;
                }
                BoundaryKind::BTreeMap
                    if args.len() >= 2 && desc.allocator() == AllocatorIdentity::Global =>
                {
                    stack.extend_from_slice(&args[..2]);
                    continue;
                }
                BoundaryKind::BTreeSet
                    if !args.is_empty() && desc.allocator() == AllocatorIdentity::Global =>
                {
                    stack.push(args[0]);
                    continue;
                }
                _ => {}
            }
        }
        if desc.layout.has_own_drop() {
            let TypeKind::Adt { args, .. } = &desc.kind else {
                return false;
            };
            if desc.allocator() != AllocatorIdentity::Global {
                return false;
            }
            match desc.candidate() {
                RepresentationCandidate::String if facts.allow_native_string => continue,
                RepresentationCandidate::Vec | RepresentationCandidate::Box => {
                    let Some(&elem) = args.first() else {
                        return false;
                    };
                    stack.push(elem);
                    continue;
                }
                RepresentationCandidate::BTreeMap => {
                    if args.len() < 2 {
                        return false;
                    }
                    stack.push(args[0]);
                    stack.push(args[1]);
                    continue;
                }
                _ => return false,
            }
        }
        match &desc.kind {
            TypeKind::Str => {}
            TypeKind::Tuple(elems) => stack.extend_from_slice(elems),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => stack.push(*element),
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend_from_slice(upvars);
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for f in fields {
                    stack.push(f.ty);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                for v in variants {
                    for f in &v.fields {
                        stack.push(f.ty);
                    }
                }
            }
            _ => return false,
        }
    }
    true
}

fn classify_unboxable_scalar(types: &TypeTable, ty: TypeId) -> Option<UnboxableScalar> {
    if !is_plain_primitive_scalar(types, ty) {
        return None;
    }
    match types.get(ty)?.kind {
        TypeKind::Bool => Some(UnboxableScalar::Bool),
        TypeKind::Char => Some(UnboxableScalar::Char),
        TypeKind::Integer {
            signed,
            width: width @ (IntWidth::W8 | IntWidth::W16 | IntWidth::W32),
        } => Some(UnboxableScalar::Int { signed, width }),
        TypeKind::Float(width @ (FloatWidth::F32 | FloatWidth::F64)) => {
            Some(UnboxableScalar::Float(width))
        }
        _ => None,
    }
}

fn classify_non_float_scalar(types: &TypeTable, ty: TypeId) -> Option<UnboxableNonFloatScalar> {
    match classify_unboxable_scalar(types, ty)? {
        UnboxableScalar::Bool => Some(UnboxableNonFloatScalar::Bool),
        UnboxableScalar::Char => Some(UnboxableNonFloatScalar::Char),
        UnboxableScalar::Int { signed, width } => {
            Some(UnboxableNonFloatScalar::Int { signed, width })
        }
        UnboxableScalar::Float(_) => None,
    }
}

fn is_thin_str_ref_ty(types: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = types.get(ty) else {
        return false;
    };
    if desc.js.transparent.is_some()
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.layout.needs_drop()
        || desc.js.needs_clone
        || desc.js.is_indirect
        || desc.js.pointer_form() != Some(PointerForm::Str)
    {
        return false;
    }
    matches!(
        desc.kind,
        TypeKind::Reference {
            pointee,
            mutable: false
        } if matches!(types.get(pointee).map(|d| &d.kind), Some(TypeKind::Str))
    )
}

fn is_native_string_ty(types: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = types.get(ty) else {
        return false;
    };
    desc.candidate() == RepresentationCandidate::String
        && desc.abi() == NominalAbi::Rust
        && desc.boundary() == PinnedBoundary::None
        && desc.layout.is_sized()
        && !desc.layout.is_zst()
        && desc.js.transparent.is_none()
}

fn is_eligible_rcfree_ty(types: &TypeTable, ty: TypeId, facts: &UnboxEligibilityFacts) -> bool {
    if !facts.committed_rc_tys.contains(&ty) {
        return false;
    }
    let Some(desc) = types.get(ty) else {
        return false;
    };
    if !matches!(
        desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) || desc.allocator() != AllocatorIdentity::Global
        || desc.abi() != NominalAbi::Rust
        || desc.boundary() != PinnedBoundary::None
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
    {
        return false;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return false;
    };
    let Some(&payload_ty) = args.first() else {
        return false;
    };
    payload_is_structurally_drop_free(types, payload_ty, facts)
}

fn std_option_payload(types: &TypeTable, ty: TypeId, require_null_niche: bool) -> Option<TypeId> {
    let desc = types.get(ty)?;
    if desc.boundary_kind() != BoundaryKind::Option
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.layout.has_own_drop()
        || desc.js.is_indirect
        || desc.js.transparent.is_some()
        || desc.js.pointer_form().is_some()
    {
        return None;
    }
    let repr = types.enum_repr(ty)?;
    let (none_variant, some_variant) = match repr {
        EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
            none_variant,
            some_variant,
        }) => (Some(none_variant), Some(some_variant)),
        EnumRepr::Specialized(
            SpecializedEnumRepr::SentinelNiche {
                none_variant,
                some_variant,
                ..
            }
            | SpecializedEnumRepr::ZeroNicheU32 {
                none_variant,
                some_variant,
                ..
            },
        ) if !require_null_niche => (Some(none_variant), Some(some_variant)),
        EnumRepr::Specialized(SpecializedEnumRepr::TaggedInt(_)) if !require_null_niche => {
            (None, None)
        }
        _ => return None,
    };
    let TypeKind::Adt {
        args,
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if let (Some(nv), Some(sv)) = (none_variant, some_variant) {
        let none_v = variants.get(nv)?;
        let some_v = variants.get(sv)?;
        if !none_v.fields.is_empty() || some_v.fields.len() != 1 {
            return None;
        }
        return Some(some_v.fields.iter().next()?.ty);
    }
    if variants.len() != 2 || args.len() != 1 {
        return None;
    }
    let has_empty = variants.iter().any(|v| v.fields.is_empty());
    let payload_ty = variants
        .iter()
        .find(|v| v.fields.len() == 1)
        .and_then(|v| v.fields.iter().next())
        .map(|f| f.ty)?;
    (has_empty && payload_ty == args[0]).then_some(payload_ty)
}

fn classify_unboxable_target(
    types: &TypeTable,
    ty: TypeId,
    facts: &UnboxEligibilityFacts,
) -> Option<UnboxableTarget> {
    if let Some(scalar) = classify_unboxable_scalar(types, ty) {
        return Some(UnboxableTarget::Scalar(scalar));
    }
    if is_thin_str_ref_ty(types, ty) {
        return Some(UnboxableTarget::ThinStrRef);
    }
    if facts.allow_native_string && is_native_string_ty(types, ty) {
        return Some(UnboxableTarget::NativeString);
    }
    if is_eligible_rcfree_ty(types, ty, facts) {
        return Some(UnboxableTarget::RcFree(ty));
    }
    // Check specialized `core::option::Option<P>` payloads.
    if let Some(payload_ty) = std_option_payload(types, ty, false) {
        let opt_desc = types.get(ty)?;
        if !opt_desc.layout.needs_drop() && !opt_desc.js.needs_clone {
            if let Some(nf) = classify_non_float_scalar(types, payload_ty) {
                return Some(UnboxableTarget::OptionScalar(nf));
            }
            if is_thin_str_ref_ty(types, payload_ty)
                && std_option_payload(types, ty, true).is_some()
            {
                return Some(UnboxableTarget::OptionThinStrRef);
            }
        }
        if std_option_payload(types, ty, true).is_some() {
            if facts.allow_native_string && is_native_string_ty(types, payload_ty) {
                return Some(UnboxableTarget::OptionNativeString);
            }
            if is_eligible_rcfree_ty(types, payload_ty, facts) {
                return Some(UnboxableTarget::OptionRcFree(payload_ty));
            }
        }
    }
    None
}

fn classify_resolved_inner(
    types: &TypeTable,
    ty: TypeId,
    facts: &UnboxEligibilityFacts,
) -> ResolvedInner {
    if types.get(ty).is_none() {
        return ResolvedInner::Unknown;
    }
    match classify_unboxable_target(types, ty, facts) {
        Some(k) => ResolvedInner::Target(k),
        None => ResolvedInner::NonEligible,
    }
}

fn host_box_adt_inner_ty(types: &TypeTable, cell_ty: TypeId) -> Option<TypeId> {
    let unwrapped = match types.get(cell_ty).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. }) => *pointee,
        _ => cell_ty,
    };
    if let Some(TypeKind::Adt { args, .. }) = types.get(unwrapped).map(|d| &d.kind) {
        if let Some(&inner) = args.first() {
            return Some(inner);
        }
    }
    None
}

fn option_some_payload_ty(types: &TypeTable, interns: &Interns, ty: TypeId) -> Option<TypeId> {
    let peeled = types.peeled(ty);
    if let Some(TypeKind::Adt { args, kind, .. }) = types.get(peeled).map(|d| &d.kind) {
        if let AdtKind::Enum { variants, .. } = kind {
            if let Some(some_variant) = variants
                .iter()
                .find(|v| interns.str(v.name) == Some("Some"))
            {
                if let Some(field) = some_variant.fields.first() {
                    return Some(field.ty);
                }
            }
        }
        if let Some(&first_arg) = args.first() {
            return Some(first_arg);
        }
    }
    None
}

fn extract_pointee_resolved(
    ref_types: &TypeTable,
    arg_ty: TypeId,
    facts: &UnboxEligibilityFacts,
) -> ResolvedInner {
    let arg_peeled = ref_types.peeled(arg_ty);
    let ref_ty = match ref_types.get(arg_peeled).map(|d| &d.kind) {
        Some(TypeKind::Tuple(elems)) if elems.len() == 1 => elems[0],
        _ => arg_ty,
    };
    match ref_types.get(ref_types.peeled(ref_ty)).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. }) => {
            classify_resolved_inner(ref_types, *pointee, facts)
        }
        _ => ResolvedInner::Unknown,
    }
}

fn resolve_closure_param_inner(
    types: &TypeTable,
    interns: &Interns,
    prog: UnboxProgramCtx<'_>,
    clos_ty: TypeId,
) -> ResolvedInner {
    let UnboxProgramCtx {
        table,
        funcs,
        items,
        facts,
        ..
    } = prog;
    let peeled = types.peeled(clos_ty);
    match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Closure { def, .. }) => {
            let item = ItemId {
                definition: *def,
                instantiation: peeled.0,
            };
            let Some(entry) = items.get(&item) else {
                return ResolvedInner::Unknown;
            };
            let cname = JsName::new(entry.name.clone());
            let callee_types = table
                .get(&cname)
                .and_then(|it| it.jir.interns())
                .map(|i| &i.types)
                .unwrap_or(types);
            let user_end = entry
                .arguments
                .len()
                .saturating_sub(usize::from(entry.caller_location));
            if let Some(user_args) = entry.arguments.get(1..user_end) {
                if user_args.len() == 1 {
                    let res = extract_pointee_resolved(callee_types, user_args[0], facts);
                    if !matches!(res, ResolvedInner::Unknown) {
                        return res;
                    }
                    if !std::ptr::eq(callee_types, types) {
                        let fallback = extract_pointee_resolved(types, user_args[0], facts);
                        if !matches!(fallback, ResolvedInner::Unknown) {
                            return fallback;
                        }
                    }
                }
            }
            if let Some(Ok(callee_fn)) = funcs.get(&cname) {
                let end = callee_fn
                    .sig
                    .arguments
                    .len()
                    .saturating_sub(usize::from(callee_fn.sig.abi.caller_location));
                if let Some(user_args) = callee_fn.sig.arguments.get(1..end) {
                    if user_args.len() == 1 {
                        return extract_pointee_resolved(callee_types, user_args[0], facts);
                    }
                }
            }
            ResolvedInner::Unknown
        }
        Some(TypeKind::FnDef { def, sig, instance }) => {
            if let Some(input) = interns
                .sigs
                .get(*sig)
                .and_then(|s| s.inputs.first().copied())
            {
                let res = extract_pointee_resolved(types, input, facts);
                if !matches!(res, ResolvedInner::Unknown) {
                    return res;
                }
            }
            let item = instance.map(|d| d.item).unwrap_or(ItemId {
                definition: *def,
                instantiation: peeled.0,
            });
            let cname = items
                .get(&item)
                .map(|e| JsName::new(e.name.clone()))
                .or_else(|| {
                    instance
                        .and_then(|d| interns.str(d.link_name))
                        .map(|s| JsName::new(s.to_owned()))
                });
            if let Some(cname) = cname {
                let callee_types = table
                    .get(&cname)
                    .and_then(|it| it.jir.interns())
                    .map(|i| &i.types)
                    .unwrap_or(types);
                if let Some(first) = items.get(&item).and_then(|e| e.arguments.first().copied()) {
                    let res = extract_pointee_resolved(callee_types, first, facts);
                    if !matches!(res, ResolvedInner::Unknown) {
                        return res;
                    }
                }
                if let Some(Ok(callee_fn)) = funcs.get(&cname) {
                    if let Some(&first) = callee_fn.sig.arguments.first() {
                        return extract_pointee_resolved(callee_types, first, facts);
                    }
                }
                if let Some(sig) = table.get(&cname).and_then(|it| it.jir.fn_signature()) {
                    if let Some(&first) = sig.arguments.first() {
                        return extract_pointee_resolved(callee_types, first, facts);
                    }
                }
            }
            ResolvedInner::Unknown
        }
        _ => ResolvedInner::Unknown,
    }
}

fn resolve_borrow_inner(
    func: &Func,
    interns: &Interns,
    prog: UnboxProgramCtx<'_>,
    args: &[ValueId],
) -> ResolvedInner {
    let [cell, clos] = args else {
        return ResolvedInner::Unknown;
    };
    let types = &interns.types;
    if let Some(inner_ty) = host_box_adt_inner_ty(types, func.values[*cell].ty) {
        return classify_resolved_inner(types, inner_ty, prog.facts);
    }
    resolve_closure_param_inner(types, interns, prog, func.values[*clos].ty)
}

#[derive(Clone, Copy)]
struct UnboxProgramCtx<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &'a BTreeSet<JsName>,
    items: &'a ItemIndex,
    facts: &'a UnboxEligibilityFacts,
}

fn classify_box_ref_func_abi(
    callee_func: &Func,
    callee_types: &TypeTable,
    is_closure: bool,
    clos_ty: TypeId,
    target: UnboxableTarget,
    facts: &UnboxEligibilityFacts,
) -> Option<(ItemId, TypeId, EnvPass, RefArgPass)> {
    if callee_func.sig.abi.caller_location || callee_func.sig.abi.spread.is_some() {
        return None;
    }
    let (env_pass, ref_pass) = if is_closure {
        if callee_func.sig.arguments.len() != 2 || callee_func.params().len() != 2 {
            return None;
        }
        let arg0 = callee_func.sig.arguments[0];
        let arg1 = callee_func.sig.arguments[1];
        if callee_func.values[callee_func.params()[0]].ty != arg0
            || callee_func.values[callee_func.params()[1]].ty != arg1
        {
            return None;
        }
        let env_pass = if arg0 == clos_ty {
            EnvPass::ByValue
        } else if let Some(TypeKind::Reference { pointee, mutable }) =
            callee_types.get(arg0).map(|d| &d.kind)
        {
            // `build_box_ref_direct_call` emits no `OpKind::Drop` for an `EnvPass::ByRef`
            // closure; reject `Drop`-carrying closure environments so drop glue is never skipped.
            if *pointee != clos_ty
                || callee_types
                    .get(clos_ty)
                    .is_none_or(|d| d.layout.needs_drop())
            {
                return None;
            }
            EnvPass::ByRef {
                env_ref_ty: arg0,
                mutable: *mutable,
            }
        } else {
            return None;
        };
        let ref_pass = match callee_types.get(arg1).map(|d| &d.kind)? {
            TypeKind::Reference {
                pointee,
                mutable: false,
            } if classify_unboxable_target(callee_types, *pointee, facts) == Some(target) => {
                RefArgPass::DirectRef {
                    ref_ty: arg1,
                    inner_ty: *pointee,
                }
            }
            TypeKind::Tuple(elems) if elems.len() == 1 => {
                let ref_ty = elems[0];
                let TypeKind::Reference {
                    pointee,
                    mutable: false,
                } = callee_types.get(ref_ty).map(|d| &d.kind)?
                else {
                    return None;
                };
                if classify_unboxable_target(callee_types, *pointee, facts) != Some(target) {
                    return None;
                }
                RefArgPass::Tuple1Ref {
                    tuple_ty: arg1,
                    ref_ty,
                    inner_ty: *pointee,
                }
            }
            _ => return None,
        };
        (env_pass, ref_pass)
    } else {
        if callee_func.sig.arguments.len() != 1 || callee_func.params().len() != 1 {
            return None;
        }
        let arg0 = callee_func.sig.arguments[0];
        if callee_func.values[callee_func.params()[0]].ty != arg0 {
            return None;
        }
        let TypeKind::Reference {
            pointee,
            mutable: false,
        } = callee_types.get(arg0).map(|d| &d.kind)?
        else {
            return None;
        };
        if classify_unboxable_target(callee_types, *pointee, facts) != Some(target) {
            return None;
        }
        (
            EnvPass::NoneFnDef,
            RefArgPass::DirectRef {
                ref_ty: arg0,
                inner_ty: *pointee,
            },
        )
    };
    Some((callee_func.item, callee_func.sig.result, env_pass, ref_pass))
}

/// Resolves a `FnDef` call targeting a committed `NativeBody` standard op hidden from `funcs` by
/// `WithoutReprBodiesGuard` (e.g. `state.with(Rc::clone)` or `state.with(String::len)`).
fn classify_box_ref_native_fndef_abi(
    callee_table_item: &LinkItem,
    callee_types: &TypeTable,
    fallback_item: ItemId,
    target: UnboxableTarget,
    prog: UnboxProgramCtx<'_>,
) -> Option<(ItemId, TypeId, EnvPass, RefArgPass)> {
    if callee_table_item.kind != ItemKind::Fn {
        return None;
    }
    let (arg0, res_ty) = if let Some(sig) = callee_table_item.jir.fn_signature() {
        if sig.abi.caller_location || sig.abi.spread.is_some() || sig.arguments.len() != 1 {
            return None;
        }
        (sig.arguments[0], sig.result)
    } else {
        let entry = prog.items.get(&fallback_item)?;
        if entry.caller_location || entry.arguments.len() != 1 {
            return None;
        }
        (entry.arguments[0], entry.result?)
    };
    let TypeKind::Reference {
        pointee,
        mutable: false,
    } = callee_types.get(arg0).map(|d| &d.kind)?
    else {
        return None;
    };
    if classify_unboxable_target(callee_types, *pointee, prog.facts) != Some(target) {
        return None;
    }
    let callee_item = callee_table_item
        .jir
        .body_item_id()
        .unwrap_or(fallback_item);
    Some((
        callee_item,
        res_ty,
        EnvPass::NoneFnDef,
        RefArgPass::DirectRef {
            ref_ty: arg0,
            inner_ty: *pointee,
        },
    ))
}

fn plan_box_ref_site(
    op: &Op,
    args: &[ValueId],
    target: UnboxableTarget,
    func: &Func,
    interns: &Interns,
    prog: UnboxProgramCtx<'_>,
) -> Option<BoxRefPlan> {
    let UnboxProgramCtx {
        table,
        funcs,
        live,
        items,
        facts,
    } = prog;
    let [cell, clos] = args else {
        return None;
    };
    let types = &interns.types;
    let clos_ty = func.values[*clos].ty;
    let peeled_clos = types.peeled(clos_ty);
    let (is_closure, clos_fn, fallback_item) = match types.get(peeled_clos).map(|d| &d.kind)? {
        TypeKind::Closure { def, .. } => {
            let item = ItemId {
                definition: *def,
                instantiation: peeled_clos.0,
            };
            let entry = items.get(&item)?;
            (true, JsName::new(entry.name.clone()), item)
        }
        TypeKind::FnDef { def, instance, .. } => {
            let item = instance.map(|d| d.item).unwrap_or(ItemId {
                definition: *def,
                instantiation: peeled_clos.0,
            });
            let name = items
                .get(&item)
                .map(|e| JsName::new(e.name.clone()))
                .or_else(|| {
                    instance
                        .and_then(|d| interns.str(d.link_name))
                        .map(|s| JsName::new(s.to_owned()))
                })?;
            (false, name, item)
        }
        _ => return None,
    };

    if !live.contains(&clos_fn) {
        return None;
    }
    let callee_table_item = table.get(&clos_fn)?;
    let callee_interns = callee_table_item.jir.interns()?;
    let callee_types = &callee_interns.types;
    let std_op_hint = match callee_table_item.jir.semantic() {
        Some(BodySemantic::Standard(op)) => Some(op),
        _ => items.get(&fallback_item).and_then(|e| e.standard),
    };
    let callee_semantic = std_op_hint.map_or(CallSemantic::Ordinary, CallSemantic::Standard);

    let (callee_item, callee_res_ty, env_pass, ref_pass) = match funcs.get(&clos_fn) {
        Some(Err(_)) => return None,
        Some(Ok(callee_func)) => classify_box_ref_func_abi(
            callee_func,
            callee_types,
            is_closure,
            clos_ty,
            target,
            facts,
        )?,
        None if !is_closure && std_op_hint.is_some() => classify_box_ref_native_fndef_abi(
            callee_table_item,
            callee_types,
            fallback_item,
            target,
            prog,
        )?,
        None => return None,
    };

    match op.result {
        Some(res) => {
            let res_ty = func.values[res].ty;
            if callee_res_ty != res_ty
                && !(types.is_zst(res_ty) && callee_types.is_zst(callee_res_ty))
            {
                return None;
            }
        }
        None => {
            if !callee_types.is_zst(callee_res_ty) {
                return None;
            }
        }
    }

    let inner_ty = match ref_pass {
        RefArgPass::DirectRef { inner_ty, .. } | RefArgPass::Tuple1Ref { inner_ty, .. } => inner_ty,
    };
    if !can_ensure_target_ty(types, callee_types, inner_ty, target, facts) {
        return None;
    }
    if let EnvPass::ByRef {
        env_ref_ty,
        mutable,
    } = env_pass
    {
        if !can_ensure_ref_ty(types, callee_types, env_ref_ty, clos_ty, mutable) {
            return None;
        }
    }
    match ref_pass {
        RefArgPass::DirectRef { ref_ty, inner_ty } => {
            if !can_ensure_ref_ty(types, callee_types, ref_ty, inner_ty, false) {
                return None;
            }
        }
        RefArgPass::Tuple1Ref {
            tuple_ty,
            ref_ty,
            inner_ty,
        } => {
            if !can_ensure_ref_ty(types, callee_types, ref_ty, inner_ty, false)
                || !can_ensure_tuple1_ty(types, callee_types, tuple_ty, ref_ty)
            {
                return None;
            }
        }
    }

    Some(BoxRefPlan {
        cell: *cell,
        clos: *clos,
        clos_ty,
        clos_fn,
        callee_item,
        callee_semantic,
        env_pass,
        ref_pass,
    })
}

fn can_ensure_target_ty(
    caller_types: &TypeTable,
    callee_types: &TypeTable,
    inner_ty: TypeId,
    expected: UnboxableTarget,
    facts: &UnboxEligibilityFacts,
) -> bool {
    if caller_types.get(inner_ty).is_some() {
        return classify_unboxable_target(caller_types, inner_ty, facts) == Some(expected);
    }
    let Some(desc) = callee_types.get(inner_ty) else {
        return false;
    };
    if classify_unboxable_target(callee_types, inner_ty, facts) != Some(expected) {
        return false;
    }
    match expected {
        UnboxableTarget::Scalar(_) => true,
        UnboxableTarget::ThinStrRef => {
            matches!(
                desc.kind,
                TypeKind::Reference {
                    pointee,
                    mutable: false
                } if matches!(callee_types.get(pointee).map(|d| &d.kind), Some(TypeKind::Str))
                    && (caller_types.get(pointee).is_none()
                        || matches!(caller_types.get(pointee).map(|d| &d.kind), Some(TypeKind::Str)))
            )
        }
        // ADTs (`Option`, `String`, `Rc`) carry nested `TypeId`s and `StrId`s; require `inner_ty`
        // to already be present in the caller's `TypeTable` (guaranteed whenever `HostBox<T>` or
        // `State<T>` appears in the caller) and fail closed otherwise.
        UnboxableTarget::OptionScalar(_)
        | UnboxableTarget::OptionThinStrRef
        | UnboxableTarget::NativeString
        | UnboxableTarget::OptionNativeString
        | UnboxableTarget::RcFree(_)
        | UnboxableTarget::OptionRcFree(_) => false,
    }
}

fn can_ensure_ref_ty(
    caller_types: &TypeTable,
    callee_types: &TypeTable,
    ref_ty: TypeId,
    expected_pointee: TypeId,
    expected_mutable: bool,
) -> bool {
    if let Some(existing) = caller_types.get(ref_ty) {
        return matches!(
            existing.kind,
            TypeKind::Reference { pointee, mutable }
                if pointee == expected_pointee && mutable == expected_mutable
        ) && existing.js.transparent.is_none();
    }
    let Some(desc) = callee_types.get(ref_ty) else {
        return false;
    };
    matches!(
        desc.kind,
        TypeKind::Reference { pointee, mutable }
            if pointee == expected_pointee && mutable == expected_mutable
    ) && desc.js.transparent.is_none()
        && desc.js.peeled == ref_ty
}

fn can_ensure_tuple1_ty(
    caller_types: &TypeTable,
    callee_types: &TypeTable,
    tuple_ty: TypeId,
    expected_elem: TypeId,
) -> bool {
    if let Some(existing) = caller_types.get(tuple_ty) {
        return matches!(&existing.kind, TypeKind::Tuple(elems) if elems.as_slice() == [expected_elem]);
    }
    let Some(desc) = callee_types.get(tuple_ty) else {
        return false;
    };
    if !matches!(&desc.kind, TypeKind::Tuple(elems) if elems.as_slice() == [expected_elem]) {
        return false;
    }
    let ty_available =
        |t: TypeId| t == tuple_ty || t == expected_elem || caller_types.get(t).is_some();
    ty_available(desc.js.peeled)
        && desc.js.transparent.is_none_or(|tf| ty_available(tf.ty))
        && desc.aggregate_fields().iter().all(|f| ty_available(f.ty))
}

fn ensure_target_ty_in_interns(
    next_interns: &mut Interns,
    callee_interns: &Interns,
    inner_ty: TypeId,
    expected: UnboxableTarget,
    facts: &UnboxEligibilityFacts,
) -> bool {
    if next_interns.types.get(inner_ty).is_some() {
        return classify_unboxable_target(&next_interns.types, inner_ty, facts) == Some(expected);
    }
    let Some(desc) = callee_interns.types.get(inner_ty) else {
        return false;
    };
    if classify_unboxable_target(&callee_interns.types, inner_ty, facts) != Some(expected) {
        return false;
    }
    match expected {
        UnboxableTarget::Scalar(_) => {
            let mut cloned = desc.clone();
            cloned.name = cloned
                .name
                .and_then(|s| callee_interns.str(s))
                .map(|s| next_interns.intern_str(s));
            next_interns.intern_type(cloned);
            true
        }
        UnboxableTarget::ThinStrRef => {
            let TypeKind::Reference {
                pointee,
                mutable: false,
            } = desc.kind
            else {
                return false;
            };
            if next_interns.types.get(pointee).is_none() {
                let Some(str_desc) = callee_interns.types.get(pointee) else {
                    return false;
                };
                if !matches!(str_desc.kind, TypeKind::Str) {
                    return false;
                }
                let mut cloned_str = str_desc.clone();
                cloned_str.name = cloned_str
                    .name
                    .and_then(|s| callee_interns.str(s))
                    .map(|s| next_interns.intern_str(s));
                next_interns.intern_type(cloned_str);
            }
            let mut cloned = desc.clone();
            cloned.name = cloned
                .name
                .and_then(|s| callee_interns.str(s))
                .map(|s| next_interns.intern_str(s));
            next_interns.intern_type(cloned);
            true
        }
        UnboxableTarget::OptionScalar(_)
        | UnboxableTarget::OptionThinStrRef
        | UnboxableTarget::NativeString
        | UnboxableTarget::OptionNativeString
        | UnboxableTarget::RcFree(_)
        | UnboxableTarget::OptionRcFree(_) => false,
    }
}

fn ensure_ref_ty_in_interns(
    next_interns: &mut Interns,
    callee_interns: &Interns,
    ref_ty: TypeId,
    expected_pointee: TypeId,
    expected_mutable: bool,
) -> bool {
    if next_interns.types.get(expected_pointee).is_none() {
        return false;
    }
    if let Some(existing) = next_interns.types.get(ref_ty) {
        return matches!(
            existing.kind,
            TypeKind::Reference { pointee, mutable }
                if pointee == expected_pointee && mutable == expected_mutable
        ) && existing.js.transparent.is_none();
    }
    let Some(desc) = callee_interns.types.get(ref_ty) else {
        return false;
    };
    if !matches!(
        desc.kind,
        TypeKind::Reference { pointee, mutable }
            if pointee == expected_pointee && mutable == expected_mutable
    ) || desc.js.transparent.is_some()
        || desc.js.peeled != ref_ty
    {
        return false;
    }
    let mut cloned = desc.clone();
    cloned.name = cloned
        .name
        .and_then(|s| callee_interns.str(s))
        .map(|s| next_interns.intern_str(s));
    next_interns.intern_type(cloned);
    true
}

fn ensure_tuple1_ty_in_interns(
    next_interns: &mut Interns,
    callee_interns: &Interns,
    tuple_ty: TypeId,
    expected_elem: TypeId,
) -> bool {
    if next_interns.types.get(expected_elem).is_none() {
        return false;
    }
    if let Some(existing) = next_interns.types.get(tuple_ty) {
        return matches!(&existing.kind, TypeKind::Tuple(elems) if elems.as_slice() == [expected_elem]);
    }
    let Some(desc) = callee_interns.types.get(tuple_ty) else {
        return false;
    };
    if !matches!(&desc.kind, TypeKind::Tuple(elems) if elems.as_slice() == [expected_elem]) {
        return false;
    }
    if desc.js.peeled != tuple_ty && next_interns.types.get(desc.js.peeled).is_none() {
        return false;
    }
    if desc
        .js
        .transparent
        .is_some_and(|tf| tf.ty != tuple_ty && next_interns.types.get(tf.ty).is_none())
    {
        return false;
    }
    if !desc
        .aggregate_fields()
        .iter()
        .all(|f| f.ty == expected_elem || next_interns.types.get(f.ty).is_some())
    {
        return false;
    }
    let mut cloned = desc.clone();
    cloned.name = cloned
        .name
        .and_then(|s| callee_interns.str(s))
        .map(|s| next_interns.intern_str(s));
    if let Some(fields) = cloned.js.positional_fields_mut() {
        for f in fields.iter_mut() {
            if let FieldKey::Name(s) = f.key {
                let Some(name) = callee_interns.str(s) else {
                    return false;
                };
                f.key = FieldKey::Name(next_interns.intern_str(name));
            }
        }
    }
    next_interns.intern_type(cloned);
    true
}

fn build_box_ref_direct_call(
    candidate: &mut Func,
    types: &TypeTable,
    ids: &SynthIds,
    target: UnboxableTarget,
    prepared: &PreparedBoxRef,
    orig_result: Option<ValueId>,
    origin: OriginId,
) -> (Vec<Op>, Op) {
    let plan = &prepared.plan;
    let (inner_ty, ref_ty, tuple_ty) = match plan.ref_pass {
        RefArgPass::DirectRef { ref_ty, inner_ty } => (inner_ty, ref_ty, None),
        RefArgPass::Tuple1Ref {
            tuple_ty,
            ref_ty,
            inner_ty,
        } => (inner_ty, ref_ty, Some(tuple_ty)),
    };

    let mut prefix = Vec::with_capacity(8);
    let raw = candidate.push_value(inner_ty, Carrier::Baseline, origin);
    prefix.push(host_marker_op(
        Some(raw),
        origin,
        ids.base.s_rawfromjs,
        ids.base.s_memo_synth,
        vec![plan.cell],
        target.ref_salt(),
    ));

    let ref_v = candidate.push_value(ref_ty, Carrier::Baseline, origin);
    if types.is_indirect(inner_ty) {
        prefix.push(Op {
            result: Some(ref_v),
            origin,
            kind: OpKind::BorrowView {
                root: Root::Value(raw),
                path: Vec::new(),
                mutable: false,
            },
        });
    } else {
        let tmp_cell = candidate.cells.push(CellDef {
            ty: inner_ty,
            boxed: true,
            preserve_identity: false,
            origin,
        });
        prefix.push(Op {
            result: None,
            origin,
            kind: OpKind::CellAlloc(tmp_cell),
        });
        prefix.push(Op {
            result: None,
            origin,
            kind: OpKind::CellStore {
                cell: tmp_cell,
                v: raw,
            },
        });
        prefix.push(Op {
            result: Some(ref_v),
            origin,
            kind: OpKind::BorrowView {
                root: Root::Cell(tmp_cell),
                path: Vec::new(),
                mutable: false,
            },
        });
    }

    let second_arg = if let Some(tuple_ty) = tuple_ty {
        let tup = candidate.push_value(tuple_ty, Carrier::Baseline, origin);
        prefix.push(Op {
            result: Some(tup),
            origin,
            kind: OpKind::Aggregate {
                ty: tuple_ty,
                variant: 0,
                active_field: None,
                fields: vec![ref_v],
            },
        });
        tup
    } else {
        ref_v
    };

    let mut call_args = Vec::with_capacity(2);
    match plan.env_pass {
        EnvPass::NoneFnDef => {}
        EnvPass::ByValue => call_args.push(plan.clos),
        EnvPass::ByRef {
            env_ref_ty,
            mutable,
        } => {
            let env_ref = candidate.push_value(env_ref_ty, Carrier::Baseline, origin);
            if types.is_indirect(plan.clos_ty) {
                prefix.push(Op {
                    result: Some(env_ref),
                    origin,
                    kind: OpKind::BorrowView {
                        root: Root::Value(plan.clos),
                        path: Vec::new(),
                        mutable,
                    },
                });
            } else {
                let c = candidate.cells.push(CellDef {
                    ty: plan.clos_ty,
                    boxed: !types.is_zst(plan.clos_ty),
                    preserve_identity: false,
                    origin,
                });
                prefix.push(Op {
                    result: None,
                    origin,
                    kind: OpKind::CellAlloc(c),
                });
                prefix.push(Op {
                    result: None,
                    origin,
                    kind: OpKind::CellStore {
                        cell: c,
                        v: plan.clos,
                    },
                });
                prefix.push(Op {
                    result: Some(env_ref),
                    origin,
                    kind: OpKind::BorrowView {
                        root: Root::Cell(c),
                        path: Vec::new(),
                        mutable,
                    },
                });
            }
            call_args.push(env_ref);
        }
    }
    call_args.push(second_arg);

    let call_op = Op {
        result: orig_result,
        origin,
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: plan.callee_item,
                link_name: prepared.link_name,
            },
            args: call_args,
            track_caller: CallerLocation::None,
            semantic: plan.callee_semantic.clone(),
        },
    };
    (prefix, call_op)
}

fn tag_boxval_semantic(semantic: &mut CallSemantic, marker: UnboxBoxMarker) -> bool {
    let CallSemantic::Host(HostPayload::Marker { def, .. }) = semantic else {
        return false;
    };
    *def = marker.def_id();
    true
}

fn collect_fn_sites_for_target(
    func: &Func,
    interns: &Interns,
    prog: UnboxProgramCtx<'_>,
    target: UnboxableTarget,
) -> Option<BTreeMap<(RBlockId, usize), SitePlan>> {
    let types = &interns.types;
    let doms = Dominators::of(func);
    let mut sites: BTreeMap<(RBlockId, usize), SitePlan> = BTreeMap::new();

    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for (oi, op) in blk.all_ops().enumerate() {
            let Some(intr) = call_host_intrinsic(op, interns) else {
                continue;
            };
            let OpKind::Call { args, semantic, .. } = &op.kind else {
                continue;
            };
            match intr {
                HostIntrinsic::BoxNew
                    if args.len() == 1
                        && classify_unboxable_target(
                            types,
                            func.values[args[0]].ty,
                            prog.facts,
                        ) == Some(target) =>
                {
                    let res = op.result?;
                    if !is_host_handle_like(types, func.values[res].ty) {
                        return None;
                    }
                    sites.insert((bi, oi), SitePlan::New { val: args[0] });
                }
                HostIntrinsic::BoxVal if args.len() == 1 => {
                    if let Some(res) = op.result {
                        if classify_unboxable_target(types, func.values[res].ty, prog.facts)
                            == Some(target)
                        {
                            if matches!(target.rewrite_mode(), TargetRewriteMode::Tagged { .. })
                                && !matches!(
                                    semantic,
                                    CallSemantic::Host(HostPayload::Marker { .. })
                                )
                            {
                                return None;
                            }
                            sites.insert((bi, oi), SitePlan::Val { cell: args[0] });
                        }
                    }
                }
                HostIntrinsic::BoxRef
                    if resolve_borrow_inner(func, interns, prog, args)
                        == ResolvedInner::Target(target) =>
                {
                    let plan = plan_box_ref_site(op, args, target, func, interns, prog)?;
                    sites.insert((bi, oi), SitePlan::Ref(Box::new(plan)));
                }
                _ => {}
            }
        }
    }

    Some(sites)
}

#[cfg(test)]
pub(super) fn run(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> BTreeSet<JsName> {
    run_with_count(table, funcs, live, items).0
}

#[cfg(test)]
pub(super) fn run_with_count(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> (BTreeSet<JsName>, u32) {
    let (touched, count, _) = run_with_count_cached(table, funcs, live, items, None, None);
    (touched, count)
}

#[derive(Clone, Copy)]
pub(super) struct UnboxCacheCtx<'a> {
    pub(super) cache: &'a crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache,
    pub(super) program_react_equiv: mires_object::jir::hash::Hash128,
    pub(super) items_digest: mires_object::jir::hash::Hash128,
    pub(super) live_digest: mires_object::jir::hash::Hash128,
}

fn int_width_tag(width: IntWidth) -> u8 {
    match width {
        IntWidth::W8 => 0,
        IntWidth::W16 => 1,
        IntWidth::W32 => 2,
        IntWidth::W64 => 3,
        IntWidth::W128 => 4,
    }
}

fn hash_unboxable_scalar(h: &mut mires_object::jir::hash::Hasher128, scalar: UnboxableScalar) {
    match scalar {
        UnboxableScalar::Bool => h.write(&[0]),
        UnboxableScalar::Char => h.write(&[1]),
        UnboxableScalar::Int { signed, width } => {
            h.write(&[2, u8::from(signed), int_width_tag(width)]);
        }
        UnboxableScalar::Float(fw) => {
            let w = match fw {
                FloatWidth::F16 => 0u8,
                FloatWidth::F32 => 1,
                FloatWidth::F64 => 2,
                FloatWidth::F128 => 3,
            };
            h.write(&[3, w]);
        }
    }
}

fn hash_unboxable_target(h: &mut mires_object::jir::hash::Hasher128, target: UnboxableTarget) {
    match target {
        UnboxableTarget::Scalar(s) => {
            h.write(&[0]);
            hash_unboxable_scalar(h, s);
        }
        UnboxableTarget::ThinStrRef => h.write(&[1]),
        UnboxableTarget::OptionScalar(ns) => {
            h.write(&[2]);
            match ns {
                UnboxableNonFloatScalar::Bool => h.write(&[0]),
                UnboxableNonFloatScalar::Char => h.write(&[1]),
                UnboxableNonFloatScalar::Int { signed, width } => {
                    h.write(&[2, u8::from(signed), int_width_tag(width)]);
                }
            }
        }
        UnboxableTarget::OptionThinStrRef => h.write(&[3]),
        UnboxableTarget::NativeString => h.write(&[4]),
        UnboxableTarget::OptionNativeString => h.write(&[5]),
        UnboxableTarget::RcFree(ty) => {
            h.write(&[6]);
            h.write(&ty.0.to_le_bytes());
        }
        UnboxableTarget::OptionRcFree(ty) => {
            h.write(&[7]);
            h.write(&ty.0.to_le_bytes());
        }
    }
}

fn hash_eligibility_facts(
    h: &mut mires_object::jir::hash::Hasher128,
    facts: &UnboxEligibilityFacts,
) {
    h.write(&[u8::from(facts.allow_native_string)]);
    h.write(&(facts.committed_rc_tys.len() as u64).to_le_bytes());
    for ty in &facts.committed_rc_tys {
        h.write(&ty.0.to_le_bytes());
    }
    h.write(&(facts.active_drop_tys.len() as u64).to_le_bytes());
    for ty in &facts.active_drop_tys {
        h.write(&ty.0.to_le_bytes());
    }
}

fn hash_eligibility_env(
    h: &mut mires_object::jir::hash::Hasher128,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) {
    for fname in live {
        h.write(&[u8::from(funcs.contains_key(fname))]);
        let Some(item) = table.get(fname) else {
            h.write(&[0]);
            continue;
        };
        h.write(&[u8::from(item.linkage == Linkage::Internal)]);
        if item.kind != ItemKind::Fn {
            h.write(&[1]);
            continue;
        }
        let Some(interns) = item.jir.interns() else {
            h.write(&[2]);
            continue;
        };
        match item.jir.semantic() {
            Some(BodySemantic::DropGlue { ty, .. }) => {
                h.write(&[3]);
                h.write(&ty.0.to_le_bytes());
                let is_string = interns
                    .types
                    .get(ty)
                    .is_some_and(|d| d.candidate() == RepresentationCandidate::String);
                let is_rc_or_arc = interns.types.get(ty).is_some_and(|d| {
                    matches!(
                        d.candidate(),
                        RepresentationCandidate::Rc | RepresentationCandidate::Arc
                    )
                });
                let freeze = is_rc_or_arc && rc_payload_is_deeply_freeze(interns, ty);
                h.write(&[
                    u8::from(is_string),
                    u8::from(is_rc_or_arc),
                    u8::from(freeze),
                ]);
            }
            Some(BodySemantic::Standard(std_op)) => {
                h.write(&[
                    4,
                    u8::from(matches!(std_op, StandardOperation::StringDrop)),
                    u8::from(matches!(
                        std_op,
                        StandardOperation::StringCapacity | StandardOperation::NativeStrCapacity
                    )),
                ]);
                if let Some(sig) = item.jir.body_ref().and_then(BodyRef::fn_signature) {
                    if let Some((rc_ty, is_counted_op)) =
                        rc_ty_for_std_op(std_op, &sig.arguments, Some(sig.result), &interns.types)
                    {
                        let freeze = rc_payload_is_deeply_freeze(interns, rc_ty);
                        h.write(&[1, u8::from(is_counted_op), u8::from(freeze)]);
                        h.write(&rc_ty.0.to_le_bytes());
                    } else {
                        h.write(&[0]);
                    }
                } else {
                    h.write(&[2]);
                }
            }
            _ => h.write(&[5]),
        }
    }
    for entry in items.values() {
        let Some(std_op) = entry.standard else {
            continue;
        };
        let name = JsName::new(entry.name.clone());
        if !live.contains(&name) {
            continue;
        }
        h.write(&[
            u8::from(funcs.contains_key(&name)),
            u8::from(matches!(
                std_op,
                StandardOperation::StringCapacity | StandardOperation::NativeStrCapacity
            )),
        ]);
        let Some(interns) = table.get(&name).and_then(|it| it.jir.interns()) else {
            h.write(&[0]);
            continue;
        };
        if let Some((rc_ty, is_counted_op)) =
            rc_ty_for_std_op(std_op, &entry.arguments, entry.result, &interns.types)
        {
            let freeze = rc_payload_is_deeply_freeze(interns, rc_ty);
            h.write(&[1, u8::from(is_counted_op), u8::from(freeze)]);
            h.write(&rc_ty.0.to_le_bytes());
        } else {
            h.write(&[2]);
        }
    }
}

enum Phase1FnAudit {
    FailClosed,
    Ok {
        seen: Vec<UnboxableTarget>,
        disq: Vec<UnboxableTarget>,
    },
}

fn is_inlined_host_box_err_call(op: &Op, interns: &Interns) -> bool {
    matches!(
        &op.kind,
        OpKind::Call {
            callee: RCallee::Runtime {
                member,
                sysroot: false,
            },
            ..
        } if matches!(interns.str(*member), Some("box_val" | "box_mut"))
    )
}

fn audit_box_take_op(
    op: &Op,
    args: &[ValueId],
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    facts: &UnboxEligibilityFacts,
    disq: &mut Vec<UnboxableTarget>,
) -> bool {
    if args.len() != 1 {
        return false;
    }
    let from_adt = host_box_adt_inner_ty(types, func.values[args[0]].ty)
        .map(|u| classify_resolved_inner(types, u, facts));
    let from_opt = op
        .result
        .and_then(|res| option_some_payload_ty(types, interns, func.values[res].ty))
        .map(|u| classify_resolved_inner(types, u, facts));
    let mut resolved_any = false;
    for r in [from_adt, from_opt].into_iter().flatten() {
        match r {
            ResolvedInner::Unknown => return false,
            ResolvedInner::NonEligible => resolved_any = true,
            ResolvedInner::Target(k) => {
                resolved_any = true;
                disq.push(k);
            }
        }
    }
    resolved_any
}

fn audit_phase1_one_fn(fname: &JsName, prog: UnboxProgramCtx<'_>) -> Phase1FnAudit {
    let UnboxProgramCtx {
        table,
        funcs,
        facts,
        ..
    } = prog;
    let Some(item) = table.get(fname) else {
        return Phase1FnAudit::Ok {
            seen: Vec::new(),
            disq: Vec::new(),
        };
    };
    if item.kind != ItemKind::Fn {
        return Phase1FnAudit::Ok {
            seen: Vec::new(),
            disq: Vec::new(),
        };
    }
    let Some(func_res) = funcs.get(fname) else {
        return Phase1FnAudit::Ok {
            seen: Vec::new(),
            disq: Vec::new(),
        };
    };
    // A declined live function cannot be audited or rewritten -> fail closed globally.
    let Ok(func) = func_res else {
        return Phase1FnAudit::FailClosed;
    };
    let Some(interns) = item.jir.interns() else {
        return Phase1FnAudit::FailClosed;
    };
    let has_box_intr = func.blocks.iter().any(|blk| {
        blk.all_ops().any(|op| {
            is_inlined_host_box_err_call(op, interns)
                || matches!(
                    call_host_intrinsic(op, interns),
                    Some(
                        HostIntrinsic::BoxNew
                            | HostIntrinsic::BoxVal
                            | HostIntrinsic::BoxRef
                            | HostIntrinsic::BoxMut
                            | HostIntrinsic::BoxTake
                            | HostIntrinsic::BoxDrop
                            | HostIntrinsic::BoxAlive
                    )
                )
        })
    });
    if !has_box_intr {
        return Phase1FnAudit::Ok {
            seen: Vec::new(),
            disq: Vec::new(),
        };
    }
    let types = &interns.types;
    let doms = Dominators::of(func);
    let mut seen: Vec<UnboxableTarget> = Vec::new();
    let mut disq: Vec<UnboxableTarget> = Vec::new();

    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in blk.all_ops() {
            // Post-repr `try_inline_host_box_borrow_closures` rewrites `BoxRef`/`BoxMut` into
            // direct `cell.$b`/`cell.$v` `PropGet` accesses with a cold `__rt.box_val(cell)` /
            // `__rt.box_mut(cell, undefined)` throw path. Any `HostBox<T>` reaching such a site
            // still expects the `{ $v, $b }` wrapper and must not be unboxed to a raw value.
            if is_inlined_host_box_err_call(op, interns) {
                let OpKind::Call { args, .. } = &op.kind else {
                    return Phase1FnAudit::FailClosed;
                };
                let Some(&cell_arg) = args.first() else {
                    return Phase1FnAudit::FailClosed;
                };
                let Some(inner) = host_box_adt_inner_ty(types, func.values[cell_arg].ty) else {
                    return Phase1FnAudit::FailClosed;
                };
                match classify_resolved_inner(types, inner, facts) {
                    ResolvedInner::Unknown => return Phase1FnAudit::FailClosed,
                    ResolvedInner::NonEligible => {}
                    ResolvedInner::Target(k) => disq.push(k),
                }
                continue;
            }
            let Some(intr) = call_host_intrinsic(op, interns) else {
                continue;
            };
            if !matches!(
                intr,
                HostIntrinsic::BoxNew
                    | HostIntrinsic::BoxVal
                    | HostIntrinsic::BoxRef
                    | HostIntrinsic::BoxMut
                    | HostIntrinsic::BoxTake
                    | HostIntrinsic::BoxDrop
                    | HostIntrinsic::BoxAlive
            ) {
                continue;
            }
            let OpKind::Call { args, semantic, .. } = &op.kind else {
                return Phase1FnAudit::FailClosed;
            };
            match intr {
                HostIntrinsic::BoxNew => {
                    if args.len() == 1 {
                        match classify_resolved_inner(types, func.values[args[0]].ty, facts) {
                            ResolvedInner::Unknown => return Phase1FnAudit::FailClosed,
                            ResolvedInner::NonEligible => {}
                            ResolvedInner::Target(k) => {
                                seen.push(k);
                                let res_ok = op.result.is_some_and(|res| {
                                    let rty = func.values[res].ty;
                                    let adt_agrees =
                                        host_box_adt_inner_ty(types, rty).is_none_or(|u| {
                                            classify_unboxable_target(types, u, facts) == Some(k)
                                        });
                                    is_host_handle_like(types, rty) && adt_agrees
                                });
                                if !res_ok {
                                    disq.push(k);
                                }
                            }
                        }
                    } else if let Some(&first) = args.first() {
                        match classify_resolved_inner(types, func.values[first].ty, facts) {
                            ResolvedInner::Unknown => return Phase1FnAudit::FailClosed,
                            ResolvedInner::NonEligible => {}
                            ResolvedInner::Target(k) => disq.push(k),
                        }
                        if let Some(&prev) = args.get(1) {
                            if let Some(u) = host_box_adt_inner_ty(types, func.values[prev].ty) {
                                if let Some(k2) = classify_unboxable_target(types, u, facts) {
                                    disq.push(k2);
                                }
                            }
                        }
                    } else {
                        return Phase1FnAudit::FailClosed;
                    }
                }
                HostIntrinsic::BoxVal => {
                    if args.len() != 1 {
                        return Phase1FnAudit::FailClosed;
                    }
                    let adt_inner = host_box_adt_inner_ty(types, func.values[args[0]].ty)
                        .map(|u| classify_resolved_inner(types, u, facts));
                    let Some(res) = op.result else {
                        match adt_inner {
                            Some(ResolvedInner::Target(k)) => disq.push(k),
                            Some(ResolvedInner::NonEligible) => {}
                            Some(ResolvedInner::Unknown) | None => {
                                return Phase1FnAudit::FailClosed;
                            }
                        }
                        continue;
                    };
                    match classify_resolved_inner(types, func.values[res].ty, facts) {
                        ResolvedInner::Unknown => return Phase1FnAudit::FailClosed,
                        ResolvedInner::NonEligible => {
                            if let Some(ResolvedInner::Target(k)) = adt_inner {
                                disq.push(k);
                            }
                        }
                        ResolvedInner::Target(k) => {
                            seen.push(k);
                            let marker_ok =
                                matches!(k.rewrite_mode(), TargetRewriteMode::DirectRaw)
                                    || matches!(
                                        semantic,
                                        CallSemantic::Host(HostPayload::Marker { .. })
                                    );
                            if !marker_ok {
                                disq.push(k);
                            }
                            match adt_inner {
                                None => {}
                                Some(ResolvedInner::Target(ak)) if ak == k => {}
                                Some(ResolvedInner::Target(ak)) => {
                                    disq.push(k);
                                    disq.push(ak);
                                }
                                Some(ResolvedInner::NonEligible | ResolvedInner::Unknown) => {
                                    disq.push(k);
                                }
                            }
                        }
                    }
                }
                HostIntrinsic::BoxRef => match resolve_borrow_inner(func, interns, prog, args) {
                    ResolvedInner::Unknown => return Phase1FnAudit::FailClosed,
                    ResolvedInner::NonEligible => {}
                    ResolvedInner::Target(k) => {
                        seen.push(k);
                        if plan_box_ref_site(op, args, k, func, interns, prog).is_none() {
                            disq.push(k);
                        }
                    }
                },
                HostIntrinsic::BoxMut => match resolve_borrow_inner(func, interns, prog, args) {
                    ResolvedInner::Unknown => return Phase1FnAudit::FailClosed,
                    ResolvedInner::NonEligible => {
                        if let Some(&clos) = args.get(1) {
                            if let ResolvedInner::Target(k) = resolve_closure_param_inner(
                                types,
                                interns,
                                prog,
                                func.values[clos].ty,
                            ) {
                                disq.push(k);
                            }
                        }
                    }
                    ResolvedInner::Target(k) => disq.push(k),
                },
                HostIntrinsic::BoxTake => {
                    if !audit_box_take_op(op, args, func, types, interns, facts, &mut disq) {
                        return Phase1FnAudit::FailClosed;
                    }
                }
                HostIntrinsic::BoxDrop | HostIntrinsic::BoxAlive => {
                    if args.len() != 1 {
                        return Phase1FnAudit::FailClosed;
                    }
                    let Some(inner) = host_box_adt_inner_ty(types, func.values[args[0]].ty) else {
                        return Phase1FnAudit::FailClosed;
                    };
                    match classify_resolved_inner(types, inner, facts) {
                        ResolvedInner::Unknown => return Phase1FnAudit::FailClosed,
                        ResolvedInner::NonEligible => {}
                        ResolvedInner::Target(k) => disq.push(k),
                    }
                }
                _ => {}
            }
        }
    }
    Phase1FnAudit::Ok { seen, disq }
}

fn compute_phase1_plan(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> UnboxScalarPhase1Plan {
    let Some(stubs) = collect_dead_host_marker_stubs(table, funcs, live, items) else {
        return UnboxScalarPhase1Plan::default();
    };
    let facts = compute_eligibility_facts(table, funcs, live, items, &stubs.dead_intercepted);
    let prog = UnboxProgramCtx {
        table,
        funcs,
        live,
        items,
        facts: &facts,
    };
    let live_vec: Vec<&JsName> = live
        .iter()
        .filter(|fname| {
            !stubs.dead_intercepted.contains(*fname) && !stubs.pure_boxval.contains(*fname)
        })
        .collect();
    let results: Vec<(&JsName, Phase1FnAudit)> =
        if live_vec.len() >= 16 && crate::par::num_threads() > 1 {
            crate::par::map(&live_vec, |&fname| {
                (fname, audit_phase1_one_fn(fname, prog))
            })
        } else {
            live_vec
                .iter()
                .map(|&fname| (fname, audit_phase1_one_fn(fname, prog)))
                .collect()
        };
    let mut seen: BTreeSet<UnboxableTarget> = BTreeSet::new();
    let mut disqualified: BTreeSet<UnboxableTarget> = BTreeSet::new();
    let mut target_fns: BTreeMap<UnboxableTarget, BTreeSet<JsName>> = BTreeMap::new();
    for (fname, res) in results {
        match res {
            Phase1FnAudit::FailClosed => return UnboxScalarPhase1Plan::default(),
            Phase1FnAudit::Ok {
                seen: fn_seen,
                disq: fn_disq,
            } => {
                for k in fn_seen {
                    seen.insert(k);
                    target_fns.entry(k).or_default().insert(fname.clone());
                }
                for k in fn_disq {
                    disqualified.insert(k);
                }
            }
        }
    }
    let eligible: BTreeSet<UnboxableTarget> = seen.difference(&disqualified).copied().collect();
    if eligible.is_empty() {
        return UnboxScalarPhase1Plan::default();
    }
    target_fns.retain(|k, _| eligible.contains(k));
    UnboxScalarPhase1Plan {
        eligible,
        target_fns,
        facts,
    }
}

fn rewrite_fn_for_target(
    func: &VerifiedFunc<PreAbi>,
    next_interns: &Interns,
    ids: &SynthIds,
    target: UnboxableTarget,
    prepared: &BTreeMap<(RBlockId, usize), PreparedSite>,
) -> TxOutcome<(), PreAbi> {
    let mode = target.rewrite_mode();
    let new_salt = target.new_salt();
    try_rewrite_func_with_interns(func, next_interns, |candidate| {
        let n_blocks = candidate.blocks.len();
        for bi_raw in 0..n_blocks {
            let bi = RBlockId(bi_raw as u32);
            let old_ops = std::mem::take(&mut candidate.blocks[bi].plain_ops);
            let inv_oi = old_ops.len();
            let mut new_ops = Vec::with_capacity(old_ops.len() + 4);

            for (oi, mut op) in old_ops.into_iter().enumerate() {
                match prepared.get(&(bi, oi)) {
                    Some(PreparedSite::New { val }) => {
                        new_ops.push(host_marker_op(
                            op.result,
                            op.origin,
                            ids.base.s_rawtojs,
                            ids.base.s_memo_synth,
                            vec![*val],
                            new_salt,
                        ));
                    }
                    Some(PreparedSite::Val { cell }) => match mode {
                        TargetRewriteMode::DirectRaw => {
                            new_ops.push(host_marker_op(
                                op.result,
                                op.origin,
                                ids.base.s_rawfromjs,
                                ids.base.s_memo_synth,
                                vec![*cell],
                                10,
                            ));
                        }
                        TargetRewriteMode::Tagged { val_marker, .. } => {
                            let OpKind::Call { semantic, .. } = &mut op.kind else {
                                return None;
                            };
                            if !tag_boxval_semantic(semantic, val_marker) {
                                return None;
                            }
                            new_ops.push(op);
                        }
                    },
                    Some(PreparedSite::Ref(prep)) => {
                        let (prefix, call_op) = build_box_ref_direct_call(
                            candidate,
                            &next_interns.types,
                            ids,
                            target,
                            prep,
                            op.result,
                            op.origin,
                        );
                        new_ops.extend(prefix);
                        new_ops.push(call_op);
                    }
                    None => new_ops.push(op),
                }
            }

            if let Some(site) = prepared.get(&(bi, inv_oi)) {
                match site {
                    PreparedSite::New { val } => {
                        let RTerm::Invoke {
                            op: inv, normal, ..
                        } = std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable)
                        else {
                            return None;
                        };
                        new_ops.push(host_marker_op(
                            inv.result,
                            inv.origin,
                            ids.base.s_rawtojs,
                            ids.base.s_memo_synth,
                            vec![*val],
                            new_salt,
                        ));
                        candidate.blocks[bi].term = RTerm::Goto(normal);
                    }
                    PreparedSite::Val { cell } => match mode {
                        TargetRewriteMode::DirectRaw => {
                            let RTerm::Invoke {
                                op: inv, normal, ..
                            } = std::mem::replace(
                                &mut candidate.blocks[bi].term,
                                RTerm::Unreachable,
                            )
                            else {
                                return None;
                            };
                            new_ops.push(host_marker_op(
                                inv.result,
                                inv.origin,
                                ids.base.s_rawfromjs,
                                ids.base.s_memo_synth,
                                vec![*cell],
                                10,
                            ));
                            candidate.blocks[bi].term = RTerm::Goto(normal);
                        }
                        TargetRewriteMode::Tagged { val_marker, .. } => {
                            let RTerm::Invoke { op: inv, .. } = &mut candidate.blocks[bi].term
                            else {
                                return None;
                            };
                            let mut op = inv.as_op().clone();
                            let OpKind::Call { semantic, .. } = &mut op.kind else {
                                return None;
                            };
                            if !tag_boxval_semantic(semantic, val_marker) {
                                return None;
                            }
                            **inv = InvokeOp::try_from_op(op).ok()?;
                        }
                    },
                    PreparedSite::Ref(prep) => {
                        let (res, origin) = candidate.blocks[bi]
                            .invoke_op()
                            .map(|inv| (inv.result, inv.origin))?;
                        let (prefix, call_op) = build_box_ref_direct_call(
                            candidate,
                            &next_interns.types,
                            ids,
                            target,
                            prep,
                            res,
                            origin,
                        );
                        new_ops.extend(prefix);
                        let next_inv = InvokeOp::try_from_op(call_op).ok()?;
                        if let RTerm::Invoke { op: inv, .. } = &mut candidate.blocks[bi].term {
                            **inv = next_inv;
                        } else {
                            return None;
                        }
                    }
                }
            }

            candidate.blocks[bi].plain_ops = new_ops;
        }
        Some((
            (),
            Evidence::StructuralOnly(
                "React HostBox immutable unboxing rewrite; structural SSA transformation",
            ),
        ))
    })
}

type PreparedFnSites = (
    Interns,
    SynthIds,
    BTreeMap<(RBlockId, usize), PreparedSite>,
    BTreeSet<JsName>,
);

fn prepare_fn_sites_for_target(
    sites: BTreeMap<(RBlockId, usize), SitePlan>,
    orig_interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    target: UnboxableTarget,
    facts: &UnboxEligibilityFacts,
) -> Option<PreparedFnSites> {
    let mut next_interns = orig_interns.clone();
    let ids = ensure_synth_interns(&mut next_interns);
    let mut prepared: BTreeMap<(RBlockId, usize), PreparedSite> = BTreeMap::new();
    let mut extra_refs: BTreeSet<JsName> = BTreeSet::new();

    for (loc, site) in sites {
        match site {
            SitePlan::New { val } => {
                prepared.insert(loc, PreparedSite::New { val });
            }
            SitePlan::Val { cell } => {
                prepared.insert(loc, PreparedSite::Val { cell });
            }
            SitePlan::Ref(plan) => {
                let plan = *plan;
                let callee_interns = table.get(&plan.clos_fn).and_then(|it| it.jir.interns())?;
                let types_ok = match plan.ref_pass {
                    RefArgPass::DirectRef { ref_ty, inner_ty } => {
                        ensure_target_ty_in_interns(
                            &mut next_interns,
                            callee_interns,
                            inner_ty,
                            target,
                            facts,
                        ) && ensure_ref_ty_in_interns(
                            &mut next_interns,
                            callee_interns,
                            ref_ty,
                            inner_ty,
                            false,
                        )
                    }
                    RefArgPass::Tuple1Ref {
                        tuple_ty,
                        ref_ty,
                        inner_ty,
                    } => {
                        ensure_target_ty_in_interns(
                            &mut next_interns,
                            callee_interns,
                            inner_ty,
                            target,
                            facts,
                        ) && ensure_ref_ty_in_interns(
                            &mut next_interns,
                            callee_interns,
                            ref_ty,
                            inner_ty,
                            false,
                        ) && ensure_tuple1_ty_in_interns(
                            &mut next_interns,
                            callee_interns,
                            tuple_ty,
                            ref_ty,
                        )
                    }
                };
                let env_ok = match plan.env_pass {
                    EnvPass::NoneFnDef | EnvPass::ByValue => true,
                    EnvPass::ByRef {
                        env_ref_ty,
                        mutable,
                    } => ensure_ref_ty_in_interns(
                        &mut next_interns,
                        callee_interns,
                        env_ref_ty,
                        plan.clos_ty,
                        mutable,
                    ),
                };
                if !types_ok || !env_ok {
                    return None;
                }
                let link_name = next_interns.intern_str(plan.clos_fn.as_str());
                extra_refs.insert(plan.clos_fn.clone());
                prepared.insert(
                    loc,
                    PreparedSite::Ref(Box::new(PreparedBoxRef { plan, link_name })),
                );
            }
        }
    }

    Some((next_interns, ids, prepared, extra_refs))
}

pub(super) fn run_with_count_cached(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    cache_ctx: Option<UnboxCacheCtx<'_>>,
    mut digest_state: Option<&mut super::ReactDigestState<'_>>,
) -> (BTreeSet<JsName>, u32, BTreeMap<JsName, BTreeSet<JsName>>) {
    use crate::link::thin_lto::stage2::post_o_cache::CachedReactUnboxFnResult;
    use mires_object::jir::hash::{Hash128, Hasher128};
    use std::sync::Arc;

    // Phase 1: Whole-program fail-closed audit across ALL `live` functions (parallel + cached).
    let plan: Arc<UnboxScalarPhase1Plan> = if let Some(ctx) = cache_ctx {
        let mut kh = Hasher128::new();
        kh.write(b"mires.react.unbox_plan.v3\0");
        kh.write(&ctx.program_react_equiv.to_bytes());
        kh.write(&ctx.items_digest.to_bytes());
        kh.write(&ctx.live_digest.to_bytes());
        hash_eligibility_env(&mut kh, table, funcs, live, items);
        let plan_key = kh.finish();
        if let Some(hit) = ctx.cache.get_react_unbox_plan(plan_key) {
            hit
        } else {
            let computed = Arc::new(compute_phase1_plan(table, funcs, live, items));
            ctx.cache
                .insert_react_unbox_plan(plan_key, Arc::clone(&computed));
            computed
        }
    } else {
        Arc::new(compute_phase1_plan(table, funcs, live, items))
    };

    if plan.eligible.is_empty() {
        return (BTreeSet::new(), 0, BTreeMap::new());
    }

    // Phase 2: Atomic per-target transactional rewriting with per-function caching.
    let mut touched: BTreeSet<JsName> = BTreeSet::new();
    let mut extra_refs_added: BTreeMap<JsName, BTreeSet<JsName>> = BTreeMap::new();
    let mut unboxed_count = 0u32;
    for &target in &plan.eligible {
        let Some(target_fns) = plan.target_fns.get(&target) else {
            continue;
        };
        if target_fns.is_empty() {
            continue;
        }

        type StagedUnboxFn = (VerifiedFunc<PreAbi>, Arc<Interns>, BTreeSet<JsName>);
        let mut staged: BTreeMap<JsName, StagedUnboxFn> = BTreeMap::new();
        let mut all_ok = true;
        let mut to_cache: Vec<(Hash128, CachedReactUnboxFnResult)> = Vec::new();

        let target_vec: Vec<&JsName> = target_fns.iter().collect();
        let fn_keys: Vec<Option<Hash128>> =
            if let (Some(ctx), Some(ds)) = (cache_ctx, digest_state.as_deref()) {
                target_vec
                    .iter()
                    .map(|&fname| {
                        let local_raw = ds.local_raw_of(fname)?;
                        let policy = funcs
                            .get(fname)
                            .and_then(|r| r.as_ref().ok())
                            .map(VerifiedFunc::carrier_policy)?;
                        let mut kh = Hasher128::new();
                        kh.write(b"mires.react.unbox_fn.v4\0");
                        kh.write(&local_raw.to_bytes());
                        crate::link::thin_lto::stage2::post_o_cache::hash_carrier_policy(
                            &mut kh, policy,
                        );
                        hash_unboxable_target(&mut kh, target);
                        hash_eligibility_facts(&mut kh, &plan.facts);
                        kh.write(&ctx.items_digest.to_bytes());
                        kh.write(&ctx.program_react_equiv.to_bytes());
                        kh.write(&ctx.live_digest.to_bytes());
                        Some(kh.finish())
                    })
                    .collect()
            } else {
                vec![None; target_vec.len()]
            };
        let cached_hits = if let Some(ctx) = cache_ctx {
            let probe: Vec<Hash128> = fn_keys.iter().copied().flatten().collect();
            ctx.cache.get_react_unbox_fn_batch(&probe)
        } else {
            Vec::new()
        };
        let mut hit_iter = cached_hits.into_iter();

        for (&fname, key_opt) in target_vec.iter().zip(fn_keys) {
            let hit = key_opt.and_then(|_| hit_iter.next().flatten());
            if let Some(entry) = hit {
                match entry {
                    CachedReactUnboxFnResult::NoSites => continue,
                    CachedReactUnboxFnResult::Failed => {
                        all_ok = false;
                        break;
                    }
                    CachedReactUnboxFnResult::Rewritten {
                        func: cached_fn,
                        interns: cached_ins,
                        extra_refs,
                        input_raw_hash,
                    } => {
                        let ins_safe = table.get(fname).is_some_and(|item| {
                            if matches!(item.jir, crate::item::LinkJir::Decoded { .. }) {
                                return digest_state
                                    .as_deref()
                                    .and_then(|ds| ds.raw_of(fname, table, funcs))
                                    == Some(input_raw_hash);
                            }
                            if let Some(origins) = item.jir.origins() {
                                let Some(cur_ins) = item.jir.interns() else {
                                    return false;
                                };
                                return mires_object::jir::summary::ThinSummary::compute_origin_full_hash(
                                    Some(origins),
                                    &cached_ins,
                                ) == mires_object::jir::summary::ThinSummary::compute_origin_full_hash(
                                    Some(origins),
                                    cur_ins,
                                );
                            }
                            true
                        });
                        if ins_safe {
                            staged.insert(
                                fname.clone(),
                                ((*cached_fn).clone(), cached_ins, extra_refs),
                            );
                            continue;
                        }
                    }
                }
            }
            let (Some(Ok(func)), Some(orig_interns)) = (
                funcs.get(fname),
                table.get(fname).and_then(|it| it.jir.interns()),
            ) else {
                all_ok = false;
                break;
            };
            let prog = UnboxProgramCtx {
                table,
                funcs,
                live,
                items,
                facts: &plan.facts,
            };
            let Some(sites) = collect_fn_sites_for_target(func, orig_interns, prog, target) else {
                if let Some(k) = key_opt {
                    to_cache.push((k, CachedReactUnboxFnResult::Failed));
                }
                all_ok = false;
                break;
            };
            if sites.is_empty() {
                if let Some(k) = key_opt {
                    to_cache.push((k, CachedReactUnboxFnResult::NoSites));
                }
                continue;
            }

            let Some((next_interns, ids, prepared, extra_refs)) =
                prepare_fn_sites_for_target(sites, orig_interns, table, target, &plan.facts)
            else {
                if let Some(k) = key_opt {
                    to_cache.push((k, CachedReactUnboxFnResult::Failed));
                }
                all_ok = false;
                break;
            };

            let outcome = rewrite_fn_for_target(func, &next_interns, &ids, target, &prepared);
            match outcome {
                TxOutcome::Committed { func: updated, .. } => {
                    let ins_arc = Arc::new(next_interns);
                    if let (Some(k), Some(input_raw_hash)) = (
                        key_opt,
                        digest_state
                            .as_deref()
                            .and_then(|ds| ds.raw_of(fname, table, funcs)),
                    ) {
                        to_cache.push((
                            k,
                            CachedReactUnboxFnResult::Rewritten {
                                func: Arc::new(updated.clone()),
                                interns: Arc::clone(&ins_arc),
                                extra_refs: extra_refs.clone(),
                                input_raw_hash,
                            },
                        ));
                    }
                    staged.insert(fname.clone(), (updated, ins_arc, extra_refs));
                }
                TxOutcome::Unchanged | TxOutcome::InvalidIr(_) | TxOutcome::WitnessRejected => {
                    if let Some(k) = key_opt {
                        to_cache.push((k, CachedReactUnboxFnResult::Failed));
                    }
                    all_ok = false;
                    break;
                }
            }
        }
        if let Some(ctx) = cache_ctx {
            if !to_cache.is_empty() {
                ctx.cache.insert_react_unbox_fn_batch(to_cache);
            }
        }

        if all_ok {
            unboxed_count = unboxed_count.saturating_add(1);
            let mut target_touched = BTreeSet::new();
            for (fname, (updated, next_interns, extra_refs)) in staged {
                if !extra_refs.is_empty() {
                    extra_refs_added
                        .entry(fname.clone())
                        .or_default()
                        .extend(extra_refs.iter().cloned());
                }
                if let Some(item) = table.get_mut(&fname) {
                    item.jir.use_shared_interns(next_interns);
                    item.refs.extend(extra_refs);
                }
                if let Some(slot) = funcs.get_mut(&fname) {
                    *slot = Ok(updated);
                }
                target_touched.insert(fname.clone());
                touched.insert(fname);
            }
            if let Some(ds) = digest_state.as_deref_mut() {
                ds.update_touched_local(&target_touched, table, funcs);
            }
        }
    }

    (touched, unboxed_count, extra_refs_added)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    use mires_marker_abi::host::HostIntrinsic;
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::StrId;

    use crate::item::{
        AllocatorProvider, ItemKind, ItemMap, JsName, LinkItem, LinkJir, Linkage, OptimizationInfo,
    };
    use crate::jir::decline::Decline;
    use crate::jir::interns::Interns;
    use crate::jir::origin::{CallerLocation, OriginId, OriginTable};
    use crate::jir::repr::{
        BlockTarget, Func, FuncBuilder, OpKind, PreAbi, RCallee, RTerm, SwitchCase, VerifiedFunc,
    };
    use crate::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId,
        FnBody, HostPayload, ItemId, Signature, Terminator, TypeId,
    };
    use crate::jir::summary::{ItemClass, ItemSummary, PhysicalSummary};
    use crate::jir::types::{
        AdtKind, FieldDescriptor, FieldIdx, FieldKey, IntFacts, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructMeta, TransparentField,
        TypeDescriptor, TypeKind,
    };
    use crate::lower::js::host::{ItemEntry, ItemIndex};
    use crate::opt::memo_slots::call_host_intrinsic;

    use super::run;

    const O: OriginId = OriginId(0);
    const UNIT: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const U32: TypeId = TypeId(3);
    const I32: TypeId = TypeId(4);
    const REF_I32: TypeId = TypeId(5);
    const BOX_I32: TypeId = TypeId(6);
    const CLONE_CLOS: TypeId = TypeId(7);

    fn mk_id(h: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: h,
            },
            instantiation: 0,
        }
    }

    fn mk_sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
        let parameters = u16::try_from(arguments.len()).unwrap();
        Signature {
            abi: AbiSignature {
                parameters,
                ..AbiSignature::default()
            },
            arguments,
            result,
        }
    }

    fn mk_marker(section: StrId, hash: u64) -> CallSemantic {
        CallSemantic::Host(HostPayload::Marker {
            section,
            def: DefinitionId {
                crate_id: 7,
                local_hash: hash,
            },
            helpers: Vec::new(),
        })
    }

    fn mk_link_item(
        name: &str,
        id: ItemId,
        interns: &Interns,
        refs: &[&str],
        linkage: Linkage,
    ) -> LinkItem {
        let mut it_interns = interns.clone();
        let path_id = it_interns.intern_str("test.rs");
        let shared = Arc::new(it_interns);
        let body = Body::Function(FnBody {
            item: id,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: UNIT,
            },
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: refs.iter().map(|r| JsName::from(*r)).collect(),
            linkage,
            zombies: Vec::new(),
            debug_path: name.to_owned(),
            crate_name: "app".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            jir: LinkJir::from_decoded(summary, body, OriginTable::empty(path_id), shared),
            optimization: OptimizationInfo::default(),
            allocator_provider: AllocatorProvider::Unknown,
        }
    }

    struct StubFixture {
        interns: Interns,
        table: BTreeMap<JsName, LinkItem>,
        funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        live: BTreeSet<JsName>,
        items: ItemIndex,
        s_boxalive: StrId,
        s_boxref_stub: StrId,
        s_boxalive_stub: StrId,
    }

    struct StubInterns {
        interns: Interns,
        clos_def: DefinitionId,
        s_boxnew: StrId,
        s_boxval: StrId,
        s_boxref: StrId,
        s_boxalive: StrId,
        s_boxnew_stub: StrId,
        s_boxval_stub: StrId,
        s_boxref_stub: StrId,
        s_boxalive_stub: StrId,
    }

    fn build_stub_fixture_interns() -> StubInterns {
        let mut interns = Interns::new();
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let align1 = std::num::NonZeroU64::MIN;
        let plain_js = |id: TypeId, int: Option<IntFacts>| JsFacts {
            shape: int.map_or(JsShape::Plain, JsShape::Int),
            ..JsFacts::plain(id)
        };

        let s_host_box = interns.intern_str("HostBox");
        let s_boxnew = interns.intern_str(HostIntrinsic::BoxNew.section_name());
        let s_boxval = interns.intern_str(HostIntrinsic::BoxVal.section_name());
        let s_boxref = interns.intern_str(HostIntrinsic::BoxRef.section_name());
        let s_boxalive = interns.intern_str(HostIntrinsic::BoxAlive.section_name());
        let s_boxnew_stub = interns.intern_str("host_box_new_i32");
        let s_boxval_stub = interns.intern_str("host_box_val_i32");
        let s_boxref_stub = interns.intern_str("host_box_ref_i32");
        let s_boxalive_stub = interns.intern_str("host_box_alive_i32");

        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: plain_js(UNIT, None),
        });
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, align1),
            js: plain_js(BOOL, None),
        });
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: plain_js(
                U32,
                Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
            ),
        });
        interns.intern_type(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: plain_js(
                I32,
                Some(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
            ),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_I32,
            name: None,
            kind: TypeKind::Reference {
                pointee: I32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..plain_js(REF_I32, None)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: BOX_I32,
            name: Some(s_host_box),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 600,
                },
                args: vec![I32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_host_box,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: U32,
                }),
                peeled: U32,
                ..plain_js(U32, None)
            },
        });
        let clos_def = DefinitionId {
            crate_id: 7,
            local_hash: 607,
        };
        interns.intern_type(TypeDescriptor {
            id: CLONE_CLOS,
            name: None,
            kind: TypeKind::Closure {
                def: clos_def,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::zst(),
            js: plain_js(CLONE_CLOS, None),
        });

        StubInterns {
            interns,
            clos_def,
            s_boxnew,
            s_boxval,
            s_boxref,
            s_boxalive,
            s_boxnew_stub,
            s_boxval_stub,
            s_boxref_stub,
            s_boxalive_stub,
        }
    }

    /// Builds a realistic `Counter` -> `host_box_val::<i32>` -> `host_box_ref::<i32, Clone>` ->
    /// `host_box_alive::<i32>` program where `host_box_ref`'s dead stub calls `host_box_alive`.
    fn build_host_box_stub_fixture() -> StubFixture {
        let StubInterns {
            interns,
            clos_def,
            s_boxnew,
            s_boxval,
            s_boxref,
            s_boxalive,
            s_boxnew_stub,
            s_boxval_stub,
            s_boxref_stub,
            s_boxalive_stub,
        } = build_stub_fixture_interns();

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut items = ItemIndex::new();

        let mut add_fn = |name: &str,
                          id: ItemId,
                          args: Vec<TypeId>,
                          res: TypeId,
                          func: Func,
                          refs: &[&str],
                          linkage: Linkage| {
            let jn = JsName::from(name);
            table.insert(jn.clone(), mk_link_item(name, id, &interns, refs, linkage));
            let verified = func
                .into_verified::<PreAbi>(&interns.types)
                .expect("valid fixture IR");
            funcs.insert(jn.clone(), Ok(verified));
            live.insert(jn);
            items.insert(
                id,
                ItemEntry {
                    name: name.to_owned(),
                    params: Some(args.len()),
                    result: Some(res),
                    arguments: args,
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
        };

        // Closure body invoked by `host_box_val_i32`'s fallback `BoxRef`: `|_env, r: &i32| *r`.
        let clos_id = ItemId {
            definition: clos_def,
            instantiation: CLONE_CLOS.0,
        };
        {
            let mut b = FuncBuilder::new(clos_id, mk_sig(vec![CLONE_CLOS, REF_I32], I32));
            let _env = b.param(CLONE_CLOS, O);
            let r = b.param(REF_I32, O);
            let v = b.op(FuncBuilder::ENTRY, OpKind::Deref(r), I32, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
            add_fn(
                "clone_i32_clos",
                clos_id,
                vec![CLONE_CLOS, REF_I32],
                I32,
                b.finish(),
                &[],
                Linkage::internal(),
            );
        }

        // Dead `host_box_new::<i32>` stub.
        {
            let id = mk_id(701);
            let mut b = FuncBuilder::new(id, mk_sig(vec![I32], BOX_I32));
            let _v = b.param(I32, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
            add_fn(
                "host_box_new_i32",
                id,
                vec![I32],
                BOX_I32,
                b.finish(),
                &[],
                Linkage::internal(),
            );
        }

        // Dead `host_box_alive::<i32>` stub.
        {
            let id = mk_id(704);
            let mut b = FuncBuilder::new(id, mk_sig(vec![BOX_I32], BOOL));
            let _cell = b.param(BOX_I32, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
            add_fn(
                "host_box_alive_i32",
                id,
                vec![BOX_I32],
                BOOL,
                b.finish(),
                &[],
                Linkage::internal(),
            );
        }

        // Dead `host_box_ref::<i32, Clone>` stub whose body calls `host_box_alive(cell)`
        // (matching `mires/src/host_box.rs`).
        {
            let id = mk_id(703);
            let mut b = FuncBuilder::new(id, mk_sig(vec![BOX_I32, CLONE_CLOS], I32));
            let cell = b.param(BOX_I32, O);
            let _clos = b.param(CLONE_CLOS, O);
            let bb_then = b.block();
            let bb_else = b.block();
            let alive = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(704),
                        link_name: s_boxalive_stub,
                    },
                    args: vec![cell],
                    track_caller: CallerLocation::None,
                    semantic: mk_marker(s_boxalive, 704),
                },
                BOOL,
                O,
            );
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: alive,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, bb_then)],
                    default: BlockTarget::bare(bb_else),
                },
            );
            let zero = b.op(
                bb_then,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                I32,
                O,
            );
            b.terminate(bb_then, RTerm::Return(Some(zero)));
            b.terminate(bb_else, RTerm::Unreachable);
            add_fn(
                "host_box_ref_i32",
                id,
                vec![BOX_I32, CLONE_CLOS],
                I32,
                b.finish(),
                &["host_box_alive_i32"],
                Linkage::internal(),
            );
        }

        // Pure `host_box_val::<i32>` fallback stub calling `host_box_ref_i32(cell, clone_clos)`.
        {
            let id = mk_id(702);
            let mut b = FuncBuilder::new(id, mk_sig(vec![BOX_I32], I32));
            let cell = b.param(BOX_I32, O);
            let clos = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Unit),
                CLONE_CLOS,
                O,
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(703),
                        link_name: s_boxref_stub,
                    },
                    args: vec![cell, clos],
                    track_caller: CallerLocation::None,
                    semantic: mk_marker(s_boxref, 703),
                },
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            add_fn(
                "host_box_val_i32",
                id,
                vec![BOX_I32],
                I32,
                b.finish(),
                &["host_box_ref_i32", "clone_i32_clos"],
                Linkage::internal(),
            );
        }

        // Exported component `counter(x: i32) -> i32`: `HostBox::new(x)` + `get_cloned()`.
        {
            let id = mk_id(700);
            let mut b = FuncBuilder::new(id, mk_sig(vec![I32], I32));
            let x = b.param(I32, O);
            let hbox = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(701),
                        link_name: s_boxnew_stub,
                    },
                    args: vec![x],
                    track_caller: CallerLocation::None,
                    semantic: mk_marker(s_boxnew, 701),
                },
                BOX_I32,
                O,
            );
            let val = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(702),
                        link_name: s_boxval_stub,
                    },
                    args: vec![hbox],
                    track_caller: CallerLocation::None,
                    semantic: mk_marker(s_boxval, 702),
                },
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(val)));
            add_fn(
                "counter",
                id,
                vec![I32],
                I32,
                b.finish(),
                &["host_box_new_i32", "host_box_val_i32"],
                Linkage::Exported {
                    name: JsName::from("counter"),
                    chunk: None,
                },
            );
        }

        StubFixture {
            interns,
            table,
            funcs,
            live,
            items,
            s_boxalive,
            s_boxref_stub,
            s_boxalive_stub,
        }
    }

    #[test]
    fn dead_host_box_marker_stubs_with_box_alive_do_not_disqualify_scalar_unboxing() {
        let mut fx = build_host_box_stub_fixture();
        let touched = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items);

        assert_eq!(
            touched,
            BTreeSet::from([JsName::from("counter")]),
            "only real caller `counter` should be rewritten; dead marker stubs must not disqualify i32"
        );
        let counter_fn = fx.funcs[&JsName::from("counter")].as_ref().unwrap();
        let counter_ins = fx.table[&JsName::from("counter")].jir.interns().unwrap();
        counter_fn
            .verify(&counter_ins.types)
            .expect("rewritten counter verifies");
        assert!(counter_fn
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .any(|op| call_host_intrinsic(op, counter_ins) == Some(HostIntrinsic::RawToJs)));
        assert!(counter_fn
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .any(|op| call_host_intrinsic(op, counter_ins) == Some(HostIntrinsic::RawFromJs)));
    }

    #[test]
    fn real_caller_of_box_alive_still_disqualifies_scalar_unboxing() {
        let mut fx = build_host_box_stub_fixture();
        let id = mk_id(710);
        let mut b = FuncBuilder::new(id, mk_sig(vec![BOX_I32], BOOL));
        let cell = b.param(BOX_I32, O);
        let alive = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(704),
                    link_name: fx.s_boxalive_stub,
                },
                args: vec![cell],
                track_caller: CallerLocation::None,
                semantic: mk_marker(fx.s_boxalive, 704),
            },
            BOOL,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(alive)));
        let jn = JsName::from("probe_alive");
        fx.table.insert(
            jn.clone(),
            mk_link_item(
                "probe_alive",
                id,
                &fx.interns,
                &["host_box_alive_i32"],
                Linkage::Exported {
                    name: jn.clone(),
                    chunk: None,
                },
            ),
        );
        fx.funcs.insert(
            jn.clone(),
            Ok(b.finish()
                .into_verified::<PreAbi>(&fx.interns.types)
                .expect("valid IR")),
        );
        fx.live.insert(jn);

        let touched = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items);
        assert!(
            touched.is_empty(),
            "real BoxAlive call on HostBox<i32> must fail closed and disqualify i32 unboxing"
        );
    }

    #[test]
    fn ordinary_call_to_host_box_ref_stub_disqualifies_scalar_unboxing() {
        let mut fx = build_host_box_stub_fixture();
        let id = mk_id(711);
        let mut b = FuncBuilder::new(id, mk_sig(vec![BOX_I32], I32));
        let cell = b.param(BOX_I32, O);
        let clos = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            CLONE_CLOS,
            O,
        );
        let out = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(703),
                    link_name: fx.s_boxref_stub,
                },
                args: vec![cell, clos],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        let jn = JsName::from("direct_call_boxref_stub");
        fx.table.insert(
            jn.clone(),
            mk_link_item(
                "direct_call_boxref_stub",
                id,
                &fx.interns,
                &["host_box_ref_i32"],
                Linkage::Exported {
                    name: jn.clone(),
                    chunk: None,
                },
            ),
        );
        fx.funcs.insert(
            jn.clone(),
            Ok(b.finish()
                .into_verified::<PreAbi>(&fx.interns.types)
                .expect("valid IR")),
        );
        fx.live.insert(jn);

        let touched = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items);
        assert!(
            touched.is_empty(),
            "an ordinary call into host_box_ref_i32 makes its body live, so its BoxAlive must disqualify i32"
        );
    }

    #[test]
    fn string_capacity_disqualifies_native_string_unboxing_and_affects_eligibility_hash() {
        let mut fx = build_host_box_stub_fixture();
        let empty_dead = BTreeSet::new();
        let base_facts = super::compute_eligibility_facts(
            &fx.table,
            &fx.funcs,
            &fx.live,
            &fx.items,
            &empty_dead,
        );
        let mut h1 = mires_object::jir::hash::Hasher128::new();
        super::hash_eligibility_env(&mut h1, &fx.table, &fx.funcs, &fx.live, &fx.items);
        let digest_without_cap = h1.finish();

        // Add a live function calling `StandardOperation::StringCapacity`.
        let s_cap = fx.interns.intern_str("string_capacity_stub");
        let id = mk_id(720);
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32], U32));
        let arg = b.param(U32, O);
        let cap = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(721),
                    link_name: s_cap,
                },
                args: vec![arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(
                    crate::jir::semantic::StandardOperation::StringCapacity,
                ),
            },
            U32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cap)));
        let jn = JsName::from("reads_string_capacity");
        fx.table.insert(
            jn.clone(),
            mk_link_item(
                "reads_string_capacity",
                id,
                &fx.interns,
                &[],
                Linkage::Exported {
                    name: jn.clone(),
                    chunk: None,
                },
            ),
        );
        fx.funcs.insert(
            jn.clone(),
            Ok(b.finish()
                .into_verified::<PreAbi>(&fx.interns.types)
                .expect("valid IR")),
        );
        fx.live.insert(jn);

        let facts_with_cap = super::compute_eligibility_facts(
            &fx.table,
            &fx.funcs,
            &fx.live,
            &fx.items,
            &empty_dead,
        );
        assert!(
            !facts_with_cap.allow_native_string,
            "live StringCapacity call must disable native String unboxing (cap preservation)"
        );
        let mut h2 = mires_object::jir::hash::Hasher128::new();
        super::hash_eligibility_env(&mut h2, &fx.table, &fx.funcs, &fx.live, &fx.items);
        assert_ne!(
            digest_without_cap,
            h2.finish(),
            "hash_eligibility_env must include StringCapacity presence"
        );
        let _ = base_facts;
    }
}
