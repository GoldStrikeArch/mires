//! Devirtualization (local constant-target resolution + closed-world CHA): a dispatch whose target
//! is **unique and constant** becomes a direct call; everything else is left exactly as it was.
//!
//! Three shapes:
//!
//! * a [`RCallee::Indirect`] call whose function operand traces through `Copy`/`Move` to a constant
//!   function reference ([`ConstTree::Global`] at offset 0) or `ReifyFnPointer` coercion;
//! * a [`RCallee::Virtual`] call whose receiver traces through `Copy`/`Move`/`Subtype`/reborrow
//!   `BorrowView([Deref])` to the unsizing [`OpKind::Cast`] of a plain reference, so the vtable is
//!   the compile-time constant of one concrete type (supporting cross-crate targets by interning
//!   missing target names into the caller's shared [`Interns`] universe);
//! * a [`RCallee::Virtual`] call on a plain `&dyn Trait` / `&mut dyn Trait` receiver whose
//!   principal trait has **exactly one** live vtable across a verified closed world (no declined
//!   non-standard functions, no supertrait upcast/transmute/host/export escape hatches): inserts
//!   `data = OpKind::Deref(fat)` (`fat.$p`) immediately before the call and rewrites the dispatch
//!   to [`RCallee::Direct`].
//!
//! A rewrite happens only when the target's body is one the lane also built, with a positionally
//! aligned signature and no trailing caller `Location`, so the direct lowering spells exactly the
//! call the dispatch would have made. Every rewrite is applied transactionally and re-verified
//! under its observed carriers; any failure reverts the whole function.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::analysis::type_escape::TypeTableKey;
use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{
    Carrier, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ThrowingOpMut, ValueId,
    VerifiedFunc,
};
use crate::jir::semantic::{
    BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, GlobalReference, HostPayload,
    ItemId, TypeId, VtableMethod,
};
use crate::jir::types::{AdtKind, TypeKind, TypeTable};
use crate::lower::js::unsize::VtableIndex;

use super::cfg::{Cfg, DefUse};
use super::tx::{try_rewrite_func, TxOutcome};

/// What the pass did, for the sidecar's `devirt` block.
#[derive(Clone, Debug, Default)]
pub struct DevirtStats {
    /// Call sites rewritten to direct calls.
    pub applied: u32,
    /// The functions that changed.
    pub items: BTreeSet<JsName>,
}

/// How a planned rewrite spells its target link name in the caller's [`Interns`].
enum TargetName {
    Existing(StrId),
    Intern(String),
}

/// How a planned rewrite updates `args[0]` (the receiver).
#[derive(Clone, Copy)]
enum ReceiverRewrite {
    /// Indirect call: leave arguments unchanged.
    Keep,
    /// Known-cast virtual call: replace `args[0]` with the traced thin reference.
    ReplaceThin(ValueId),
    /// Closed-world CHA virtual call: insert `data = OpKind::Deref(fat)` (`ty = dyn_ty`, which
    /// lowers directly to `fat.$p`) right before the call and pass `data` as `args[0]`.
    DerefDyn { fat: ValueId, dyn_ty: TypeId },
}

/// Opaque pointer-backed key identifying one shared `Interns` universe.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct InternsKey(usize);

impl InternsKey {
    fn of(interns: &Interns) -> Self {
        Self(std::ptr::from_ref(interns) as usize)
    }
}

/// One devirtualization rewrite, parameterized by target name representation (`TargetName` while
/// planning, `StrId` after cross-crate interning).
struct DevirtRewrite<N> {
    block: RBlockId,
    op: usize,
    item: ItemId,
    target: N,
    receiver: ReceiverRewrite,
}

impl<N> DevirtRewrite<N> {
    fn map_target<M>(self, f: impl FnOnce(N) -> M) -> DevirtRewrite<M> {
        DevirtRewrite {
            block: self.block,
            op: self.op,
            item: self.item,
            target: f(self.target),
            receiver: self.receiver,
        }
    }
}

type PlannedRewrite = DevirtRewrite<TargetName>;
type ResolvedRewrite = DevirtRewrite<StrId>;

/// Per-principal accumulation state while scanning the live program for CHA.
enum ChaSlot {
    Unique(JsName),
    Disqualified,
}

/// Closed-world Class Hierarchy Analysis (CHA) index over the linked program's live items.
#[derive(Clone, Debug)]
pub(crate) struct ChaIndex {
    unique: BTreeMap<DefinitionId, JsName>,
}

/// Whether the linked program satisfies closed-world CHA preconditions.
#[derive(Clone, Debug)]
pub(crate) enum WorldClosure {
    Open,
    Closed(ChaIndex),
}

impl WorldClosure {
    /// Constructs a [`WorldClosure`] directly from Stage 1 ThinLTO summary-solved unique vtables.
    /// Returns [`WorldClosure::Open`] when `unique_vtables` is empty.
    pub(crate) fn from_cha_vtables(unique_vtables: BTreeMap<DefinitionId, JsName>) -> Self {
        if unique_vtables.is_empty() {
            Self::Open
        } else {
            Self::Closed(ChaIndex {
                unique: unique_vtables,
            })
        }
    }

    fn analyze<S>(
        items: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        live: &BTreeSet<JsName>,
    ) -> Self {
        if live.is_empty() {
            return Self::Open;
        }
        let mut slots: BTreeMap<DefinitionId, ChaSlot> = BTreeMap::new();
        let mut memo = ChaDisqualifyMemo::default();

        for name in live {
            let Some(item) = items.get(name) else {
                return Self::Open;
            };
            if !scan_live_item_for_cha(name, item, items, funcs, &mut slots, &mut memo) {
                return Self::Open;
            }
        }

        // Loop 2 only inserts `ChaSlot::Disqualified` or aborts to `Open`; if no principal has a
        // unique live vtable after scanning `live`, `Closed(empty)` is indistinguishable from
        // `Open`.
        if !slots
            .values()
            .any(|slot| matches!(slot, ChaSlot::Unique(_)))
        {
            return Self::Open;
        }

        let mut live_funcs: Vec<(&LinkItem, &Func, &TypeTable)> = Vec::new();
        for (name, res) in funcs {
            if !live.contains(name) {
                continue;
            }
            let Ok(func) = res else {
                return Self::Open;
            };
            let Some(item) = items.get(name) else {
                return Self::Open;
            };
            let Some(interns) = item.jir.interns() else {
                return Self::Open;
            };
            live_funcs.push((item, func.as_func(), &interns.types));
        }

        if live_funcs.len() < 32 || crate::par::num_threads() <= 1 {
            for (item, func, types) in live_funcs {
                if !scan_func_for_cha(item, func, types, &mut slots, &mut memo) {
                    return Self::Open;
                }
            }
        } else {
            let n_chunks = (crate::par::num_threads() * 2).clamp(1, live_funcs.len());
            let chunk_size = live_funcs.len().div_ceil(n_chunks).max(1);
            let chunks: Vec<std::ops::Range<usize>> = (0..live_funcs.len())
                .step_by(chunk_size)
                .map(|start| start..(start + chunk_size).min(live_funcs.len()))
                .collect();
            let aborted = AtomicBool::new(false);
            let partials: Vec<Option<BTreeMap<DefinitionId, ChaSlot>>> =
                crate::par::map(&chunks, |range| {
                    let mut local_slots: BTreeMap<DefinitionId, ChaSlot> = BTreeMap::new();
                    let mut local_memo = ChaDisqualifyMemo::default();
                    for &(item, func, types) in &live_funcs[range.clone()] {
                        if aborted.load(Ordering::Relaxed) {
                            return None;
                        }
                        if !scan_func_for_cha(item, func, types, &mut local_slots, &mut local_memo)
                        {
                            aborted.store(true, Ordering::Relaxed);
                            return None;
                        }
                    }
                    Some(local_slots)
                });
            for partial in partials {
                let Some(local_slots) = partial else {
                    return Self::Open;
                };
                for (principal, _) in local_slots {
                    slots.insert(principal, ChaSlot::Disqualified);
                }
            }
        }

        let unique = slots
            .into_iter()
            .filter_map(|(principal, slot)| match slot {
                ChaSlot::Unique(vtable_name) => Some((principal, vtable_name)),
                ChaSlot::Disqualified => None,
            })
            .collect();
        Self::from_cha_vtables(unique)
    }
}

fn record_cha_vtable(
    slots: &mut BTreeMap<DefinitionId, ChaSlot>,
    principal: DefinitionId,
    vtable_name: JsName,
) {
    match slots.get_mut(&principal) {
        None => {
            slots.insert(principal, ChaSlot::Unique(vtable_name));
        }
        Some(slot) => {
            *slot = ChaSlot::Disqualified;
        }
    }
}

/// Per-`TypeTable` monotone visited cache for [`WorldClosure::analyze`].
///
/// Every call either inserts the absorbing `ChaSlot::Disqualified` state or aborts
/// `WorldClosure::analyze` immediately on a missing descriptor, so once a `TypeId` and its
/// `TypeWalk::ThroughPointers` closure have been traversed in a `TypeTable`, re-visiting it cannot
/// discover any new `dyn` principal or missing descriptor.
#[derive(Default)]
struct ChaDisqualifyMemo {
    visited_by_table: HashMap<TypeTableKey, HashSet<TypeId>>,
    stack: Vec<TypeId>,
}

impl ChaDisqualifyMemo {
    fn table_visited(&mut self, types: &TypeTable) -> (&mut HashSet<TypeId>, &mut Vec<TypeId>) {
        (
            self.visited_by_table
                .entry(TypeTableKey::of(types))
                .or_default(),
            &mut self.stack,
        )
    }

    fn disqualify_dyn_principals(
        &mut self,
        ty: TypeId,
        types: &TypeTable,
        slots: &mut BTreeMap<DefinitionId, ChaSlot>,
    ) -> bool {
        let (visited, stack) = self.table_visited(types);
        disqualify_dyn_principals_in_table(ty, types, visited, stack, slots)
    }
}

fn disqualify_dyn_principals_in_table(
    ty: TypeId,
    types: &TypeTable,
    visited: &mut HashSet<TypeId>,
    stack: &mut Vec<TypeId>,
    slots: &mut BTreeMap<DefinitionId, ChaSlot>,
) -> bool {
    if !visited.insert(ty) {
        return true;
    }
    stack.clear();
    stack.push(ty);
    while let Some(cur) = stack.pop() {
        let Some(desc) = types.get(cur) else {
            stack.clear();
            return false;
        };
        let mut push = |child: TypeId| {
            if visited.insert(child) {
                stack.push(child);
            }
        };
        // Exact child traversal of `TypeTable::visit_types(_, TypeWalk::ThroughPointers, _)`:
        // descends through references/raw pointers and structural fields/variants/upvars while
        // skipping unstored `Adt::args`.
        match &desc.kind {
            TypeKind::Dynamic {
                principal: Some(p), ..
            } => {
                slots.insert(*p, ChaSlot::Disqualified);
            }
            TypeKind::Tuple(elements) => {
                for &elem in elements.iter().rev() {
                    push(elem);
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
            } => push(*element),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    for field in fields.iter().rev() {
                        push(field.ty);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for variant in variants.iter().rev() {
                        for field in variant.fields.iter().rev() {
                            push(field.ty);
                        }
                    }
                }
                AdtKind::Opaque => {}
            },
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for &upvar in upvars.iter().rev() {
                    push(upvar);
                }
            }
            TypeKind::Coroutine(coro) => {
                for saved in coro.saved_locals.iter().rev() {
                    push(saved.ty);
                }
                for &upvar in coro.upvars.iter().rev() {
                    push(upvar);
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
            | TypeKind::Dynamic {
                principal: None, ..
            }
            | TypeKind::Foreign(_) => {}
        }
    }
    true
}

fn scan_live_item_for_cha<S>(
    name: &JsName,
    item: &LinkItem,
    items: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    slots: &mut BTreeMap<DefinitionId, ChaSlot>,
    memo: &mut ChaDisqualifyMemo,
) -> bool {
    match item.kind {
        ItemKind::Vtable => {
            let (Some(body), Some(interns)) = (item.jir.body(), item.jir.interns()) else {
                return false;
            };
            let Some(vtable) = body.as_vtable() else {
                return false;
            };
            if let Some(principal) = vtable.trait_ref {
                record_cha_vtable(slots, principal, name.clone());
            }
            for method in &vtable.methods {
                if let VtableMethod::TraitVPtr(super_str) = method {
                    let Some(super_name) = interns.str(*super_str) else {
                        return false;
                    };
                    let Some(super_vtable) = items
                        .get(super_name)
                        .and_then(|it| it.jir.body())
                        .and_then(|b| b.as_vtable())
                    else {
                        return false;
                    };
                    if let Some(sup_p) = super_vtable.trait_ref {
                        slots.insert(sup_p, ChaSlot::Disqualified);
                    }
                }
            }
            true
        }
        ItemKind::Fn => {
            if funcs.get(name).is_some_and(Result::is_ok) {
                return true;
            }
            // During post-repr Phase O, committed native stdlib bodies are temporarily lifted out
            // of `funcs`. They are standard container operations, not user trait implementations,
            // so verify their signature carries no unclosed `dyn` boundary and keep CHA active.
            let (Some(func), Some(interns)) =
                (item.jir.body().and_then(|b| b.as_fn()), item.jir.interns())
            else {
                return false;
            };
            if !matches!(func.semantic, BodySemantic::Standard(_)) {
                return false;
            }
            for &arg_ty in &func.signature.arguments {
                if !memo.disqualify_dyn_principals(arg_ty, &interns.types, slots) {
                    return false;
                }
            }
            memo.disqualify_dyn_principals(func.signature.result, &interns.types, slots)
        }
        ItemKind::Import => {
            let (Some(func), Some(interns)) =
                (item.jir.body().and_then(|b| b.as_fn()), item.jir.interns())
            else {
                return false;
            };
            for &arg_ty in &func.signature.arguments {
                if !memo.disqualify_dyn_principals(arg_ty, &interns.types, slots) {
                    return false;
                }
            }
            memo.disqualify_dyn_principals(func.signature.result, &interns.types, slots)
        }
        ItemKind::Static => {
            let is_boundary =
                item.linkage.is_exported() || item.linkage.is_root() || item.dts.is_some();
            if !is_boundary {
                return true;
            }
            let (Some(static_body), Some(interns)) = (
                item.jir.body().and_then(|b| b.as_static()),
                item.jir.interns(),
            ) else {
                return false;
            };
            memo.disqualify_dyn_principals(static_body.ty, &interns.types, slots)
        }
        ItemKind::Alloc | ItemKind::Const => true,
    }
}

fn is_js_boundary_item(item: &LinkItem) -> bool {
    item.linkage.is_exported()
        || item.linkage.is_root()
        || item.dts.is_some()
        || item.jir.body().and_then(|b| b.as_fn()).is_some_and(|func| {
            matches!(
                func.semantic,
                BodySemantic::JsExport
                    | BodySemantic::JsExportOut
                    | BodySemantic::JsMarshalToJs
                    | BodySemantic::JsMarshalFromJs
                    | BodySemantic::JsCodecToJs
                    | BodySemantic::JsCodecFromJs
            )
        })
}

fn scan_func_for_cha(
    item: &LinkItem,
    func: &Func,
    types: &TypeTable,
    slots: &mut BTreeMap<DefinitionId, ChaSlot>,
    memo: &mut ChaDisqualifyMemo,
) -> bool {
    let (visited, stack) = memo.table_visited(types);
    if is_js_boundary_item(item) {
        for &arg_ty in &func.sig.arguments {
            if !disqualify_dyn_principals_in_table(arg_ty, types, visited, stack, slots) {
                return false;
            }
        }
        if !disqualify_dyn_principals_in_table(func.sig.result, types, visited, stack, slots) {
            return false;
        }
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Zombie(_)
                | OpKind::Call {
                    semantic: CallSemantic::Host(HostPayload::Block(_)),
                    ..
                } => return false,
                OpKind::Cast {
                    kind: CastKind::DynUpcast { .. } | CastKind::Transmute | CastKind::PtrToPtr,
                    to,
                    ..
                } => {
                    if !disqualify_dyn_principals_in_table(*to, types, visited, stack, slots) {
                        return false;
                    }
                }
                OpKind::SliceView { .. } | OpKind::Aggregate { .. } => {
                    if let Some(res) = op.result {
                        let Some(ty) = func.ty(res) else {
                            return false;
                        };
                        if !disqualify_dyn_principals_in_table(ty, types, visited, stack, slots) {
                            return false;
                        }
                    }
                }
                OpKind::Intrinsic { args, .. } => {
                    if let Some(res) = op.result {
                        let Some(ty) = func.ty(res) else {
                            return false;
                        };
                        if !disqualify_dyn_principals_in_table(ty, types, visited, stack, slots) {
                            return false;
                        }
                    }
                    for &arg in args {
                        let Some(ty) = func.ty(arg) else {
                            return false;
                        };
                        let mutable_ptr = matches!(
                            types.get(types.peeled(ty)).map(|d| &d.kind),
                            Some(
                                TypeKind::Reference { mutable: true, .. }
                                    | TypeKind::RawPointer { mutable: true, .. }
                            )
                        );
                        if mutable_ptr
                            && !disqualify_dyn_principals_in_table(ty, types, visited, stack, slots)
                        {
                            return false;
                        }
                    }
                }
                OpKind::Host { args, .. }
                | OpKind::Call {
                    semantic: CallSemantic::Host(_),
                    args,
                    ..
                }
                | OpKind::Call {
                    callee: RCallee::Foreign { .. } | RCallee::Runtime { .. },
                    args,
                    ..
                } => {
                    if let Some(res) = op.result {
                        let Some(ty) = func.ty(res) else {
                            return false;
                        };
                        if !disqualify_dyn_principals_in_table(ty, types, visited, stack, slots) {
                            return false;
                        }
                    }
                    for &arg in args {
                        let Some(ty) = func.ty(arg) else {
                            return false;
                        };
                        if !disqualify_dyn_principals_in_table(ty, types, visited, stack, slots) {
                            return false;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    true
}

/// Classifies an op that [`plan`] can attempt to devirtualize: `Some(true)` for an eligible
/// [`RCallee::Virtual`] call, `Some(false)` for an eligible [`RCallee::Indirect`] call, and
/// `None` otherwise.
fn op_devirt_candidate(op: &Op) -> Option<bool> {
    let OpKind::Call {
        callee,
        track_caller: CallerLocation::None | CallerLocation::NotTracked,
        semantic,
        ..
    } = &op.kind
    else {
        return None;
    };
    if semantic.is_host() {
        return None;
    }
    match callee {
        RCallee::Indirect { .. } => Some(false),
        RCallee::Virtual { .. } => Some(true),
        _ => None,
    }
}

/// Fast O(|ops|) pre-filter checking whether `func` contains any eligible indirect or virtual call
/// (in `plain_ops` or `RTerm::Invoke`).
fn func_has_devirt_candidate(func: &Func) -> bool {
    func.blocks.iter().any(|block| {
        block
            .plain_ops
            .iter()
            .any(|op| op_devirt_candidate(op).is_some())
            || block
                .invoke_op()
                .is_some_and(|op| op_devirt_candidate(op.as_op()).is_some())
    })
}

/// Whether `func` contains any eligible [`RCallee::Virtual`] call (the only dispatch shape that
/// consults closed-world CHA).
fn func_has_virtual_candidate(func: &Func) -> bool {
    func.blocks.iter().any(|block| {
        block
            .plain_ops
            .iter()
            .any(|op| op_devirt_candidate(op) == Some(true))
            || block
                .invoke_op()
                .is_some_and(|op| op_devirt_candidate(op.as_op()) == Some(true))
    })
}

/// Runs the pass over every `Ok` func, in place, interning any newly referenced cross-crate target
/// names into the caller's shared [`Interns`] universe.
pub fn run<S>(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    items: &mut BTreeMap<JsName, LinkItem>,
    vtables: &VtableIndex,
    live: &BTreeSet<JsName>,
) -> DevirtStats {
    let has_virtual = funcs
        .values()
        .filter_map(|res| res.as_ref().ok())
        .any(|func| func_has_virtual_candidate(func.as_func()));
    let world = if has_virtual {
        WorldClosure::analyze(items, funcs, live)
    } else {
        WorldClosure::Open
    };
    run_with_world(funcs, items, vtables, &world, None)
}

/// Runs devirtualization using a precomputed [`WorldClosure`], restricted to `target_callers`
/// when `Some` (for Stage 2 ThinLTO partitions).
pub(crate) fn run_with_world<S>(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    items: &mut BTreeMap<JsName, LinkItem>,
    vtables: &VtableIndex,
    world: &WorldClosure,
    target_callers: Option<&BTreeSet<JsName>>,
) -> DevirtStats {
    let mut stats = DevirtStats::default();
    let ok_funcs: Vec<(&JsName, &Func)> = match target_callers {
        Some(targets) => targets
            .iter()
            .filter_map(|name| {
                let (key, res) = funcs.get_key_value(name)?;
                Some((key, res.as_ref().ok()?.as_func()))
            })
            .collect(),
        None => funcs
            .iter()
            .filter_map(|(name, res)| Some((name, res.as_ref().ok()?.as_func())))
            .collect(),
    };
    if ok_funcs.is_empty() {
        return stats;
    }

    // Pre-filter to functions carrying at least one eligible indirect/virtual call so the ~95%
    // non-candidate functions never touch `PlanCx` or `items` lookups.
    let candidates: Vec<(&JsName, &Func, &Interns)> = if ok_funcs.len() >= 64
        && crate::par::num_threads() > 1
    {
        let n_chunks = (crate::par::num_threads() * 4).clamp(1, ok_funcs.len());
        let chunk_size = ok_funcs.len().div_ceil(n_chunks).max(1);
        let chunks: Vec<std::ops::Range<usize>> = (0..ok_funcs.len())
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(ok_funcs.len()))
            .collect();
        crate::par::map(&chunks, |range| {
            let mut out = Vec::new();
            for &(name, func) in &ok_funcs[range.clone()] {
                if !func_has_devirt_candidate(func) {
                    continue;
                }
                if let Some(caller_interns) = items.get(name).and_then(|item| item.jir.interns()) {
                    out.push((name, func, caller_interns));
                }
            }
            out
        })
        .into_iter()
        .flatten()
        .collect()
    } else {
        ok_funcs
            .into_iter()
            .filter_map(|(name, func)| {
                if !func_has_devirt_candidate(func) {
                    return None;
                }
                let caller_interns = items.get(name).and_then(|item| item.jir.interns())?;
                Some((name, func, caller_interns))
            })
            .collect()
    };
    if candidates.is_empty() {
        return stats;
    }

    // 1. Plan rewrites in parallel over candidate callers, preserving exact `BTreeMap` order.
    let planned_by_caller: Vec<(JsName, InternsKey, Vec<PlannedRewrite>)> =
        crate::par::map(&candidates, |&(name, func, caller_interns)| {
            let rewrites = plan(func, caller_interns, funcs, items, vtables, world);
            (!rewrites.is_empty()).then(|| (name.clone(), InternsKey::of(caller_interns), rewrites))
        })
        .into_iter()
        .flatten()
        .collect();
    if planned_by_caller.is_empty() {
        return stats;
    }

    // 2. Resolve any cross-crate target names sequentially in canonical caller order by cloning
    //    each affected `Interns` universe once and appending missing link-name strings (preserving
    //    all existing `StrId`s and guaranteeing deterministic new `StrId` assignment).
    let mut pending_interns: BTreeMap<InternsKey, Interns> = BTreeMap::new();
    let mut resolved_by_caller: Vec<(JsName, InternsKey, bool, Vec<ResolvedRewrite>)> =
        Vec::with_capacity(planned_by_caller.len());
    for (name, universe_key, planned) in planned_by_caller {
        let mut needed_intern = false;
        let mut resolved = Vec::with_capacity(planned.len());
        for rewrite in planned {
            resolved.push(rewrite.map_target(|target_name| match target_name {
                TargetName::Existing(id) => id,
                TargetName::Intern(target) => {
                    needed_intern = true;
                    let owned = pending_interns.entry(universe_key).or_insert_with(|| {
                        items
                            .get(&name)
                            .and_then(|item| item.jir.interns())
                            .expect("planned caller carries interns")
                            .clone()
                    });
                    owned.intern_str(&target)
                }
            }));
        }
        resolved_by_caller.push((name, universe_key, needed_intern, resolved));
    }

    // 3. Apply and verify each caller transactionally in parallel, preserving exact order.
    let applied = crate::par::map(
        &resolved_by_caller,
        |(name, universe_key, needed_intern, rewrites)| {
            let func = funcs.get(name)?.as_ref().ok()?;
            let table = items
                .get(name)
                .and_then(|item| item.jir.interns())
                .map(|interns| &interns.types)?;
            match try_rewrite_func::<_, S>(
                func,
                table,
                |rewritten| apply_rewrites(rewritten, rewrites),
                |_, _| true,
            ) {
                TxOutcome::Unchanged | TxOutcome::RolledBack(_) => None,
                TxOutcome::Committed {
                    func: rewritten,
                    payload: applied_count,
                } => Some((
                    name.clone(),
                    *universe_key,
                    *needed_intern,
                    rewritten,
                    applied_count,
                )),
            }
        },
    );
    let mut committed_universes: BTreeSet<InternsKey> = BTreeSet::new();
    let mut committed_funcs: Vec<(JsName, VerifiedFunc<S>, u32)> = Vec::new();
    for (name, universe_key, needed_intern, rewritten, applied_count) in
        applied.into_iter().flatten()
    {
        if needed_intern {
            committed_universes.insert(universe_key);
        }
        committed_funcs.push((name, rewritten, applied_count));
    }

    // 4. Commit updated `Arc<Interns>` universes for committed cross-crate rewrites, then install
    //    the verified `Func`s.
    if !committed_universes.is_empty() {
        let shared: BTreeMap<InternsKey, Arc<Interns>> = committed_universes
            .into_iter()
            .filter_map(|uk| Some((uk, Arc::new(pending_interns.remove(&uk)?))))
            .collect();
        for item in items.values_mut() {
            let Some(uk) = item.jir.interns().map(InternsKey::of) else {
                continue;
            };
            if let Some(updated) = shared.get(&uk) {
                item.jir.use_shared_interns(Arc::clone(updated));
            }
        }
    }
    for (name, rewritten, applied_count) in committed_funcs {
        stats.applied += applied_count;
        stats.items.insert(name.clone());
        funcs.insert(name, Ok(rewritten));
    }
    stats
}

/// Applies `rewrites` in reverse `(block, op)` order so inserting `OpKind::Deref` before a
/// CHA-devirtualized call never shifts earlier op indices in the same block.
fn apply_rewrites(rewritten: &mut Func, rewrites: &[ResolvedRewrite]) -> Option<u32> {
    let mut applied_count = 0u32;
    for rewrite in rewrites.iter().rev() {
        let block = &rewritten.blocks[rewrite.block];
        let is_invoke = rewrite.op == block.plain_ops.len();
        let origin = if is_invoke {
            let RTerm::Invoke { op, .. } = &block.term else {
                continue;
            };
            op.origin
        } else {
            let Some(op) = block.plain_ops.get(rewrite.op) else {
                continue;
            };
            op.origin
        };
        let deref_insert = match rewrite.receiver {
            ReceiverRewrite::DerefDyn { fat, dyn_ty } => {
                let data_val = rewritten.push_value(dyn_ty, Carrier::Baseline, origin);
                Some((
                    data_val,
                    Op {
                        result: Some(data_val),
                        origin,
                        kind: OpKind::Deref(fat),
                    },
                ))
            }
            ReceiverRewrite::Keep | ReceiverRewrite::ReplaceThin(_) => None,
        };
        let block = &mut rewritten.blocks[rewrite.block];
        let Some(mut call_op) = block.op_mut(rewrite.op) else {
            continue;
        };
        let Some(ThrowingOpMut::Call { callee, args, .. }) = call_op.as_throwing_mut() else {
            continue;
        };
        *callee = RCallee::Direct {
            item: rewrite.item,
            link_name: rewrite.target,
        };
        match (rewrite.receiver, deref_insert) {
            (ReceiverRewrite::Keep, _) => {}
            (ReceiverRewrite::ReplaceThin(receiver), _) => {
                args[0] = receiver;
            }
            (ReceiverRewrite::DerefDyn { .. }, Some((data_val, deref_op))) => {
                args[0] = data_val;
                if is_invoke {
                    block.plain_ops.push(deref_op);
                } else {
                    block.plain_ops.insert(rewrite.op, deref_op);
                }
            }
            (ReceiverRewrite::DerefDyn { .. }, None) => continue,
        }
        applied_count += 1;
    }
    (applied_count > 0).then_some(applied_count)
}

/// Per-function context shared while planning devirtualization rewrites.
struct PlanCx<'a, S> {
    func: &'a Func,
    caller_interns: &'a Interns,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    items: &'a BTreeMap<JsName, LinkItem>,
    vtables: &'a VtableIndex,
    world: &'a WorldClosure,
    def_use: DefUse,
    forwarded: HashMap<ValueId, ValueId>,
}

impl<'a, S> PlanCx<'a, S> {
    fn new(
        func: &'a Func,
        caller_interns: &'a Interns,
        funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        items: &'a BTreeMap<JsName, LinkItem>,
        vtables: &'a VtableIndex,
        world: &'a WorldClosure,
    ) -> Self {
        // Every value's defining op, for the constant traces, plus the one incoming argument of
        // each single-predecessor block's parameters (an inlined body's entry takes that shape,
        // and the constant a caller passed flows through it).
        let def_use = DefUse::of(func);
        let incoming = Cfg::incoming_args(func);
        let mut forwarded: HashMap<ValueId, ValueId> = HashMap::new();
        for (block_id, block) in func.blocks.iter_enumerated() {
            let [args] = incoming[block_id.0 as usize].as_slice() else {
                continue;
            };
            for (position, param) in block.params.iter().enumerate() {
                if let Some(arg) = args.get(position) {
                    forwarded.insert(*param, *arg);
                }
            }
        }
        Self {
            func,
            caller_interns,
            funcs,
            items,
            vtables,
            world,
            def_use,
            forwarded,
        }
    }

    fn resolve(&self, mut v: ValueId) -> Option<&'a OpKind> {
        for _ in 0..64 {
            if let Some(def) = self.def_use.def_kind(self.func, v) {
                match def {
                    OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
                    other => return Some(other),
                }
            } else {
                v = *self.forwarded.get(&v)?;
            }
        }
        None
    }

    fn is_dyn_ref(&self, ty: TypeId) -> bool {
        let table = &self.caller_interns.types;
        matches!(
            table.get(ty).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, .. })
                if matches!(table.get(*pointee).map(|d| &d.kind), Some(TypeKind::Dynamic { .. }))
        )
    }

    /// Resolves a virtual-call receiver through transparent copies, moves, subtype casts, and
    /// whole-trait-object reborrows (`&*fat` / `&mut dyn Trait -> &dyn Trait`) without peeling the
    /// unsizing `PointerCoercion` cast itself.
    fn resolve_virtual_receiver(&self, mut v: ValueId) -> Option<&'a OpKind> {
        for _ in 0..64 {
            if let Some(def) = self.def_use.def_kind(self.func, v) {
                match def {
                    OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: inner,
                        ..
                    } => v = *inner,
                    OpKind::BorrowView {
                        root: Root::Value(inner),
                        path,
                        ..
                    } if path.as_slice() == [Proj::Deref]
                        && self.is_dyn_ref(self.func.values[*inner].ty) =>
                    {
                        v = *inner;
                    }
                    other => return Some(other),
                }
            } else {
                v = *self.forwarded.get(&v)?;
            }
        }
        None
    }

    /// A reified fn pointer's identity: a `ReifyFnPointer` coercion carries it in the `FnDef`
    /// type's resolved instance (the operand is zero-sized), a decoded constant in a `Global`
    /// function reference; the coercion casts between pointer shapes are peeled. The virtual trace
    /// below must NOT peel the unsizing cast — it IS its evidence — so only this helper walks
    /// casts.
    fn fn_target(&self, mut v: ValueId) -> Option<(ItemId, StrId)> {
        for _ in 0..64 {
            match self.resolve(v)? {
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Function(func_ref),
                    offset: 0,
                }) => return Some((func_ref.item, func_ref.link_name)),
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: inner,
                    from,
                    ..
                } => {
                    if let Some(TypeKind::FnDef {
                        instance: Some(instance),
                        ..
                    }) = self.caller_interns.types.get(*from).map(|d| &d.kind)
                    {
                        return Some((instance.item, instance.link_name));
                    }
                    v = *inner;
                }
                OpKind::Cast {
                    kind: CastKind::FnPtrToPtr | CastKind::Subtype,
                    v: inner,
                    ..
                } => v = *inner,
                _ => return None,
            }
        }
        None
    }

    /// Whether the target named `name` is a body the lane built whose parameters align
    /// positionally with `args` arguments and that takes no trailing `Location`.
    fn aligned_by_name(&self, name: &str, args: usize) -> Option<&'a Func> {
        let target = self.funcs.get(name)?.as_ref().ok()?.as_func();
        (!target.sig.abi.caller_location
            && target.sig.abi.spread.is_none()
            && target.params().len() == args)
            .then_some(target)
    }

    /// Whether the target named `link_name` (a caller-scoped id) aligns with `args`.
    fn aligned(&self, link_name: StrId, args: usize) -> Option<()> {
        let name = self.caller_interns.str(link_name)?;
        self.aligned_by_name(name, args).map(|_| ())
    }

    /// Reuses an existing `StrId` in `caller_interns` if present, or schedules `target` to be
    /// interned into the caller's universe when applying the rewrite (cross-crate devirtualization).
    fn resolve_target_name(&self, target: &str) -> TargetName {
        match self.caller_interns.str_id(target) {
            Some(id) => TargetName::Existing(id),
            None => TargetName::Intern(target.to_owned()),
        }
    }

    /// The unique target of a virtual call whose receiver is the unsizing cast of a plain
    /// reference, plus the thin receiver value that replaces the fat pointer.
    fn virtual_target(
        &self,
        args: &[ValueId],
        slot: u32,
        receiver_ty: TypeId,
    ) -> Option<(ItemId, TargetName, ReceiverRewrite)> {
        let table = &self.caller_interns.types;
        let fat = *args.first()?;
        let OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v,
            from,
            ..
        } = self.resolve_virtual_receiver(fat)?
        else {
            return None;
        };
        // A *reference* to a concrete pointee: the virtual lowering hands the vtable's method the
        // data half of the fat pointer, which for a reference is the operand unchanged. A raw
        // pointer is re-wrapped at the cast (`raw_to_ref`) and is not matched.
        let TypeKind::Reference {
            pointee,
            mutable: _,
        } = table.get(*from)?.kind
        else {
            return None;
        };
        if matches!(table.get(pointee)?.kind, TypeKind::Dynamic { .. }) {
            return None; // dyn-to-dyn: not a constant vtable.
        }
        let TypeKind::Dynamic { principal, .. } = table.get(receiver_ty)?.kind else {
            return None;
        };
        let vtable_name = [pointee, table.peeled(pointee)]
            .iter()
            .find_map(|key| self.vtables.get(&(*key, principal)))?;
        let vtable = self.items.get(vtable_name.as_str())?;
        let vtable_body = vtable.jir.body()?.as_vtable()?;
        let VtableMethod::Method(method) = vtable_body.method_at_slot(slot)? else {
            return None;
        };
        let target = vtable.jir.interns()?.str(method.link_name)?;
        self.aligned_by_name(target, args.len())?;
        let target_name = self.resolve_target_name(target);
        // The thin operand must be a value of this function (it is: the cast is one of its ops).
        debug_assert!((v.0 as usize) < self.func.values.len());
        Some((method.item, target_name, ReceiverRewrite::ReplaceThin(*v)))
    }

    /// Closed-world single-implementor CHA target for a virtual call whose receiver is an opaque
    /// `&dyn Trait` / `&mut dyn Trait` reference.
    fn cha_virtual_target(
        &self,
        args: &[ValueId],
        result: Option<ValueId>,
        slot: u32,
        receiver_ty: TypeId,
    ) -> Option<(ItemId, TargetName, ReceiverRewrite)> {
        let caller_table = &self.caller_interns.types;
        let fat = *args.first()?;
        if self.func.values[fat].carrier != Carrier::Baseline {
            return None;
        }
        let TypeKind::Reference {
            pointee: dyn_ty, ..
        } = caller_table.get(self.func.values[fat].ty)?.kind
        else {
            return None;
        };
        let TypeKind::Dynamic {
            principal: Some(fat_principal),
            ..
        } = caller_table.get(dyn_ty)?.kind
        else {
            return None;
        };
        if caller_table.is_zst(dyn_ty) || caller_table.needs_clone(dyn_ty) {
            return None;
        }
        let TypeKind::Dynamic {
            principal: Some(call_principal),
            ..
        } = caller_table.get(receiver_ty)?.kind
        else {
            return None;
        };
        if fat_principal != call_principal {
            return None;
        }
        let WorldClosure::Closed(cha) = self.world else {
            return None;
        };
        let vtable_name = cha.unique.get(&call_principal)?;
        let vtable = self.items.get(vtable_name)?;
        let vtable_body = vtable.jir.body()?.as_vtable()?;
        if vtable_body.trait_ref != Some(call_principal) {
            return None;
        }
        let VtableMethod::Method(method) = vtable_body.method_at_slot(slot)? else {
            return None;
        };
        let target_str = vtable.jir.interns()?.str(method.link_name)?;
        let target_func = self.aligned_by_name(target_str, args.len())?;
        let target_param0 = *target_func.params().first()?;
        if target_func.values[target_param0].carrier != Carrier::Baseline {
            return None;
        }
        // When CHA runs post-repr, every forwarded argument and the return value must agree on
        // `Carrier::Baseline` with the concrete callee so we never cross a carrier boundary.
        for (&arg, &param) in args.iter().skip(1).zip(target_func.params().iter().skip(1)) {
            if self.func.values[arg].carrier != Carrier::Baseline
                || target_func.values[param].carrier != Carrier::Baseline
            {
                return None;
            }
        }
        if let Some(res) = result {
            if self.func.values[res].carrier != Carrier::Baseline {
                return None;
            }
            for block in &target_func.blocks {
                if let RTerm::Return(Some(ret_v)) = block.term {
                    if target_func.values[ret_v].carrier != Carrier::Baseline {
                        return None;
                    }
                }
            }
        }
        let callee_table = &self.items.get(target_str)?.jir.interns()?.types;
        let callee_arg0_ty = *target_func.sig.arguments.first()?;
        let TypeKind::Reference {
            pointee: concrete_pt,
            ..
        } = callee_table.get(callee_arg0_ty)?.kind
        else {
            return None;
        };
        if callee_table.peeled(concrete_pt) != callee_table.peeled(vtable_body.concrete) {
            return None;
        }
        let concrete_desc = callee_table.get(concrete_pt)?;
        if !concrete_desc.layout.is_sized() || concrete_desc.layout.is_zst() {
            return None;
        }
        if result.is_some() && callee_table.is_zst(target_func.sig.result) {
            return None;
        }
        let target_name = self.resolve_target_name(target_str);
        Some((
            method.item,
            target_name,
            ReceiverRewrite::DerefDyn { fat, dyn_ty },
        ))
    }
}

/// The rewrites one function admits, in block-and-op order.
fn plan<S>(
    func: &Func,
    caller_interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    items: &BTreeMap<JsName, LinkItem>,
    vtables: &VtableIndex,
    world: &WorldClosure,
) -> Vec<PlannedRewrite> {
    let mut cx: Option<PlanCx<'_, S>> = None;
    let mut rewrites = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_index, op) in block.all_ops().enumerate() {
            let OpKind::Call {
                callee,
                args,
                track_caller: CallerLocation::None | CallerLocation::NotTracked,
                semantic,
            } = &op.kind
            else {
                continue;
            };
            if semantic.is_host() {
                continue;
            }
            let planned = match callee {
                RCallee::Indirect { function, .. } => {
                    let cx = cx.get_or_insert_with(|| {
                        PlanCx::new(func, caller_interns, funcs, items, vtables, world)
                    });
                    cx.fn_target(*function).and_then(|(item, link_name)| {
                        cx.aligned(link_name, args.len())?;
                        Some(PlannedRewrite {
                            block: block_id,
                            op: op_index,
                            item,
                            target: TargetName::Existing(link_name),
                            receiver: ReceiverRewrite::Keep,
                        })
                    })
                }
                RCallee::Virtual { slot, receiver } => {
                    let cx = cx.get_or_insert_with(|| {
                        PlanCx::new(func, caller_interns, funcs, items, vtables, world)
                    });
                    cx.virtual_target(args, *slot, *receiver)
                        .or_else(|| cx.cha_virtual_target(args, op.result, *slot, *receiver))
                        .map(|(item, target, receiver)| PlannedRewrite {
                            block: block_id,
                            op: op_index,
                            item,
                            target,
                            receiver,
                        })
                }
                _ => None,
            };
            rewrites.extend(planned);
        }
    }
    rewrites
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::item::{ItemMap, Linkage};
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{AbiSignature, Body, DirectItemRef, Signature};
    use crate::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor};
    use crate::jir::OriginId;

    const O: OriginId = OriginId(0);
    const I32: TypeId = TypeId(1);
    const FN_PTR: TypeId = TypeId(10);
    const REF_I32: TypeId = TypeId(2);
    const DYN_TRAIT: TypeId = TypeId(3);
    const REF_DYN_TRAIT: TypeId = TypeId(4);
    const U32: TypeId = TypeId(5);
    const TRAIT_DEF: DefinitionId = DefinitionId {
        crate_id: 7,
        local_hash: 99,
    };

    fn item(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: n,
            },
            instantiation: 0,
        }
    }

    fn sig(args: usize) -> Signature {
        Signature {
            arguments: vec![I32; args],
            result: I32,
            abi: AbiSignature {
                parameters: args as u16,
                ..AbiSignature::default()
            },
        }
    }

    fn interns() -> Interns {
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: true,
                    width: rcgjs_object::jir::types::IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: I32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.intern_type(TypeDescriptor {
            id: FN_PTR,
            name: None,
            kind: TypeKind::FnPtr {
                sig: crate::jir::SigId(0),
            },
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: FN_PTR,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns
    }

    /// `fn g(x) { return x; }`
    fn identity() -> Func {
        let mut b = FuncBuilder::new(item(2), sig(1));
        let x = b.param(I32, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x)));
        b.finish()
    }

    /// `fn f(p) { return (CONST g)(p); }` — or, with `constant` false, through its own
    /// parameter, whose target no trace can name.
    fn calls_through_pointer(g: StrId, constant: bool) -> Func {
        let mut b = FuncBuilder::new(
            item(1),
            Signature {
                arguments: vec![I32, FN_PTR],
                result: I32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let p = b.param(I32, O);
        let fnptr = b.param(FN_PTR, O);
        let function = if constant {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Function(DirectItemRef {
                        item: item(2),
                        link_name: g,
                    }),
                    offset: 0,
                }),
                FN_PTR,
                O,
            )
        } else {
            fnptr
        };
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function,
                    signature: FN_PTR,
                },
                args: vec![p],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        b.finish()
    }

    fn setup(
        constant: bool,
    ) -> (
        Interns,
        BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>>,
    ) {
        let mut interns = interns();
        let g = interns.intern_str("g");
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        funcs.insert(
            JsName::new("g".to_owned()),
            Ok(identity()
                .into_verified(&interns.types)
                .expect("g verifies")),
        );
        funcs.insert(
            JsName::new("f".to_owned()),
            Ok(calls_through_pointer(g, constant)
                .into_verified(&interns.types)
                .expect("f verifies")),
        );
        (interns, funcs)
    }

    fn link_item(name: &str, kind: ItemKind, interns: Arc<Interns>) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: String::new(),
            order: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: crate::item::LinkJir::from_summary_with_interns(
                crate::jir::summary::ItemSummary::synthetic_available(JsName::from(name), None)
                    .with_kind(kind),
                interns,
            ),
        }
    }

    fn devirt(
        interns: &Interns,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>>,
    ) -> DevirtStats {
        let shared = Arc::new(interns.clone());
        let mut items: BTreeMap<JsName, LinkItem> = funcs
            .keys()
            .map(|name| {
                (
                    name.clone(),
                    link_item(name.as_str(), ItemKind::Fn, Arc::clone(&shared)),
                )
            })
            .collect();
        let live: BTreeSet<JsName> = items.keys().cloned().collect();
        let vtables = VtableIndex::new();
        run(funcs, &mut items, &vtables, &live)
    }

    #[test]
    fn a_constant_fn_pointer_call_becomes_direct() {
        let (interns, mut funcs) = setup(true);
        let stats = devirt(&interns, &mut funcs);
        assert_eq!(stats.applied, 1);
        let f = funcs
            .get(&JsName::new("f".to_owned()))
            .and_then(|f| f.as_ref().ok())
            .expect("f");
        let g = interns.str_id("g").unwrap().0;
        let direct = f.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } if link_name.0 == g
            )
        });
        assert!(direct, "the dispatch was rewritten to a direct call");
    }

    #[test]
    fn a_non_unique_target_is_left_alone() {
        let (interns, mut funcs) = setup(false);
        let before = funcs.clone();
        let stats = devirt(&interns, &mut funcs);
        assert_eq!(stats.applied, 0);
        assert_eq!(
            funcs.get(&JsName::new("f".to_owned())),
            before.get(&JsName::new("f".to_owned())),
            "an unknown fn pointer keeps its indirect call"
        );
    }

    #[test]
    fn a_misaligned_target_is_left_alone() {
        // `g` takes one argument; the call passes two: the rewrite must not happen.
        let mut interns = interns();
        let g = interns.intern_str("g");
        let mut b = FuncBuilder::new(item(1), sig(3));
        let p = b.param(I32, O);
        let q = b.param(I32, O);
        let _ = b.param(I32, O);
        let function = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Function(DirectItemRef {
                    item: item(2),
                    link_name: g,
                }),
                offset: 0,
            }),
            FN_PTR,
            O,
        );
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function,
                    signature: FN_PTR,
                },
                args: vec![p, q],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        funcs.insert(
            JsName::new("g".to_owned()),
            Ok(identity()
                .into_verified(&interns.types)
                .expect("g verifies")),
        );
        funcs.insert(
            JsName::new("f".to_owned()),
            Ok(b.finish()
                .into_verified(&interns.types)
                .expect("f verifies")),
        );
        let stats = devirt(&interns, &mut funcs);
        assert_eq!(stats.applied, 0);
    }

    #[test]
    fn translation_validation_devirtualize_preserves_semantics() {
        let (interns, mut funcs) = setup(true);
        let f_before = funcs
            .get(&JsName::new("f".to_owned()))
            .and_then(|r| r.as_ref().ok())
            .expect("f before")
            .clone();
        let g_func = funcs
            .get(&JsName::new("g".to_owned()))
            .and_then(|r| r.as_ref().ok())
            .expect("g")
            .clone();
        let stats = devirt(&interns, &mut funcs);
        assert_eq!(stats.applied, 1);
        let f_after = funcs
            .get(&JsName::new("f".to_owned()))
            .and_then(|r| r.as_ref().ok())
            .expect("f after")
            .clone();

        let g_str = interns.str_id("g").unwrap();
        let callees = BTreeMap::from([(g_str, g_func.as_func())]);
        let hook = |_: &rcgjs_object::jir::semantic::DirectItemRef, _: Vec<rcgjs_interp::Value>| {
            Err(rcgjs_interp::Trap::Hook("unexpected".to_owned()))
        };
        let hooks = rcgjs_interp::Hooks::new(&hook);
        let cases: Vec<rcgjs_interp::InputCase> = vec![
            Box::new(|_| {
                vec![
                    rcgjs_interp::Value::from_int(0, rcgjs_interp::IntWidth::W32, true),
                    rcgjs_interp::Value::from_int(7, rcgjs_interp::IntWidth::W32, true),
                ]
            }),
            Box::new(|_| {
                vec![
                    rcgjs_interp::Value::from_int(
                        (-99_i32) as u32 as u128,
                        rcgjs_interp::IntWidth::W32,
                        true,
                    ),
                    rcgjs_interp::Value::from_int(123, rcgjs_interp::IntWidth::W32, true),
                ]
            }),
        ];
        rcgjs_interp::compare_funcs_resolved(
            &f_before,
            &f_after,
            &interns.types,
            &interns,
            &hooks,
            rcgjs_interp::CalleeResolution::WithMaps {
                before: Some(&callees),
                after: Some(&callees),
                trace: rcgjs_interp::ResolvedCallTrace::Keep,
            },
            &cases,
        )
        .expect("devirtualization must preserve observable JIR-R semantics");
    }

    fn dyn_interns() -> Interns {
        let mut interns = interns();
        let base_js = |peeled: TypeId| JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        };
        interns.intern_type(TypeDescriptor {
            id: REF_I32,
            name: None,
            kind: TypeKind::Reference {
                pointee: I32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: base_js(REF_I32),
        });
        interns.intern_type(TypeDescriptor {
            id: DYN_TRAIT,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(TRAIT_DEF),
                auto: Vec::new(),
            },
            layout: LayoutFacts::default(),
            js: base_js(DYN_TRAIT),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_DYN_TRAIT,
            name: None,
            kind: TypeKind::Reference {
                pointee: DYN_TRAIT,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::MIN),
            js: base_js(REF_DYN_TRAIT),
        });
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width: rcgjs_object::jir::types::IntWidth::W32,
                }),
                ..base_js(U32)
            },
        });
        interns
    }

    fn concrete_method_func() -> Func {
        let mut b = FuncBuilder::new(
            item(20),
            Signature {
                arguments: vec![REF_I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = b.param(REF_I32, O);
        let v = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), I32, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
        b.finish()
    }

    fn make_vtable_item(
        name: &str,
        concrete: TypeId,
        method_item: ItemId,
        method_name: &str,
    ) -> LinkItem {
        let mut vt_interns = dyn_interns();
        let method_str = vt_interns.intern_str(method_name);
        let vt_interns = Arc::new(vt_interns);
        let mut vt = link_item(name, ItemKind::Vtable, Arc::clone(&vt_interns));
        let body = Body::Vtable(rcgjs_object::jir::semantic::VtableBody {
            item: item(30),
            concrete,
            trait_ref: Some(TRAIT_DEF),
            drop_in_place: None,
            size: 4,
            align: std::num::NonZeroU64::new(4).unwrap(),
            methods: vec![VtableMethod::Method(DirectItemRef {
                item: method_item,
                link_name: method_str,
            })],
        });
        vt.jir = crate::item::LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(body.item()),
            )
            .with_kind(ItemKind::Vtable),
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            vt_interns,
            crate::opts::StrRepr::Bytes,
        );
        vt
    }

    #[test]
    fn cross_crate_virtual_call_interns_target_into_caller() {
        // Caller's `Interns` does NOT intern `concrete_method` beforehand.
        let caller_interns = Arc::new(dyn_interns());
        assert!(!caller_interns.contains_str("concrete_method"));

        let mut b = FuncBuilder::new(
            item(10),
            Signature {
                arguments: vec![REF_I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let thin = b.param(REF_I32, O);
        let fat = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: thin,
                from: REF_I32,
                to: REF_DYN_TRAIT,
            },
            REF_DYN_TRAIT,
            O,
        );
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: DYN_TRAIT,
                },
                args: vec![fat],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));

        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        funcs.insert(
            JsName::new("caller".to_owned()),
            Ok(b.finish()
                .into_verified(&caller_interns.types)
                .expect("caller verifies")),
        );
        funcs.insert(
            JsName::new("concrete_method".to_owned()),
            Ok(concrete_method_func()
                .into_verified(&dyn_interns().types)
                .expect("concrete_method verifies")),
        );

        let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        items.insert(
            JsName::new("caller".to_owned()),
            link_item("caller", ItemKind::Fn, Arc::clone(&caller_interns)),
        );
        items.insert(
            JsName::new("concrete_method".to_owned()),
            link_item("concrete_method", ItemKind::Fn, Arc::new(dyn_interns())),
        );
        items.insert(
            JsName::new("vt_i32".to_owned()),
            make_vtable_item("vt_i32", I32, item(20), "concrete_method"),
        );

        let mut vtables = VtableIndex::new();
        vtables.insert((I32, Some(TRAIT_DEF)), "vt_i32".to_owned());
        let live: BTreeSet<JsName> = items.keys().cloned().collect();

        let stats = run(&mut funcs, &mut items, &vtables, &live);
        assert_eq!(stats.applied, 1);

        let updated_interns = items
            .get("caller")
            .and_then(|it| it.jir.interns())
            .expect("updated caller interns");
        let caller = funcs.get("caller").unwrap().as_ref().unwrap();
        caller.verify(&updated_interns.types).expect("verifies");
        let direct_name =
            caller
                .blocks
                .iter()
                .flat_map(|blk| blk.all_ops())
                .find_map(|op| match &op.kind {
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } => Some((updated_interns.str(*link_name), args.clone())),
                    _ => None,
                });
        assert_eq!(direct_name, Some((Some("concrete_method"), vec![thin])));
    }

    #[test]
    fn closed_world_cha_devirtualizes_unique_vtable_and_unwraps_receiver() {
        let mut b = FuncBuilder::new(
            item(11),
            Signature {
                arguments: vec![REF_DYN_TRAIT],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let fat = b.param(REF_DYN_TRAIT, O);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: DYN_TRAIT,
                },
                args: vec![fat],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        let cha_caller = b.finish();

        let run_case = |extra_vtable: bool, export_caller: bool| -> (DevirtStats, Func, Interns) {
            let mut funcs: BTreeMap<
                JsName,
                Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>,
            > = BTreeMap::new();
            let base_interns = dyn_interns();
            funcs.insert(
                JsName::new("caller".to_owned()),
                Ok(cha_caller
                    .clone()
                    .into_verified(&base_interns.types)
                    .expect("cha_caller verifies")),
            );
            funcs.insert(
                JsName::new("concrete_method".to_owned()),
                Ok(concrete_method_func()
                    .into_verified(&base_interns.types)
                    .expect("concrete_method verifies")),
            );

            let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
            let mut caller_item = link_item("caller", ItemKind::Fn, Arc::new(dyn_interns()));
            if export_caller {
                caller_item.linkage = Linkage::exported("caller".into());
            }
            items.insert(JsName::new("caller".to_owned()), caller_item);
            items.insert(
                JsName::new("concrete_method".to_owned()),
                link_item("concrete_method", ItemKind::Fn, Arc::new(dyn_interns())),
            );
            items.insert(
                JsName::new("vt_i32".to_owned()),
                make_vtable_item("vt_i32", I32, item(20), "concrete_method"),
            );
            if extra_vtable {
                items.insert(
                    JsName::new("vt_u32".to_owned()),
                    make_vtable_item("vt_u32", U32, item(21), "other_method"),
                );
            }
            let vtables = VtableIndex::new();
            let live: BTreeSet<JsName> = items.keys().cloned().collect();
            let stats = run(&mut funcs, &mut items, &vtables, &live);
            let out_func = funcs.remove("caller").unwrap().unwrap().into_inner();
            let out_interns = items.get("caller").unwrap().jir.interns().unwrap().clone();
            (stats, out_func, out_interns)
        };

        // Closed world with exactly one live vtable: devirtualizes via `OpKind::Deref(fat)`.
        let (stats, out_func, out_interns) = run_case(false, false);
        assert_eq!(stats.applied, 1);
        out_func
            .verify(&out_interns.types)
            .expect("CHA func verifies");
        let ops = &out_func.blocks[FuncBuilder::ENTRY].plain_ops;
        assert_eq!(ops.len(), 2);
        let data_val = match &ops[0].kind {
            OpKind::Deref(ptr) => {
                assert_eq!(*ptr, fat);
                ops[0].result.expect("deref result")
            }
            other => panic!("expected Deref(fat) before CHA call, got {other:?}"),
        };
        assert_eq!(out_func.values[data_val].ty, DYN_TRAIT);
        assert!(matches!(
            &ops[1].kind,
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                ..
            } if out_interns.str(*link_name) == Some("concrete_method")
                && args.as_slice() == [data_val]
        ));

        // Multiple live vtables for the same principal: CHA must NOT fire.
        let (stats_multi, _, _) = run_case(true, false);
        assert_eq!(stats_multi.applied, 0);

        // Exported function accepting `&dyn Trait`: CHA must NOT fire.
        let (stats_export, _, _) = run_case(false, true);
        assert_eq!(stats_export.applied, 0);
    }

    #[test]
    fn cha_disqualify_memo_matches_through_pointers_walk_across_cycles_and_shared_table() {
        use crate::jir::types::{AdtMeta, FieldDescriptor, FieldKey, TypeWalk, VariantDescriptor};

        const TRAIT_A: DefinitionId = TRAIT_DEF;
        const TRAIT_B: DefinitionId = DefinitionId {
            crate_id: 7,
            local_hash: 100,
        };
        const DYN_B: TypeId = TypeId(30);
        const NODE_PTR: TypeId = TypeId(31);
        const NODE_ENUM: TypeId = TypeId(32);
        const PHANTOM_B: TypeId = TypeId(33);
        const OUTER_STRUCT: TypeId = TypeId(34);
        const MISSING_TY: TypeId = TypeId(999);
        const REF_MISSING: TypeId = TypeId(35);

        let mut base = dyn_interns();
        let empty_js = |id: TypeId| JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        };
        let v_rec = base.intern_str("Rec");
        let v_dyn = base.intern_str("Dyn");
        let s_phantom = base.intern_str("Phantom");
        let s_outer = base.intern_str("Outer");
        let f0 = base.intern_str("_0");

        base.intern_type(TypeDescriptor {
            id: DYN_B,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(TRAIT_B),
                auto: Vec::new(),
            },
            layout: LayoutFacts::default(),
            js: empty_js(DYN_B),
        });
        base.intern_type(TypeDescriptor {
            id: NODE_PTR,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: NODE_ENUM,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: empty_js(NODE_PTR),
        });
        base.intern_type(TypeDescriptor {
            id: NODE_ENUM,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 32,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: v_rec,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0),
                                ty: NODE_PTR,
                                offset: 0,
                            }],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_dyn,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0),
                                ty: REF_DYN_TRAIT,
                                offset: 0,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: crate::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::MIN),
            js: empty_js(NODE_ENUM),
        });
        // `Adt::args` carries `DYN_B`, which `TypeWalk::ThroughPointers` must NOT traverse.
        base.intern_type(TypeDescriptor {
            id: PHANTOM_B,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 33,
                },
                args: vec![DYN_B],
                kind: AdtKind::Struct {
                    name: s_phantom,
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::zst(),
            js: empty_js(PHANTOM_B),
        });
        base.intern_type(TypeDescriptor {
            id: OUTER_STRUCT,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 34,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_outer,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f0),
                            ty: NODE_PTR,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f0),
                            ty: PHANTOM_B,
                            offset: 4,
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::MIN),
            js: empty_js(OUTER_STRUCT),
        });
        base.intern_type(TypeDescriptor {
            id: REF_MISSING,
            name: None,
            kind: TypeKind::Reference {
                pointee: MISSING_TY,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: empty_js(REF_MISSING),
        });

        let expected_for = |root: TypeId| -> (bool, BTreeSet<DefinitionId>) {
            let mut ok = true;
            let mut disq = BTreeSet::new();
            base.types
                .visit_types(root, TypeWalk::ThroughPointers, &mut |cur| {
                    if !ok {
                        return;
                    }
                    match base.types.get(cur).map(|d| &d.kind) {
                        None => ok = false,
                        Some(TypeKind::Dynamic {
                            principal: Some(p), ..
                        }) => {
                            disq.insert(*p);
                        }
                        _ => {}
                    }
                });
            (ok, disq)
        };

        let mut memo = ChaDisqualifyMemo::default();
        let mut slots = BTreeMap::new();
        let mut expected_all = BTreeSet::new();
        // Query in repeated/overlapping orders over the same `TypeTable`.
        for root in [PHANTOM_B, NODE_ENUM, OUTER_STRUCT, NODE_PTR, OUTER_STRUCT] {
            let (exp_ok, exp_disq) = expected_for(root);
            assert!(exp_ok);
            expected_all.extend(exp_disq);
            assert!(memo.disqualify_dyn_principals(root, &base.types, &mut slots));
        }
        let actual_all: BTreeSet<DefinitionId> = slots
            .iter()
            .filter_map(|(&p, s)| matches!(s, ChaSlot::Disqualified).then_some(p))
            .collect();
        assert_eq!(actual_all, expected_all);
        assert!(actual_all.contains(&TRAIT_A));
        assert!(!actual_all.contains(&TRAIT_B));

        // Missing descriptor must return `false` just like the unmemoized walk.
        let (exp_missing_ok, _) = expected_for(REF_MISSING);
        assert!(!exp_missing_ok);
        assert!(!memo.disqualify_dyn_principals(REF_MISSING, &base.types, &mut slots));
    }

    #[test]
    fn func_has_devirt_candidate_matches_plain_and_invoke_dispatches() {
        use crate::jir::repr::{BlockTarget, ThrowingOpKind};

        assert!(!func_has_devirt_candidate(&identity()));
        assert!(!func_has_virtual_candidate(&identity()));

        let mut base = dyn_interns();
        let g = base.intern_str("g");
        let indirect_plain = calls_through_pointer(g, true);
        assert!(func_has_devirt_candidate(&indirect_plain));
        assert!(!func_has_virtual_candidate(&indirect_plain));

        // Direct call only -> not a candidate.
        let mut direct_only = FuncBuilder::new(item(40), sig(1));
        let x = direct_only.param(I32, O);
        let r = direct_only.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: g,
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        direct_only.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        assert!(!func_has_devirt_candidate(&direct_only.finish()));

        // Virtual call inside `RTerm::Invoke` -> candidate and virtual candidate.
        let mut invoke_virt = FuncBuilder::new(
            item(41),
            Signature {
                arguments: vec![REF_DYN_TRAIT],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let fat = invoke_virt.param(REF_DYN_TRAIT, O);
        let normal = invoke_virt.block();
        let unwind = invoke_virt.block();
        let res = invoke_virt.invoke_op(
            FuncBuilder::ENTRY,
            ThrowingOpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: DYN_TRAIT,
                },
                args: vec![fat],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
            BlockTarget::bare(normal),
            BlockTarget::bare(unwind),
        );
        invoke_virt.terminate(normal, RTerm::Return(Some(res)));
        invoke_virt.terminate(unwind, RTerm::Throw(None));
        let invoke_func = invoke_virt.finish();
        assert!(func_has_devirt_candidate(&invoke_func));
        assert!(func_has_virtual_candidate(&invoke_func));

        // Tracked caller location -> excluded from devirt candidates.
        let mut tracked = FuncBuilder::new(
            item(42),
            Signature {
                arguments: vec![REF_DYN_TRAIT],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let fat2 = tracked.param(REF_DYN_TRAIT, O);
        let r2 = tracked.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: DYN_TRAIT,
                },
                args: vec![fat2],
                track_caller: CallerLocation::Forward,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        tracked.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r2)));
        assert!(!func_has_devirt_candidate(&tracked.finish()));
    }

    #[test]
    fn parallel_devirt_and_cha_over_many_callers_preserves_deterministic_interns_and_stats() {
        // Build 80 functions (above both the 64-func pre-filter threshold and 32-func CHA parallel
        // threshold): 60 non-candidates, 10 indirect callers, and 10 CHA virtual callers sharing
        // one `Interns` universe without `concrete_method` pre-interned.
        let mut shared_interns_val = dyn_interns();
        let g_str = shared_interns_val.intern_str("g");
        let shared_interns = Arc::new(shared_interns_val);
        assert!(!shared_interns.contains_str("concrete_method"));

        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();

        funcs.insert(
            JsName::new("g".to_owned()),
            Ok(identity()
                .into_verified(&shared_interns.types)
                .expect("g verifies")),
        );
        items.insert(
            JsName::new("g".to_owned()),
            link_item("g", ItemKind::Fn, Arc::clone(&shared_interns)),
        );
        funcs.insert(
            JsName::new("concrete_method".to_owned()),
            Ok(concrete_method_func()
                .into_verified(&shared_interns.types)
                .expect("concrete_method verifies")),
        );
        items.insert(
            JsName::new("concrete_method".to_owned()),
            link_item("concrete_method", ItemKind::Fn, Arc::new(dyn_interns())),
        );
        items.insert(
            JsName::new("vt_i32".to_owned()),
            make_vtable_item("vt_i32", I32, item(20), "concrete_method"),
        );

        for i in 0..60u64 {
            let name = format!("plain_{i:03}");
            funcs.insert(
                JsName::new(name.clone()),
                Ok(identity()
                    .into_verified(&shared_interns.types)
                    .expect("plain verifies")),
            );
            items.insert(
                JsName::new(name.clone()),
                link_item(&name, ItemKind::Fn, Arc::clone(&shared_interns)),
            );
        }

        let mut expected_items = BTreeSet::new();
        for i in 0..10u64 {
            let name = format!("ind_{i:03}");
            expected_items.insert(JsName::new(name.clone()));
            funcs.insert(
                JsName::new(name.clone()),
                Ok(calls_through_pointer(g_str, true)
                    .into_verified(&shared_interns.types)
                    .expect("ind verifies")),
            );
            items.insert(
                JsName::new(name.clone()),
                link_item(&name, ItemKind::Fn, Arc::clone(&shared_interns)),
            );
        }

        for i in 0..10u64 {
            let name = format!("virt_{i:03}");
            expected_items.insert(JsName::new(name.clone()));
            let mut b = FuncBuilder::new(
                item(100 + i),
                Signature {
                    arguments: vec![REF_DYN_TRAIT],
                    result: I32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let fat = b.param(REF_DYN_TRAIT, O);
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: DYN_TRAIT,
                    },
                    args: vec![fat],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            funcs.insert(
                JsName::new(name.clone()),
                Ok(b.finish()
                    .into_verified(&shared_interns.types)
                    .expect("virt verifies")),
            );
            items.insert(
                JsName::new(name.clone()),
                link_item(&name, ItemKind::Fn, Arc::clone(&shared_interns)),
            );
        }

        let live: BTreeSet<JsName> = items.keys().cloned().collect();
        let vtables = VtableIndex::new();
        let stats = run(&mut funcs, &mut items, &vtables, &live);
        assert_eq!(stats.applied, 20);
        assert_eq!(stats.items, expected_items);

        let expected_id = items
            .get("virt_000")
            .and_then(|it| it.jir.interns())
            .and_then(|ins| ins.str_id("concrete_method"))
            .expect("concrete_method interned into shared universe");
        for i in 0..10u64 {
            let name = format!("virt_{i:03}");
            let updated_interns = items.get(name.as_str()).unwrap().jir.interns().unwrap();
            assert_eq!(updated_interns.str_id("concrete_method"), Some(expected_id));
            let f = funcs.get(name.as_str()).unwrap().as_ref().unwrap();
            f.verify(&updated_interns.types)
                .expect("rewritten verifies");
            let has_direct = f.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } if *link_name == expected_id
                )
            });
            assert!(has_direct, "{name} should call concrete_method directly");
        }
    }

    fn make_cha_caller(item_id: u64) -> (Func, ValueId) {
        let mut b = FuncBuilder::new(
            item(item_id),
            Signature {
                arguments: vec![REF_DYN_TRAIT],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let fat = b.param(REF_DYN_TRAIT, O);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: DYN_TRAIT,
                },
                args: vec![fat],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        (b.finish(), fat)
    }

    #[test]
    fn from_cha_vtables_empty_is_open_and_preserves_local_devirt() {
        let world = WorldClosure::from_cha_vtables(BTreeMap::new());
        assert!(matches!(world, WorldClosure::Open));

        let mut base = dyn_interns();
        let g_str = base.intern_str("g");
        let shared = Arc::new(base);
        let (cha_caller, _) = make_cha_caller(200);

        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        funcs.insert(
            JsName::from("g"),
            Ok(identity().into_verified(&shared.types).expect("g verifies")),
        );
        funcs.insert(
            JsName::from("ind"),
            Ok(calls_through_pointer(g_str, true)
                .into_verified(&shared.types)
                .expect("ind verifies")),
        );
        funcs.insert(
            JsName::from("virt"),
            Ok(cha_caller
                .into_verified(&shared.types)
                .expect("virt verifies")),
        );
        funcs.insert(
            JsName::from("concrete_method"),
            Ok(concrete_method_func()
                .into_verified(&shared.types)
                .expect("concrete_method verifies")),
        );

        let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for name in ["g", "ind", "virt", "concrete_method"] {
            items.insert(
                JsName::from(name),
                link_item(name, ItemKind::Fn, Arc::clone(&shared)),
            );
        }
        items.insert(
            JsName::from("vt_i32"),
            make_vtable_item("vt_i32", I32, item(20), "concrete_method"),
        );

        let vtables = VtableIndex::new();
        let stats = run_with_world(&mut funcs, &mut items, &vtables, &world, None);
        assert_eq!(stats.applied, 1);
        assert_eq!(stats.items, BTreeSet::from([JsName::from("ind")]));
    }

    #[test]
    fn from_cha_vtables_and_run_with_world_scopes_to_target_callers() {
        let (cha_caller_a, fat_a) = make_cha_caller(201);
        let (cha_caller_b, _) = make_cha_caller(202);
        let base_interns = dyn_interns();

        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        funcs.insert(
            JsName::from("caller_a"),
            Ok(cha_caller_a
                .into_verified(&base_interns.types)
                .expect("caller_a verifies")),
        );
        funcs.insert(
            JsName::from("caller_b"),
            Ok(cha_caller_b
                .into_verified(&base_interns.types)
                .expect("caller_b verifies")),
        );
        funcs.insert(
            JsName::from("concrete_method"),
            Ok(concrete_method_func()
                .into_verified(&base_interns.types)
                .expect("concrete_method verifies")),
        );

        let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        items.insert(
            JsName::from("caller_a"),
            link_item("caller_a", ItemKind::Fn, Arc::new(dyn_interns())),
        );
        items.insert(
            JsName::from("caller_b"),
            link_item("caller_b", ItemKind::Fn, Arc::new(dyn_interns())),
        );
        items.insert(
            JsName::from("concrete_method"),
            link_item("concrete_method", ItemKind::Fn, Arc::new(dyn_interns())),
        );
        items.insert(
            JsName::from("vt_i32"),
            make_vtable_item("vt_i32", I32, item(20), "concrete_method"),
        );

        let world =
            WorldClosure::from_cha_vtables(BTreeMap::from([(TRAIT_DEF, JsName::from("vt_i32"))]));
        let vtables = VtableIndex::new();

        // Empty target set must be a strict no-op.
        let empty = BTreeSet::new();
        let empty_stats = run_with_world(&mut funcs, &mut items, &vtables, &world, Some(&empty));
        assert_eq!(empty_stats.applied, 0);
        assert!(empty_stats.items.is_empty());

        // Partition target set includes `caller_a` (and a non-function item name that is skipped)
        // while excluding `caller_b`.
        let targets = BTreeSet::from([JsName::from("caller_a"), JsName::from("vt_i32")]);
        let caller_b_before = funcs.get("caller_b").cloned();
        let stats = run_with_world(&mut funcs, &mut items, &vtables, &world, Some(&targets));
        assert_eq!(stats.applied, 1);
        assert_eq!(stats.items, BTreeSet::from([JsName::from("caller_a")]));

        let a_interns = items.get("caller_a").unwrap().jir.interns().unwrap();
        let a_func = funcs.get("caller_a").unwrap().as_ref().unwrap();
        a_func
            .verify(&a_interns.types)
            .expect("rewritten caller_a verifies");
        let ops = &a_func.blocks[FuncBuilder::ENTRY].plain_ops;
        assert_eq!(ops.len(), 2);
        let data_val = match &ops[0].kind {
            OpKind::Deref(ptr) => {
                assert_eq!(*ptr, fat_a);
                ops[0].result.expect("deref result")
            }
            other => panic!("expected Deref(fat) before CHA call, got {other:?}"),
        };
        assert!(matches!(
            &ops[1].kind,
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                ..
            } if a_interns.str(*link_name) == Some("concrete_method")
                && args.as_slice() == [data_val]
        ));

        // `caller_b` was outside `target_callers` and must remain untouched.
        assert_eq!(funcs.get("caller_b"), caller_b_before.as_ref());
    }

    #[test]
    fn run_with_world_fails_closed_on_undecoded_or_mismatched_cha_vtable() {
        const OTHER_TRAIT: DefinitionId = DefinitionId {
            crate_id: 7,
            local_hash: 101,
        };
        let (cha_caller, _) = make_cha_caller(203);
        let base_interns = dyn_interns();

        let make_state = |vtable_item: LinkItem| {
            let mut funcs: BTreeMap<
                JsName,
                Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>,
            > = BTreeMap::new();
            funcs.insert(
                JsName::from("caller"),
                Ok(cha_caller
                    .clone()
                    .into_verified(&base_interns.types)
                    .expect("caller verifies")),
            );
            funcs.insert(
                JsName::from("concrete_method"),
                Ok(concrete_method_func()
                    .into_verified(&base_interns.types)
                    .expect("concrete_method verifies")),
            );
            let mut items = BTreeMap::new();
            items.insert(
                JsName::from("caller"),
                link_item("caller", ItemKind::Fn, Arc::new(dyn_interns())),
            );
            items.insert(
                JsName::from("concrete_method"),
                link_item("concrete_method", ItemKind::Fn, Arc::new(dyn_interns())),
            );
            items.insert(JsName::from("vt_bad"), vtable_item);
            (funcs, items)
        };

        let world =
            WorldClosure::from_cha_vtables(BTreeMap::from([(TRAIT_DEF, JsName::from("vt_bad"))]));
        let targets = BTreeSet::from([JsName::from("caller")]);
        let vtables = VtableIndex::new();

        // 1. Undecoded vtable (summary-only, no body): fails closed.
        let (mut funcs_undecoded, mut items_undecoded) = make_state(link_item(
            "vt_bad",
            ItemKind::Vtable,
            Arc::new(dyn_interns()),
        ));
        let stats_undecoded = run_with_world(
            &mut funcs_undecoded,
            &mut items_undecoded,
            &vtables,
            &world,
            Some(&targets),
        );
        assert_eq!(stats_undecoded.applied, 0);

        // 2. Decoded vtable whose `trait_ref` does not match `TRAIT_DEF`: fails closed.
        let mut vt_interns = dyn_interns();
        let method_str = vt_interns.intern_str("concrete_method");
        let vt_interns = Arc::new(vt_interns);
        let mut mismatched = link_item("vt_bad", ItemKind::Vtable, Arc::clone(&vt_interns));
        let body = Body::Vtable(rcgjs_object::jir::semantic::VtableBody {
            item: item(31),
            concrete: I32,
            trait_ref: Some(OTHER_TRAIT),
            drop_in_place: None,
            size: 4,
            align: std::num::NonZeroU64::new(4).unwrap(),
            methods: vec![VtableMethod::Method(DirectItemRef {
                item: item(20),
                link_name: method_str,
            })],
        });
        mismatched.jir = crate::item::LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from("vt_bad"),
                Some(body.item()),
            )
            .with_kind(ItemKind::Vtable),
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            vt_interns,
            crate::opts::StrRepr::Bytes,
        );
        let (mut funcs_mismatched, mut items_mismatched) = make_state(mismatched);
        let stats_mismatched = run_with_world(
            &mut funcs_mismatched,
            &mut items_mismatched,
            &vtables,
            &world,
            Some(&targets),
        );
        assert_eq!(stats_mismatched.applied, 0);
    }
}
