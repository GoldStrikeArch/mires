//! Devirtualization (phase 5, D6 + closed-world CHA): a dispatch whose target is **unique and
//! constant** becomes a direct call; everything else is left exactly as it was.
//!
//! Three shapes:
//!
//! * a [`Callee::Indirect`] call whose function operand traces through `Copy`/`Move` to a constant
//!   function reference ([`ConstTree::Global`] at offset 0) or `ReifyFnPointer` coercion;
//! * a [`Callee::Virtual`] call whose receiver traces through `Copy`/`Move`/`Subtype`/reborrow
//!   `BorrowView([Deref])` to the unsizing [`OpKind::Cast`] of a plain reference, so the vtable is
//!   the compile-time constant of one concrete type (supporting cross-crate targets by interning
//!   missing target names into the caller's shared [`Interns`] universe);
//! * a [`Callee::Virtual`] call on a plain `&dyn Trait` / `&mut dyn Trait` receiver whose
//!   principal trait has **exactly one** live vtable across a verified closed world (no declined
//!   non-standard functions, no supertrait upcast/transmute/host/export escape hatches): inserts
//!   `data = OpKind::Deref(fat)` (`fat.$p`) immediately before the call and rewrites the dispatch
//!   to `Callee::Direct`.
//!
//! A rewrite happens only when the target's body is one the lane also built, with a positionally
//! aligned signature and no trailing caller `Location`, so the direct lowering spells exactly the
//! call the dispatch would have made. Every rewrite is applied transactionally and re-verified
//! under its observed carriers; any failure reverts the whole function.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{
    Carrier, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    BodySemantic, CallSemantic, Callee, CastKind, ConstTree, DefinitionId, GlobalReference, ItemId,
    TypeId, VtableEntry,
};
use crate::jir::types::{TypeKind, TypeTable, TypeWalk};
use crate::jir::BodyKind;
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

/// One planned rewrite before cross-crate link-name interning.
struct PlannedRewrite {
    block: RBlockId,
    op: usize,
    item: ItemId,
    target_name: TargetName,
    receiver: ReceiverRewrite,
}

/// One resolved rewrite ready to apply to a cloned [`Func`].
struct ResolvedRewrite {
    block: RBlockId,
    op: usize,
    item: ItemId,
    link_name: StrId,
    receiver: ReceiverRewrite,
}

/// Single-implementor entry in [`ChaIndex`]: the unique live vtable item for a principal trait.
struct ChaUniqueVtable {
    vtable_name: JsName,
    concrete: TypeId,
}

/// Closed-world Class Hierarchy Analysis (CHA) index over the linked program's live items.
#[derive(Default)]
struct ChaIndex {
    unique: BTreeMap<DefinitionId, ChaUniqueVtable>,
}

impl ChaIndex {
    fn build<S>(
        items: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        live: &BTreeSet<JsName>,
    ) -> Self {
        if live.is_empty() {
            return Self::default();
        }
        let mut by_principal: BTreeMap<DefinitionId, Vec<(JsName, TypeId)>> = BTreeMap::new();
        let mut disqualified: BTreeSet<DefinitionId> = BTreeSet::new();

        for name in live {
            let Some(item) = items.get(name) else {
                return Self::default();
            };
            if !scan_live_item_for_cha(
                name,
                item,
                items,
                funcs,
                &mut by_principal,
                &mut disqualified,
            ) {
                return Self::default();
            }
        }

        for (name, res) in funcs {
            if !live.contains(name) {
                continue;
            }
            let Ok(func) = res else {
                return Self::default();
            };
            let Some(item) = items.get(name) else {
                return Self::default();
            };
            let Some(interns) = item.jir.interns() else {
                return Self::default();
            };
            if !scan_func_for_cha(item, func, &interns.types, &mut disqualified) {
                return Self::default();
            }
        }

        let mut unique = BTreeMap::new();
        for (principal, mut vtables) in by_principal {
            if !disqualified.contains(&principal) && vtables.len() == 1 {
                let (vtable_name, concrete) = vtables.pop().expect("checked len == 1");
                unique.insert(
                    principal,
                    ChaUniqueVtable {
                        vtable_name,
                        concrete,
                    },
                );
            }
        }
        Self { unique }
    }
}

fn collect_dyn_principals(ty: TypeId, types: &TypeTable, out: &mut BTreeSet<DefinitionId>) -> bool {
    let mut complete = true;
    types.visit_types(ty, TypeWalk::ThroughPointers, &mut |cur| {
        if !complete {
            return;
        }
        match types.get(cur).map(|d| &d.kind) {
            None => complete = false,
            Some(TypeKind::Dynamic {
                principal: Some(p), ..
            }) => {
                out.insert(*p);
            }
            _ => {}
        }
    });
    complete
}

fn scan_live_item_for_cha<S>(
    name: &JsName,
    item: &LinkItem,
    items: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    by_principal: &mut BTreeMap<DefinitionId, Vec<(JsName, TypeId)>>,
    disqualified: &mut BTreeSet<DefinitionId>,
) -> bool {
    match item.kind {
        ItemKind::Vtable => {
            let (Some(body), Some(interns)) = (item.jir.body.as_ref(), item.jir.interns()) else {
                return false;
            };
            let BodyKind::Vtable {
                concrete,
                trait_ref,
                entries,
            } = &body.kind
            else {
                return false;
            };
            if let Some(principal) = *trait_ref {
                by_principal
                    .entry(principal)
                    .or_default()
                    .push((name.clone(), *concrete));
            }
            for entry in entries {
                if let VtableEntry::TraitVPtr(super_str) = entry {
                    let Some(super_name) = interns.str(*super_str) else {
                        return false;
                    };
                    let Some(super_body) =
                        items.get(super_name).and_then(|it| it.jir.body.as_ref())
                    else {
                        return false;
                    };
                    let BodyKind::Vtable {
                        trait_ref: super_trait,
                        ..
                    } = &super_body.kind
                    else {
                        return false;
                    };
                    if let Some(sup_p) = *super_trait {
                        disqualified.insert(sup_p);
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
            let (Some(body), Some(interns)) = (item.jir.body.as_ref(), item.jir.interns()) else {
                return false;
            };
            if !matches!(body.semantic, BodySemantic::Standard(_)) {
                return false;
            }
            for &arg_ty in &body.signature.arguments {
                if !collect_dyn_principals(arg_ty, &interns.types, disqualified) {
                    return false;
                }
            }
            collect_dyn_principals(body.signature.result, &interns.types, disqualified)
        }
        ItemKind::Import => {
            let (Some(body), Some(interns)) = (item.jir.body.as_ref(), item.jir.interns()) else {
                return false;
            };
            for &arg_ty in &body.signature.arguments {
                if !collect_dyn_principals(arg_ty, &interns.types, disqualified) {
                    return false;
                }
            }
            collect_dyn_principals(body.signature.result, &interns.types, disqualified)
        }
        ItemKind::Static => {
            let is_boundary = item.linkage.exported || item.linkage.root || item.dts.is_some();
            if !is_boundary {
                return true;
            }
            let (Some(body), Some(interns)) = (item.jir.body.as_ref(), item.jir.interns()) else {
                return false;
            };
            collect_dyn_principals(body.signature.result, &interns.types, disqualified)
        }
        ItemKind::Alloc | ItemKind::Const => true,
    }
}

fn is_js_boundary_item(item: &LinkItem) -> bool {
    item.linkage.exported
        || item.linkage.root
        || item.dts.is_some()
        || item.jir.body.as_ref().is_some_and(|body| {
            matches!(
                body.semantic,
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
    disqualified: &mut BTreeSet<DefinitionId>,
) -> bool {
    if is_js_boundary_item(item) {
        for &arg_ty in &func.sig.arguments {
            if !collect_dyn_principals(arg_ty, types, disqualified) {
                return false;
            }
        }
        if !collect_dyn_principals(func.sig.result, types, disqualified) {
            return false;
        }
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Zombie(_)
                | OpKind::Call {
                    semantic: CallSemantic::RawJavaScript,
                    ..
                } => return false,
                OpKind::Cast {
                    kind: CastKind::DynUpcast { .. } | CastKind::Transmute | CastKind::PtrToPtr,
                    to,
                    ..
                } => {
                    if !collect_dyn_principals(*to, types, disqualified) {
                        return false;
                    }
                }
                OpKind::SliceView { .. } | OpKind::Aggregate { .. } => {
                    if let Some(res) = op.result {
                        let Some(ty) = func.ty(res) else {
                            return false;
                        };
                        if !collect_dyn_principals(ty, types, disqualified) {
                            return false;
                        }
                    }
                }
                OpKind::Intrinsic { args, .. } => {
                    if let Some(res) = op.result {
                        let Some(ty) = func.ty(res) else {
                            return false;
                        };
                        if !collect_dyn_principals(ty, types, disqualified) {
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
                        if mutable_ptr && !collect_dyn_principals(ty, types, disqualified) {
                            return false;
                        }
                    }
                }
                OpKind::Host { args, .. }
                | OpKind::Call {
                    host: Some(_),
                    args,
                    ..
                }
                | OpKind::Call {
                    callee: Callee::Foreign { .. } | Callee::Runtime { .. },
                    args,
                    ..
                } => {
                    if let Some(res) = op.result {
                        let Some(ty) = func.ty(res) else {
                            return false;
                        };
                        if !collect_dyn_principals(ty, types, disqualified) {
                            return false;
                        }
                    }
                    for &arg in args {
                        let Some(ty) = func.ty(arg) else {
                            return false;
                        };
                        if !collect_dyn_principals(ty, types, disqualified) {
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

/// Runs the pass over every `Ok` func, in place, interning any newly referenced cross-crate target
/// names into the caller's shared [`Interns`] universe.
pub fn run<S>(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    items: &mut BTreeMap<JsName, LinkItem>,
    vtables: &VtableIndex,
    live: &BTreeSet<JsName>,
) -> DevirtStats {
    let mut stats = DevirtStats::default();
    let cha = ChaIndex::build(items, funcs, live);

    // 1. Plan rewrites with immutable borrows of `funcs` and `items`.
    let mut planned_by_caller: Vec<(JsName, usize, Vec<PlannedRewrite>)> = Vec::new();
    for (name, res) in funcs.iter() {
        let Ok(func) = res else {
            continue;
        };
        let Some(caller_interns) = items.get(name).and_then(|item| item.jir.interns()) else {
            continue;
        };
        let rewrites = plan(func, caller_interns, funcs, items, vtables, &cha);
        if !rewrites.is_empty() {
            let universe_key = std::ptr::from_ref(caller_interns) as usize;
            planned_by_caller.push((name.clone(), universe_key, rewrites));
        }
    }
    if planned_by_caller.is_empty() {
        return stats;
    }

    // 2. Resolve any cross-crate target names by cloning each affected `Interns` universe once
    //    and appending missing link-name strings (preserving all existing `StrId`s).
    let mut pending_interns: BTreeMap<usize, Interns> = BTreeMap::new();
    let mut resolved_by_caller: Vec<(JsName, usize, bool, Vec<ResolvedRewrite>)> =
        Vec::with_capacity(planned_by_caller.len());
    for (name, universe_key, planned) in planned_by_caller {
        let mut needed_intern = false;
        let mut resolved = Vec::with_capacity(planned.len());
        for rewrite in planned {
            let link_name = match rewrite.target_name {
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
            };
            resolved.push(ResolvedRewrite {
                block: rewrite.block,
                op: rewrite.op,
                item: rewrite.item,
                link_name,
                receiver: rewrite.receiver,
            });
        }
        resolved_by_caller.push((name, universe_key, needed_intern, resolved));
    }

    // 3. Apply and verify each caller transactionally.
    let mut committed_universes: BTreeSet<usize> = BTreeSet::new();
    let mut committed_funcs: Vec<(JsName, VerifiedFunc<S>, u32)> = Vec::new();
    for (name, universe_key, needed_intern, rewrites) in resolved_by_caller {
        let Some(Ok(func)) = funcs.get(&name) else {
            continue;
        };
        let Some(table) = items
            .get(&name)
            .and_then(|item| item.jir.interns())
            .map(|interns| &interns.types)
        else {
            continue;
        };
        match try_rewrite_func::<_, S>(
            func,
            table,
            |rewritten| apply_rewrites(rewritten, &rewrites),
            |_, _| true,
        ) {
            TxOutcome::Unchanged | TxOutcome::RolledBack => {}
            TxOutcome::Committed {
                func: rewritten,
                payload: applied_count,
            } => {
                if needed_intern {
                    committed_universes.insert(universe_key);
                }
                committed_funcs.push((name, rewritten, applied_count));
            }
        }
    }

    // 4. Commit updated `Arc<Interns>` universes for committed cross-crate rewrites, then install
    //    the verified `Func`s.
    if !committed_universes.is_empty() {
        let shared: BTreeMap<usize, Arc<Interns>> = committed_universes
            .into_iter()
            .filter_map(|uk| Some((uk, Arc::new(pending_interns.remove(&uk)?))))
            .collect();
        for item in items.values_mut() {
            let Some(uk) = item
                .jir
                .interns()
                .map(|interns| std::ptr::from_ref(interns) as usize)
            else {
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
        let call_op = if is_invoke {
            let RTerm::Invoke { op, .. } = &mut block.term else {
                continue;
            };
            op.as_mut()
        } else {
            let Some(op) = block.plain_ops.get_mut(rewrite.op) else {
                continue;
            };
            op
        };
        let OpKind::Call {
            callee,
            function,
            args,
            ..
        } = &mut call_op.kind
        else {
            continue;
        };
        *callee = Callee::Direct {
            item: rewrite.item,
            link_name: rewrite.link_name,
        };
        *function = None;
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
    cha: &'a ChaIndex,
    def_use: DefUse,
    forwarded: BTreeMap<u32, ValueId>,
}

impl<'a, S> PlanCx<'a, S> {
    fn new(
        func: &'a Func,
        caller_interns: &'a Interns,
        funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        items: &'a BTreeMap<JsName, LinkItem>,
        vtables: &'a VtableIndex,
        cha: &'a ChaIndex,
    ) -> Self {
        // Every value's defining op, for the constant traces, plus the one incoming argument of
        // each single-predecessor block's parameters (an inlined body's entry takes that shape,
        // and the constant a caller passed flows through it).
        let def_use = DefUse::of(func);
        let incoming = Cfg::incoming_args(func);
        let mut forwarded: BTreeMap<u32, ValueId> = BTreeMap::new();
        for block in &func.blocks {
            let [args] = incoming[block.id.0 as usize].as_slice() else {
                continue;
            };
            for (position, param) in block.params.iter().enumerate() {
                if let Some(arg) = args.get(position) {
                    forwarded.insert(param.0, *arg);
                }
            }
        }
        Self {
            func,
            caller_interns,
            funcs,
            items,
            vtables,
            cha,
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
                v = *self.forwarded.get(&v.0)?;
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
                v = *self.forwarded.get(&v.0)?;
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
                    target: GlobalReference::Function { item, link_name },
                    offset: 0,
                }) => return Some((*item, *link_name)),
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
            && target.params.len() == args)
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
        let BodyKind::Vtable { entries, .. } = &vtable.jir.body.as_ref()?.kind else {
            return None;
        };
        let VtableEntry::Method(method) = entries.get(slot as usize)? else {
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
        let unique = self.cha.unique.get(&call_principal)?;
        let vtable = self.items.get(&unique.vtable_name)?;
        let BodyKind::Vtable { entries, .. } = &vtable.jir.body.as_ref()?.kind else {
            return None;
        };
        let VtableEntry::Method(method) = entries.get(slot as usize)? else {
            return None;
        };
        let target_str = vtable.jir.interns()?.str(method.link_name)?;
        let target_func = self.aligned_by_name(target_str, args.len())?;
        let target_param0 = *target_func.params.first()?;
        if target_func.values[target_param0].carrier != Carrier::Baseline {
            return None;
        }
        // When CHA runs post-repr, every forwarded argument and the return value must agree on
        // `Carrier::Baseline` with the concrete callee so we never cross a carrier boundary.
        for (&arg, &param) in args.iter().skip(1).zip(target_func.params.iter().skip(1)) {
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
        if callee_table.peeled(concrete_pt) != callee_table.peeled(unique.concrete) {
            return None;
        }
        let concrete_desc = callee_table.get(concrete_pt)?;
        if !concrete_desc.layout.sized || concrete_desc.layout.zst {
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
    cha: &ChaIndex,
) -> Vec<PlannedRewrite> {
    let cx = PlanCx::new(func, caller_interns, funcs, items, vtables, cha);
    let mut rewrites = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_index, op) in block.all_ops().enumerate() {
            let OpKind::Call {
                callee,
                function,
                args,
                track_caller: CallerLocation::None | CallerLocation::NotTracked,
                host: None,
                ..
            } = &op.kind
            else {
                continue;
            };
            let planned = match callee {
                Callee::Indirect { .. } => function.and_then(|f| {
                    cx.fn_target(f).and_then(|(item, link_name)| {
                        cx.aligned(link_name, args.len())?;
                        Some(PlannedRewrite {
                            block: block_id,
                            op: op_index,
                            item,
                            target_name: TargetName::Existing(link_name),
                            receiver: ReceiverRewrite::Keep,
                        })
                    })
                }),
                Callee::Virtual { slot, receiver } => cx
                    .virtual_target(args, *slot, *receiver)
                    .or_else(|| cx.cha_virtual_target(args, op.result, *slot, *receiver))
                    .map(|(item, target_name, receiver)| PlannedRewrite {
                        block: block_id,
                        op: op_index,
                        item,
                        target_name,
                        receiver,
                    }),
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
    use crate::jir::types::{IntFacts, IntRepr, JsFacts, LayoutFacts, TypeDescriptor, TypeMeta};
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
                bits: 32,
            },
            layout: LayoutFacts {
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: true,
                    bits: 32,
                    repr: IntRepr::Number,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: I32,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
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
            layout: LayoutFacts {
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: FN_PTR,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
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
                    target: GlobalReference::Function {
                        item: item(2),
                        link_name: g,
                    },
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
                callee: Callee::Indirect { signature: FN_PTR },
                function: Some(function),
                args: vec![p],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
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
        let mut item = LinkItem {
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
            jir: Default::default(),
        };
        item.jir.use_shared_interns(interns);
        item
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
                    callee: Callee::Direct { link_name, .. },
                    function: None,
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
                target: GlobalReference::Function {
                    item: item(2),
                    link_name: g,
                },
                offset: 0,
            }),
            FN_PTR,
            O,
        );
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: Callee::Indirect { signature: FN_PTR },
                function: Some(function),
                args: vec![p, q],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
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
                    rcgjs_interp::Value::int(0, 32, true),
                    rcgjs_interp::Value::int(7, 32, true),
                ]
            }),
            Box::new(|_| {
                vec![
                    rcgjs_interp::Value::int((-99_i32) as u32 as u128, 32, true),
                    rcgjs_interp::Value::int(123, 32, true),
                ]
            }),
        ];
        rcgjs_interp::compare_funcs_with_callees(
            &f_before,
            &f_after,
            &interns.types,
            &interns,
            &hooks,
            Some(&callees),
            Some(&callees),
            false,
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
            is_primitive_enum: false,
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
            layout: LayoutFacts {
                size: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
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
            meta: TypeMeta::default(),
            js: base_js(DYN_TRAIT),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_DYN_TRAIT,
            name: None,
            kind: TypeKind::Reference {
                pointee: DYN_TRAIT,
                mutable: false,
            },
            layout: LayoutFacts {
                size: Some(8),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: base_js(REF_DYN_TRAIT),
        });
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            layout: LayoutFacts {
                size: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    bits: 32,
                    repr: IntRepr::Number,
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
        let mut vt = link_item(name, ItemKind::Vtable, Arc::new(vt_interns));
        vt.jir.body = Some(Body {
            item: item(30),
            kind: BodyKind::Vtable {
                concrete,
                trait_ref: Some(TRAIT_DEF),
                entries: vec![
                    VtableEntry::Drop(None),
                    VtableEntry::Size(4),
                    VtableEntry::Align(4),
                    VtableEntry::Method(DirectItemRef {
                        item: method_item,
                        link_name: method_str,
                    }),
                ],
            },
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: I32,
                abi: AbiSignature::default(),
            },
        });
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
                callee: Callee::Virtual {
                    slot: 3,
                    receiver: DYN_TRAIT,
                },
                function: None,
                args: vec![fat],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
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
                        callee: Callee::Direct { link_name, .. },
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
                callee: Callee::Virtual {
                    slot: 3,
                    receiver: DYN_TRAIT,
                },
                function: None,
                args: vec![fat],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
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
            caller_item.linkage.exported = export_caller;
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
                callee: Callee::Direct { link_name, .. },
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
}
