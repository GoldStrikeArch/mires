//! Coinductive no-op heap drop-glue pruning.
//!
//! Empties provably no-op `DropGlue(String)`, `DropGlue(Vec<T, Global>)`,
//! `DropGlue(RawVec<T, Global>)`, and coinductively pure composite/recursive `DropGlue` JIR `Func`
//! bodies (plus rewrites `OpKind::Drop` sites targeting them across all `funcs` to
//! `DropGlue::None`) right before post-repr `o_group_with_mode`, so `prune_invoke`, `witness`,
//! `inline`, `partial_escape`, and `dce` eliminate dead `try/catch` unwind landing pads and AST
//! teardown automatically.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jir_ssa::repr::{
    BlockTarget, OpKind, RBlock, RBlockId, RCallee, RTerm, ThrowingOpMut, ValueId,
};
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, ConstTree, DropGlue, DropGlueLoop, StandardOperation,
    UnaryOp,
};
use mires_object::jir::types::TypeKind;

use crate::analysis::heap::HeapPlan;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{Func, PassResult, VerifiedFunc};
use crate::jir::Interns;
use crate::opt::cfg::{mask_bits, Cfg, DefUse};

/// Runs no-op heap drop-glue pruning and dead pure drop-loop pruning over `funcs` in place,
/// returning the names of modified items.
pub fn run<S>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    heap: &HeapPlan,
) -> BTreeSet<JsName> {
    run_with_extra_noops(table, funcs, heap, &BTreeSet::new())
}

/// Like [`run`], also seeding `extra_noop_drops` (e.g. `rcfree` / `cell_form` no-op drop glues
/// committed by `plan::rc_cell`) into the coinductive no-op fixpoint.
pub fn run_with_extra_noops<S>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    heap: &HeapPlan,
    extra_noop_drops: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    run_with_extra_noops_and_rcfree(table, funcs, heap, extra_noop_drops, &BTreeSet::new())
}

/// Like [`run_with_extra_noops`], also consulting `committed_rcfree` (`Rc`/`Arc` types lowered to
/// GC-managed `rcfree`) so `Vec<Rc<T>>` and structs containing `Rc<T>` drop glues and `OpKind::Drop`
/// sites prune cleanly.
pub fn run_with_extra_noops_and_rcfree<S>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    heap: &HeapPlan,
    extra_noop_drops: &BTreeSet<JsName>,
    committed_rcfree: &BTreeSet<mires_object::jir::TypeId>,
) -> BTreeSet<JsName> {
    let pruner = DropPruner::new(table, heap, committed_rcfree);
    let mut modified = BTreeSet::new();
    let noop_funcs = if pruner.enabled() || !extra_noop_drops.is_empty() {
        let mut direct_noop = pruner.clear_direct_noops(funcs, &mut modified);
        for name in extra_noop_drops {
            if let Some(Ok(func)) = funcs.get_mut(name) {
                let interns = table.get(name).and_then(|i| i.jir.interns());
                if let Some((verified, ())) = verify_mutated_func(func, interns, |candidate| {
                    clear_to_empty_return(candidate);
                    Some(())
                }) {
                    *func = verified;
                    modified.insert(name.clone());
                }
            }
            direct_noop.insert(name.clone());
        }
        let noop_funcs = pruner.solve_coinductive_noops(funcs, direct_noop, &mut modified);
        if !noop_funcs.is_empty() {
            pruner.rewrite_noop_drop_sites(funcs, &noop_funcs, &mut modified);
        }
        noop_funcs
    } else {
        BTreeSet::new()
    };
    pruner.prune_dead_drop_loops(funcs, &noop_funcs, &mut modified);
    modified
}

/// A direct link-name target encountered while checking an op for drop-glue purity.
enum DirectTarget<'a> {
    Drop(&'a str),
    Call(&'a str),
}

/// Encapsulates heap-plan flags and item metadata for coinductive no-op drop-glue elimination.
struct DropPruner<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    nstr: bool,
    nvec: bool,
    typed_dealloc_noop: bool,
    typed_dealloc_raw_noop: bool,
    committed_rcfree: &'a BTreeSet<mires_object::jir::TypeId>,
}

impl<'a> DropPruner<'a> {
    fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        heap: &HeapPlan,
        committed_rcfree: &'a BTreeSet<mires_object::jir::TypeId>,
    ) -> Self {
        Self {
            table,
            nstr: heap.native_string_enabled,
            nvec: heap.native_vec_enabled && !heap.non_rc_raw_alloc_reachable,
            typed_dealloc_noop: heap.typed_heap_enabled && !heap.non_rc_raw_alloc_reachable,
            typed_dealloc_raw_noop: heap.typed_heap_enabled && !heap.raw_alloc_reachable,
            committed_rcfree,
        }
    }

    fn enabled(&self) -> bool {
        self.nstr || self.nvec || self.typed_dealloc_noop
    }

    fn is_pure_std_op(&self, op: StandardOperation) -> bool {
        match op {
            StandardOperation::TypedDealloc => self.typed_dealloc_noop,
            StandardOperation::TypedDeallocRaw => self.typed_dealloc_raw_noop,
            StandardOperation::NativeVecAsPtr
            | StandardOperation::NativeVecAsMutPtr
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::NativeVecAsMutSlice
            | StandardOperation::NativeVecCapacity
            | StandardOperation::VecAsSlice
            | StandardOperation::VecLen
            | StandardOperation::StringAsStr
            | StandardOperation::NativeStrAsStr
            | StandardOperation::NativeStrLen => true,
            _ => false,
        }
    }

    fn is_stdlib_container_drop_impl(&self, item: &LinkItem) -> bool {
        if !self.nvec
            || item.linkage.is_exported()
            || item.kind != mires_object::object::ItemKind::Fn
        {
            return false;
        }
        if item.jir.semantic() != Some(BodySemantic::StdContainerDrop) {
            return false;
        }
        let Some(sig) = item.jir.fn_signature() else {
            return false;
        };
        let Some(interns) = item.jir.interns() else {
            return false;
        };
        interns.types.is_zst(sig.result)
    }

    /// Pass 1: empty directly known no-op String / POD-Vec `DropGlue`s and strip
    /// rustc-elaborated `.buf` / `String` `OpKind::Drop`s across all `funcs`.
    fn clear_direct_noops<S>(
        &self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        modified: &mut BTreeSet<JsName>,
    ) -> BTreeSet<JsName> {
        let mut direct_noop: BTreeSet<JsName> = BTreeSet::new();
        for (name, res) in funcs.iter_mut() {
            let Ok(func) = res else { continue };
            let item = self.table.get(name);
            let is_noop_str = self.nstr && crate::analysis::heap::is_string_drop_glue(item);
            let is_noop_vec = self.nvec
                && crate::analysis::heap::is_noop_global_vec_drop_glue_with_rcfree(
                    item,
                    self.nstr,
                    self.nvec,
                    self.committed_rcfree,
                );
            if is_noop_str || is_noop_vec {
                if let Some((verified, ())) =
                    verify_mutated_func(func, item.and_then(|i| i.jir.interns()), |candidate| {
                        clear_to_empty_return(candidate);
                        Some(())
                    })
                {
                    *func = verified;
                    modified.insert(name.clone());
                    direct_noop.insert(name.clone());
                }
                continue;
            }
            let Some(interns) = item.and_then(|i| i.jir.interns()) else {
                continue;
            };
            let mut to_clear: Vec<(RBlockId, usize)> = Vec::new();
            for (bi, block) in func.blocks.iter_enumerated() {
                for (oi, op) in block.all_ops().enumerate() {
                    if let OpKind::Drop {
                        root,
                        path,
                        glue: DropGlue::Direct(_),
                    } = &op.kind
                    {
                        let noop = (self.nstr
                            && crate::analysis::heap::drop_targets_native_string(
                                func,
                                &interns.types,
                                root,
                                path,
                            ))
                            || (self.nvec
                                && crate::analysis::heap::drop_targets_noop_native_vec_with_rcfree(
                                    func,
                                    &interns.types,
                                    interns,
                                    root,
                                    path,
                                    self.nstr,
                                    self.nvec,
                                    self.committed_rcfree,
                                ));
                        if noop {
                            to_clear.push((bi, oi));
                        }
                    }
                }
            }
            if !to_clear.is_empty() {
                if let Some((verified, ())) =
                    verify_mutated_func(func, Some(interns), |candidate| {
                        for (bi, oi) in to_clear {
                            if let Some(mut op) = candidate.blocks[bi].op_mut(oi) {
                                if let Some(ThrowingOpMut::Drop { glue, .. }) = op.as_throwing_mut()
                                {
                                    *glue = DropGlue::None;
                                }
                            }
                        }
                        Some(())
                    })
                {
                    *func = verified;
                    modified.insert(name.clone());
                }
            }
            if func.blocks.len() == 1
                && func.blocks[RBlockId(0)].op_count() == 0
                && matches!(func.blocks[RBlockId(0)].term, RTerm::Return(None))
            {
                direct_noop.insert(name.clone());
            }
        }
        direct_noop
    }

    /// Pass 2: coinductive greatest-fixpoint over all `DropGlue`s (and stdlib `Vec`/`IntoIter`/
    /// `DropGuard`/`RawVec` `Drop::drop` impls under `nvec`) in `funcs`.
    ///
    /// Every candidate starts optimistically no-op unless it contains an impure op, an
    /// unknown/impure call or invoke, a non-standard CFG loop (guards against inlined user
    /// `fn drop() { loop {} }`), a dynamic drop, or transitively calls/drops a live candidate.
    fn solve_coinductive_noops<S>(
        &self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        direct_noop: BTreeSet<JsName>,
        modified: &mut BTreeSet<JsName>,
    ) -> BTreeSet<JsName> {
        let cand_dg = self.candidate_drop_glues(funcs);
        let mut live: BTreeSet<JsName> = BTreeSet::new();
        let mut rev_deps: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();

        for name in &cand_dg {
            if direct_noop.contains(name) {
                continue;
            }
            let Ok(func) = &funcs[name] else { continue };
            match self.analyze_candidate(name, func, funcs, &direct_noop, &cand_dg) {
                None => {
                    live.insert(name.clone());
                }
                Some(deps) => {
                    for dep in deps {
                        rev_deps.entry(dep).or_default().push(name.clone());
                    }
                }
            }
        }

        let mut queue: VecDeque<JsName> = live.iter().cloned().collect();
        while let Some(cur) = queue.pop_front() {
            if let Some(callers) = rev_deps.get(&cur) {
                for caller in callers {
                    if live.insert(caller.clone()) {
                        queue.push_back(caller.clone());
                    }
                }
            }
        }

        let mut noop_funcs = direct_noop;
        for name in &cand_dg {
            if !live.contains(name) {
                let interns = self.table.get(name).and_then(|i| i.jir.interns());
                if let Some(Ok(func)) = funcs.get_mut(name) {
                    if let Some((verified, ())) = verify_mutated_func(func, interns, |candidate| {
                        clear_to_empty_return(candidate);
                        Some(())
                    }) {
                        *func = verified;
                        modified.insert(name.clone());
                        noop_funcs.insert(name.clone());
                    }
                } else {
                    noop_funcs.insert(name.clone());
                }
            }
        }
        noop_funcs
    }

    fn candidate_drop_glues<S>(
        &self,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    ) -> BTreeSet<JsName> {
        funcs
            .iter()
            .filter_map(|(name, res)| {
                if res.is_err() {
                    return None;
                }
                let item = self.table.get(name)?;
                let is_dg = matches!(item.jir.semantic(), Some(BodySemantic::DropGlue { .. }));
                if !is_dg && !self.is_stdlib_container_drop_impl(item) {
                    return None;
                }
                item.jir.interns()?;
                Some(name.clone())
            })
            .collect()
    }

    /// Checks one drop-glue candidate for local purity; returns `Some(deps)` on candidate
    /// drop-glues it depends on, or `None` if it is unconditionally live.
    fn analyze_candidate<S>(
        &self,
        name: &JsName,
        func: &Func,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        direct_noop: &BTreeSet<JsName>,
        cand_dg: &BTreeSet<JsName>,
    ) -> Option<Vec<JsName>> {
        let item = &self.table[name];
        let interns = item.jir.interns()?;
        let drop_info = match item.jir.semantic() {
            Some(BodySemantic::DropGlue { ty, loop_bound }) => Some((ty, loop_bound)),
            Some(BodySemantic::StdContainerDrop) if self.is_stdlib_container_drop_impl(item) => {
                None
            }
            _ => return None,
        };

        // Only allow CFG loops inside DropGlues / Drop::drop impls of known bounded standard
        // containers (`Vec<T, Global>`, `[T]`, `[T; N]`, `vec::into_iter::{IntoIter, DropGuard}`,
        // `RawVec`).
        if Cfg::of(func).has_cycle() {
            let known_bounded = match drop_info {
                Some((drop_ty, loop_bound)) => {
                    loop_bound == DropGlueLoop::BoundedStd
                        || crate::analysis::heap::is_direct_global_vec_ty(&interns.types, drop_ty)
                        || (interns.types.peeled(drop_ty) == drop_ty
                            && matches!(
                                interns.types.get(drop_ty).map(|d| &d.kind),
                                Some(TypeKind::Slice(_) | TypeKind::Array { .. })
                            ))
                }
                None => true,
            };
            if !known_bounded {
                return None;
            }
        }

        let mut deps: Vec<JsName> = Vec::new();
        for b in &func.blocks {
            for op in b.all_ops() {
                let ok = self.is_pure_drop_op(&op.kind, interns, |target| match target {
                    DirectTarget::Drop(s) => {
                        if direct_noop.contains(s) {
                            true
                        } else if let Some(dep) = cand_dg.get(s) {
                            deps.push(dep.clone());
                            true
                        } else {
                            false
                        }
                    }
                    DirectTarget::Call(s) => {
                        if direct_noop.contains(s) {
                            true
                        } else if let Some(dep) = cand_dg.get(s) {
                            deps.push(dep.clone());
                            true
                        } else {
                            let mut visiting = BTreeSet::new();
                            self.is_pure_acyclic_helper(s, funcs, 6, &mut visiting)
                        }
                    }
                });
                if !ok {
                    return None;
                }
            }
            let term_ok = matches!(
                &b.term,
                RTerm::Return(None)
                    | RTerm::Goto(_)
                    | RTerm::Switch { .. }
                    | RTerm::Invoke { .. }
                    | RTerm::Unreachable
                    | RTerm::Throw(None)
            );
            if !term_ok {
                return None;
            }
        }
        Some(deps)
    }

    /// Checks whether a non-DropGlue direct callee in `funcs` is a small pure acyclic
    /// accessor/dealloc helper (e.g. `Vec::as_mut_ptr`, `RawVecInner::current_memory`).
    fn is_pure_acyclic_helper<S>(
        &self,
        target: &'a str,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        depth: u8,
        visiting: &mut BTreeSet<&'a str>,
    ) -> bool {
        if depth == 0 || !visiting.insert(target) {
            return false;
        }
        let result = (|| {
            let Some(item) = self.table.get(target) else {
                return false;
            };
            if let Some(BodySemantic::Standard(op)) = item.jir.semantic() {
                if self.is_pure_std_op(op) {
                    return true;
                }
            }
            let Some(Ok(func)) = funcs.get(target) else {
                return false;
            };
            let Some(interns) = item.jir.interns() else {
                return false;
            };
            if func.blocks.len() > 12 || Cfg::of(func).has_cycle() {
                return false;
            }
            for block in &func.blocks {
                for op in block.all_ops() {
                    let ok = self.is_pure_drop_op(&op.kind, interns, |direct| match direct {
                        DirectTarget::Drop(_) => false,
                        DirectTarget::Call(s) => {
                            self.is_pure_acyclic_helper(s, funcs, depth - 1, visiting)
                        }
                    });
                    if !ok {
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
                    return false;
                }
            }
            true
        })();
        visiting.remove(target);
        result
    }

    /// Shared op-purity check for both drop-glue candidates and their pure acyclic helpers.
    fn is_pure_drop_op(
        &self,
        kind: &OpKind,
        interns: &'a Interns,
        mut on_direct: impl FnMut(DirectTarget<'a>) -> bool,
    ) -> bool {
        match kind {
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
            OpKind::Intrinsic { name, .. } => interns.str(*name).is_some_and(is_pure_intrinsic),
            OpKind::Drop { glue, .. } => match glue {
                DropGlue::None => true,
                DropGlue::Direct(target) => interns
                    .str(target.link_name)
                    .is_some_and(|s| on_direct(DirectTarget::Drop(s))),
                DropGlue::Dynamic => false,
            },
            OpKind::Call {
                callee, semantic, ..
            } => {
                if semantic.is_host() {
                    return false;
                }
                if let CallSemantic::Standard(op) = semantic {
                    if self.is_pure_std_op(*op) {
                        return true;
                    }
                }
                match callee {
                    RCallee::Nop => true,
                    RCallee::Runtime {
                        member,
                        sysroot: true,
                    } => interns.str(*member).is_some_and(is_pure_runtime_member),
                    RCallee::Direct { link_name, .. } => interns
                        .str(*link_name)
                        .is_some_and(|s| on_direct(DirectTarget::Call(s))),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Pass 3: rewrite all `OpKind::Drop { glue: DropGlue::Direct(dg) }` targeting any proven
    /// no-op `DropGlue` across ALL functions to `DropGlue::None`, unblocking `prune_invoke`,
    /// `partial_escape::unbox_cells`, and `dce`.
    fn rewrite_noop_drop_sites<S>(
        &self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        noop_funcs: &BTreeSet<JsName>,
        modified: &mut BTreeSet<JsName>,
    ) {
        for (name, res) in funcs.iter_mut() {
            let Ok(func) = res else { continue };
            let Some(interns) = self.table.get(name).and_then(|i| i.jir.interns()) else {
                continue;
            };
            let mut to_clear: Vec<(RBlockId, usize)> = Vec::new();
            for (bi, block) in func.blocks.iter_enumerated() {
                for (oi, op) in block.all_ops().enumerate() {
                    if let OpKind::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    } = &op.kind
                    {
                        if interns
                            .str(target.link_name)
                            .is_some_and(|s| noop_funcs.contains(s))
                        {
                            to_clear.push((bi, oi));
                        }
                    }
                }
            }
            if !to_clear.is_empty() {
                if let Some((verified, ())) =
                    verify_mutated_func(func, Some(interns), |candidate| {
                        for (bi, oi) in to_clear {
                            if let Some(mut op) = candidate.blocks[bi].op_mut(oi) {
                                if let Some(ThrowingOpMut::Drop { glue, .. }) = op.as_throwing_mut()
                                {
                                    *glue = DropGlue::None;
                                }
                            }
                        }
                        Some(())
                    })
                {
                    *func = verified;
                    modified.insert(name.clone());
                }
            }
        }
    }

    /// Pass 4: prunes dead, pure, provably-terminating Copy/no-op-drop loops across all functions
    /// (e.g. inlined `drop_in_place::<[T]>` / `Vec<T>::drop` loops whose element drops became
    /// `DropGlue::None`, leaving `for(;;){if(r===X)break;else r=r+1>>>0}`).
    fn prune_dead_drop_loops<S>(
        &self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        noop_funcs: &BTreeSet<JsName>,
        modified: &mut BTreeSet<JsName>,
    ) {
        for (name, res) in funcs.iter_mut() {
            let Ok(func) = res else { continue };
            if !Cfg::of(func).has_cycle() {
                continue;
            }
            let Some(interns) = self.table.get(name).and_then(|i| i.jir.interns()) else {
                continue;
            };
            if let Some((verified, witnesses)) =
                verify_mutated_func(func, Some(interns), |candidate| {
                    if !self.prune_dead_drop_loops_in_func(candidate, interns, noop_funcs) {
                        return None;
                    }
                    let mut witnesses = Vec::new();
                    crate::opt::dce::run_with(
                        candidate,
                        &interns.types,
                        &crate::opt::dce::Options::default(),
                        &mut witnesses,
                    );
                    Some(witnesses)
                })
            {
                let witnesses_ok = !crate::opt::witness::enabled()
                    || witnesses.is_empty()
                    || crate::opt::witness::check_all_with_interns(
                        &witnesses,
                        &verified,
                        &interns.types,
                        Some(interns),
                        None,
                    )
                    .is_ok();
                if witnesses_ok {
                    *func = verified;
                    modified.insert(name.clone());
                }
            }
        }
    }

    fn prune_dead_drop_loops_in_func(
        &self,
        func: &mut Func,
        interns: &Interns,
        noop_funcs: &BTreeSet<JsName>,
    ) -> bool {
        let mut any_changed = false;
        while let Some((header, exit_target, exit_args)) =
            self.find_prunable_dead_loop(func, interns, noop_funcs)
        {
            func.blocks[header].plain_ops.clear();
            func.blocks[header].term = RTerm::Goto(BlockTarget::new(exit_target, exit_args));
            if header != RBlockId(0) && !func.blocks[header].params.is_empty() {
                func.blocks[header].params.clear();
                clear_incoming_args_to(func, header);
            }
            let _ = crate::opt::dce::jump_thread::remove_unreachable_blocks(
                func,
                &crate::opt::dce::CfgCache::new(),
            );
            crate::opt::dce::cleanup::compact_values(func);
            any_changed = true;
        }
        any_changed
    }

    fn find_prunable_dead_loop(
        &self,
        func: &Func,
        interns: &Interns,
        noop_funcs: &BTreeSet<JsName>,
    ) -> Option<(RBlockId, RBlockId, Vec<ValueId>)> {
        let cfg = Cfg::of(func);
        let def_use = DefUse::of(func);
        let mut headers: Vec<RBlockId> = Vec::new();
        for &b in &cfg.doms.rpo {
            let has_backedge = cfg
                .reachable_preds(b)
                .any(|pred| cfg.doms.dominates(b, pred));
            if has_backedge {
                headers.push(b);
            }
        }
        for header in headers {
            if let Some((exit_target, exit_args)) =
                self.check_dead_loop(func, interns, noop_funcs, &cfg, &def_use, header)
            {
                return Some((header, exit_target, exit_args));
            }
        }
        None
    }

    fn check_dead_loop(
        &self,
        func: &Func,
        interns: &Interns,
        noop_funcs: &BTreeSet<JsName>,
        cfg: &Cfg,
        def_use: &DefUse,
        header: RBlockId,
    ) -> Option<(RBlockId, Vec<ValueId>)> {
        let loop_blocks = cfg.natural_loop(header);
        if !loop_blocks.contains(&header) {
            return None;
        }

        // 1. Reducibility: every block in `L \ {header}` may only be entered from inside `L`.
        for &b in &loop_blocks {
            if b != header && cfg.reachable_preds(b).any(|p| !loop_blocks.contains(&p)) {
                return None;
            }
        }

        // 2. No nested cycles inside `L \ {header}` (innermost dead loops peel first).
        if has_cycle_in_subset(cfg, &loop_blocks, header) {
            return None;
        }

        // 3. Collect all backedges into `header` from inside `L`.
        let mut backedges: Vec<(RBlockId, &[ValueId])> = Vec::new();
        for &b in &loop_blocks {
            for (target, args) in func.blocks[b].term.edges() {
                if target == header {
                    backedges.push((b, args));
                }
            }
        }
        if backedges.is_empty() {
            return None;
        }

        // 4. Every op in `L` must be strictly side-effect-free & non-trapping, and every
        //    terminator in `L` must be `Goto` or `Switch` with one unique exit `(E, exit_args)`.
        let mut unique_exit: Option<(RBlockId, Vec<ValueId>)> = None;
        let mut defs_in_loop: BTreeSet<ValueId> = BTreeSet::new();
        for &b in &loop_blocks {
            let block = &func.blocks[b];
            for (pos, &p) in block.params.iter().enumerate() {
                let entry_invariant = b == RBlockId(0)
                    && backedges
                        .iter()
                        .all(|(_, args)| args.get(pos).copied() == Some(p));
                if !entry_invariant {
                    defs_in_loop.insert(p);
                }
            }
            for op in &block.plain_ops {
                if !self.is_pure_loop_op(&op.kind, interns, noop_funcs) {
                    return None;
                }
                if let Some(res) = op.result {
                    defs_in_loop.insert(res);
                }
            }
            if !matches!(block.term, RTerm::Goto(_) | RTerm::Switch { .. }) {
                return None;
            }
            for (target, args) in block.term.edges() {
                if !loop_blocks.contains(&target) {
                    match &unique_exit {
                        None => unique_exit = Some((target, args.to_vec())),
                        Some((et, ea)) if *et == target && ea.as_slice() == args => {}
                        Some(_) => return None,
                    }
                }
            }
        }
        let (exit_target, exit_args) = unique_exit?;

        // 5. Exit args and all blocks outside `L` must not reference any value defined inside `L`.
        if exit_args.iter().any(|v| defs_in_loop.contains(v)) {
            return None;
        }
        for &b in &cfg.doms.rpo {
            if loop_blocks.contains(&b) {
                continue;
            }
            let mut escapes = false;
            func.blocks[b].for_each_use(|v| {
                if defs_in_loop.contains(&v) {
                    escapes = true;
                }
            });
            if escapes {
                return None;
            }
        }

        // 6. Prove termination via a unit-step modular integer induction variable on `header`.
        if !prove_unit_step_termination(
            func,
            interns,
            cfg,
            def_use,
            header,
            &loop_blocks,
            &backedges,
            &defs_in_loop,
            exit_target,
        ) {
            return None;
        }

        Some((exit_target, exit_args))
    }

    /// Strict purity predicate for operations inside an arbitrary function's dead loop body
    /// (forbids all memory/cell writes, asserts, div/rem, live drops, and non-noop calls).
    fn is_pure_loop_op(
        &self,
        kind: &OpKind,
        interns: &Interns,
        noop_funcs: &BTreeSet<JsName>,
    ) -> bool {
        match kind {
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Const(_)
            | OpKind::Discriminant(_)
            | OpKind::Field { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::CellLoad(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Cast { .. }
            | OpKind::Unary { .. } => true,
            OpKind::Binary { op, .. } => !matches!(op, BinaryOp::Div | BinaryOp::Rem),
            OpKind::Intrinsic { name, .. } => interns.str(*name).is_some_and(is_pure_intrinsic),
            OpKind::Drop { glue, .. } => match glue {
                DropGlue::None => true,
                DropGlue::Direct(target) => interns
                    .str(target.link_name)
                    .is_some_and(|s| noop_funcs.contains(s)),
                DropGlue::Dynamic => false,
            },
            OpKind::Call {
                callee, semantic, ..
            } => {
                if semantic.is_host() {
                    return false;
                }
                if let CallSemantic::Standard(op) = semantic {
                    if self.is_pure_std_op(*op) {
                        return true;
                    }
                }
                match callee {
                    RCallee::Nop => true,
                    RCallee::Runtime {
                        member,
                        sysroot: true,
                    } => interns.str(*member).is_some_and(is_pure_runtime_member),
                    RCallee::Direct { link_name, .. } => interns
                        .str(*link_name)
                        .is_some_and(|s| noop_funcs.contains(s)),
                    _ => false,
                }
            }
            _ => false,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "termination proof queries precomputed CFG, def-use, loop set, and backedges"
)]
fn prove_unit_step_termination(
    func: &Func,
    interns: &Interns,
    cfg: &Cfg,
    def_use: &DefUse,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    backedges: &[(RBlockId, &[ValueId])],
    defs_in_loop: &BTreeSet<ValueId>,
    exit_target: RBlockId,
) -> bool {
    let table = &interns.types;
    for (param_pos, &iv) in func.blocks[header].params.iter().enumerate() {
        let iv_ty = func.values[iv].ty;
        let Some((_, bits)) = table.int_info(iv_ty) else {
            continue;
        };
        if bits == 0 || bits > 64 {
            continue;
        }
        // Every backedge into `header` must advance `iv` by the exact same unit step (+1 or -1).
        let mut common_step: Option<i8> = None;
        let mut step_values: BTreeSet<ValueId> = BTreeSet::new();
        let mut all_unit = true;
        for &(_, args) in backedges {
            let Some(&next_val) = args.get(param_pos) else {
                all_unit = false;
                break;
            };
            let Some(step) = extract_unit_step(func, interns, def_use, next_val, iv, bits) else {
                all_unit = false;
                break;
            };
            if let Some(prev) = common_step {
                if prev != step {
                    all_unit = false;
                    break;
                }
            } else {
                common_step = Some(step);
            }
            step_values.insert(def_use.peel_copy_move(func, next_val));
        }
        let Some(step) = common_step.filter(|_| all_unit) else {
            continue;
        };
        // Find a Switch block inside `L` that executes on EVERY iteration and proves termination
        // against `iv` (or `iv_next` for single-step bottom-tested loops).
        let single_step_val = (step_values.len() == 1).then(|| *step_values.iter().next().unwrap());
        for &test_block in loop_blocks {
            if can_loop_bypass(cfg, loop_blocks, header, test_block) {
                continue;
            }
            let RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } = &func.blocks[test_block].term
            else {
                continue;
            };
            let has_exit_edge = cases.iter().any(|case| case.target.block == exit_target)
                || default.block == exit_target;
            if !has_exit_edge {
                continue;
            }
            // Shape A: Switch directly on `iv` (or `iv_next`) with a representable constant case
            // exiting to `exit_target` (or `default` exiting with fewer than 2^bits loop cases).
            let peeled_scrut = def_use.peel_copy_move(func, *scrut);
            if *scrut_ty == iv_ty && (peeled_scrut == iv || single_step_val == Some(peeled_scrut)) {
                let max_val: u128 = if bits == 64 {
                    u128::from(u64::MAX)
                } else {
                    (1u128 << bits) - 1
                };
                let direct_case_exits = cases
                    .iter()
                    .any(|case| case.target.block == exit_target && case.value <= max_val);
                let default_exits = default.block == exit_target
                    && (bits >= 16 || (cases.len() as u128) < (1u128 << bits));
                if direct_case_exits || default_exits {
                    return true;
                }
            }

            // Shape B: Switch on a `Bool` comparison between `iv` (or `iv_next`) and a
            // loop-invariant integer `limit` of the same type `iv_ty`.
            if !matches!(
                table.get(table.peeled(*scrut_ty)).map(|d| &d.kind),
                Some(TypeKind::Bool)
            ) {
                continue;
            }
            let false_target = cases
                .iter()
                .find(|case| case.value == 0)
                .map_or(default.block, |case| case.target.block);
            let true_target = cases
                .iter()
                .find(|case| case.value == 1)
                .map_or(default.block, |case| case.target.block);
            let false_exits = false_target == exit_target;
            let true_exits = true_target == exit_target;
            let mut exit_on_true = match (true_exits, false_exits) {
                (true, false) => true,
                (false, true) => false,
                _ => continue,
            };

            let mut cond = *scrut;
            for _ in 0..16 {
                match def_use.def_kind(func, cond) {
                    Some(OpKind::Copy(inner) | OpKind::Move(inner)) => cond = *inner,
                    Some(OpKind::Unary {
                        op: UnaryOp::Not,
                        v,
                        ..
                    }) => {
                        cond = *v;
                        exit_on_true = !exit_on_true;
                    }
                    _ => break,
                }
            }
            let Some(OpKind::Binary {
                op: cmp_op,
                l,
                r,
                ty,
            }) = def_use.def_kind(func, cond)
            else {
                continue;
            };
            if *ty != iv_ty {
                continue;
            }
            let pl = def_use.peel_copy_move(func, *l);
            let pr = def_use.peel_copy_move(func, *r);
            let is_iv = |v: ValueId| v == iv || single_step_val == Some(v);
            let is_invariant = |v: ValueId| {
                !defs_in_loop.contains(&v)
                    || matches!(def_use.def_kind(func, v), Some(OpKind::Const(_)))
            };
            let normalized_op = if is_iv(pl) && is_invariant(pr) {
                *cmp_op
            } else if is_iv(pr) && is_invariant(pl) {
                flip_cmp(*cmp_op)
            } else {
                continue;
            };
            let exit_op = if exit_on_true {
                normalized_op
            } else {
                negate_cmp(normalized_op)
            };
            let terminates = match (exit_op, step) {
                // `gcd(1, 2^bits) == 1`: modular ±1 step visits every value in Z/2^bits Z, so it
                // always hits `limit` (`Eq`), always leaves `limit` in <= 1 step (`Ne`), always
                // hits `MAX >= limit` for `+1` (`Ge`), and always hits `MIN <= limit` for `-1` (`Le`).
                (BinaryOp::Eq | BinaryOp::Ne, 1 | -1) => true,
                (BinaryOp::Ge, 1) => true,
                (BinaryOp::Le, -1) => true,
                _ => false,
            };
            if terminates {
                return true;
            }
        }
    }
    false
}

fn flip_cmp(op: BinaryOp) -> BinaryOp {
    match op {
        BinaryOp::Lt => BinaryOp::Gt,
        BinaryOp::Le => BinaryOp::Ge,
        BinaryOp::Gt => BinaryOp::Lt,
        BinaryOp::Ge => BinaryOp::Le,
        other => other,
    }
}

fn negate_cmp(op: BinaryOp) -> BinaryOp {
    match op {
        BinaryOp::Eq => BinaryOp::Ne,
        BinaryOp::Ne => BinaryOp::Eq,
        BinaryOp::Lt => BinaryOp::Ge,
        BinaryOp::Le => BinaryOp::Gt,
        BinaryOp::Gt => BinaryOp::Le,
        BinaryOp::Ge => BinaryOp::Lt,
        other => other,
    }
}

fn const_unit_step(func: &Func, def_use: &DefUse, v: ValueId, bits: u32) -> Option<i8> {
    let v = def_use.peel_copy_move(func, v);
    let Some(OpKind::Const(ConstTree::Scalar { bits: raw, .. })) = def_use.def_kind(func, v) else {
        return None;
    };
    let all_ones = mask_bits(u128::MAX, bits);
    let masked = mask_bits(*raw, bits);
    if masked == 1 {
        Some(1)
    } else if bits >= 2 && masked == all_ones {
        Some(-1)
    } else {
        None
    }
}

/// Checks whether `val` computes `iv + 1` (`Some(1)`) or `iv - 1` (`Some(-1)`) in `bits`-bit
/// modular arithmetic.
fn extract_unit_step(
    func: &Func,
    interns: &Interns,
    def_use: &DefUse,
    val: ValueId,
    iv: ValueId,
    bits: u32,
) -> Option<i8> {
    let val = def_use.peel_copy_move(func, val);
    let kind = def_use.def_kind(func, val)?;
    match kind {
        OpKind::Binary {
            op: BinaryOp::Add,
            l,
            r,
            ..
        } => {
            if def_use.peel_copy_move(func, *l) == iv {
                const_unit_step(func, def_use, *r, bits)
            } else if def_use.peel_copy_move(func, *r) == iv {
                const_unit_step(func, def_use, *l, bits)
            } else {
                None
            }
        }
        OpKind::Binary {
            op: BinaryOp::Sub,
            l,
            r,
            ..
        } => {
            if def_use.peel_copy_move(func, *l) == iv {
                const_unit_step(func, def_use, *r, bits).map(|s| -s)
            } else {
                None
            }
        }
        OpKind::Field {
            base,
            variant: None,
            field: 0,
        } => match def_use.def_kind(func, def_use.peel_copy_move(func, *base))? {
            OpKind::Binary {
                op: BinaryOp::AddWithOverflow,
                l,
                r,
                ..
            } => {
                if def_use.peel_copy_move(func, *l) == iv {
                    const_unit_step(func, def_use, *r, bits)
                } else if def_use.peel_copy_move(func, *r) == iv {
                    const_unit_step(func, def_use, *l, bits)
                } else {
                    None
                }
            }
            OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l,
                r,
                ..
            } => {
                if def_use.peel_copy_move(func, *l) == iv {
                    const_unit_step(func, def_use, *r, bits).map(|s| -s)
                } else {
                    None
                }
            }
            _ => None,
        },
        OpKind::Intrinsic { name, args, .. } if args.len() == 2 => match interns.str(*name)? {
            "wrapping_add" | "unchecked_add" => {
                if def_use.peel_copy_move(func, args[0]) == iv {
                    const_unit_step(func, def_use, args[1], bits)
                } else if def_use.peel_copy_move(func, args[1]) == iv {
                    const_unit_step(func, def_use, args[0], bits)
                } else {
                    None
                }
            }
            "wrapping_sub" | "unchecked_sub" => {
                if def_use.peel_copy_move(func, args[0]) == iv {
                    const_unit_step(func, def_use, args[1], bits).map(|s| -s)
                } else {
                    None
                }
            }
            _ => None,
        },
        _ => None,
    }
}

/// Returns `true` if `loop_blocks \ {header}` contains any directed cycle.
fn has_cycle_in_subset(cfg: &Cfg, loop_blocks: &BTreeSet<RBlockId>, header: RBlockId) -> bool {
    let mut color: BTreeMap<RBlockId, u8> = BTreeMap::new();
    for &start in loop_blocks {
        if start == header || color.get(&start).copied().unwrap_or(0) != 0 {
            continue;
        }
        let mut stack: Vec<(RBlockId, usize)> = vec![(start, 0)];
        color.insert(start, 1);
        while let Some((node, edge_idx)) = stack.last_mut() {
            let n = *node;
            let succs = &cfg.doms.succs[n];
            if *edge_idx < succs.len() {
                let next = succs[*edge_idx];
                *edge_idx += 1;
                if next == header || !loop_blocks.contains(&next) {
                    continue;
                }
                match color.get(&next).copied().unwrap_or(0) {
                    1 => return true,
                    0 => {
                        color.insert(next, 1);
                        stack.push((next, 0));
                    }
                    _ => {}
                }
            } else {
                color.insert(n, 2);
                stack.pop();
            }
        }
    }
    false
}

/// Returns `true` if there is a directed path inside `loop_blocks` from `header` back to `header`
/// that does NOT visit `test_block`.
fn can_loop_bypass(
    cfg: &Cfg,
    loop_blocks: &BTreeSet<RBlockId>,
    header: RBlockId,
    test_block: RBlockId,
) -> bool {
    if test_block == header {
        return false;
    }
    let mut seen: BTreeSet<RBlockId> = BTreeSet::new();
    let mut stack: Vec<RBlockId> = Vec::new();
    for &succ in &cfg.doms.succs[header] {
        if succ == header {
            return true;
        }
        if succ != test_block && loop_blocks.contains(&succ) && seen.insert(succ) {
            stack.push(succ);
        }
    }
    while let Some(cur) = stack.pop() {
        for &succ in &cfg.doms.succs[cur] {
            if succ == header {
                return true;
            }
            if succ != test_block && loop_blocks.contains(&succ) && seen.insert(succ) {
                stack.push(succ);
            }
        }
    }
    false
}

fn clear_incoming_args_to(func: &mut Func, target: RBlockId) {
    for block in &mut func.blocks {
        block.term.for_each_target_mut(|edge| {
            if edge.block == target {
                edge.args.clear();
            }
        });
    }
}

fn clear_to_empty_return(func: &mut Func) {
    func.blocks = empty_blocks(func);
    func.cells.clear();
    crate::opt::dce::cleanup::compact_values(func);
}

fn verify_mutated_func<S, T>(
    func: &VerifiedFunc<S>,
    interns: Option<&Interns>,
    mutate: impl FnOnce(&mut Func) -> Option<T>,
) -> Option<(VerifiedFunc<S>, T)> {
    let interns = interns?;
    func.clone()
        .try_pass_with_interns(
            interns,
            crate::opt::pipeline::observed_carriers,
            |candidate| match mutate(candidate) {
                Some(out) => PassResult::Changed(out),
                None => PassResult::Abort(()),
            },
            |_| (),
        )
        .ok()
}

fn empty_blocks(func: &Func) -> IndexVec<RBlockId, RBlock> {
    IndexVec::from(vec![RBlock {
        params: func
            .blocks
            .first()
            .map(|b| b.params.clone())
            .unwrap_or_default(),
        plain_ops: Vec::new(),
        term: RTerm::Return(None),
    }])
}

fn is_pure_runtime_member(m: &str) -> bool {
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
    )
}

fn is_pure_intrinsic(m: &str) -> bool {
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
            | "min_align_of_val"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{BlockTarget, FuncBuilder, Root, SwitchCase};
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature, TypeId};
    use crate::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, TypeDescriptor,
    };
    use crate::jir::CallerLocation;

    const NO_ORIGIN: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const CHECKED_U32: TypeId = TypeId(3);

    fn test_interns() -> Interns {
        let mut interns = Interns::new();
        interns.intern_str("wrapping_sub");
        let base_js = |id| JsFacts {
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
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                ..base_js(U32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: base_js(BOOL),
        });
        interns.intern_type(TypeDescriptor {
            id: CHECKED_U32,
            name: None,
            kind: TypeKind::Tuple(vec![U32, BOOL]),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                fields: vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: BOOL,
                        offset: 4,
                    },
                ],
                ..base_js(CHECKED_U32)
            },
        });
        interns
    }

    static EMPTY_RCFREE: BTreeSet<TypeId> = BTreeSet::new();

    fn test_pruner<'a>(table: &'a BTreeMap<JsName, LinkItem>, heap: &HeapPlan) -> DropPruner<'a> {
        DropPruner::new(table, heap, &EMPTY_RCFREE)
    }

    fn u32_const(v: u32) -> OpKind {
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(v),
            bytes: 4,
        })
    }

    fn make_builder(hash: u64, n_params: usize) -> FuncBuilder {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: n_params as u16,
                    ..AbiSignature::default()
                },
                arguments: vec![U32; n_params],
                result: U32,
            },
        )
    }

    #[test]
    fn prunes_dead_copy_drop_eq_add_loop_and_nested_loops() {
        let interns = test_interns();
        let empty_table = BTreeMap::new();
        let heap = HeapPlan::default();
        let pruner = test_pruner(&empty_table, &heap);
        let noops = BTreeSet::new();

        // 1. Classic `for(;;){ if (r === end) break; Drop(None); r = r + 1 >>> 0; }`
        {
            let mut b = make_builder(1, 2);
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let end = b.param(U32, NO_ORIGIN);
            let ret = b.param(U32, NO_ORIGIN);
            let elem_cell = b.cell(U32, true, NO_ORIGIN);
            b.effect(entry, OpKind::CellAlloc(elem_cell), NO_ORIGIN);
            let zero = b.op(entry, u32_const(0), U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));

            let r = b.block_param(header, U32, NO_ORIGIN);
            let eq = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: r,
                    r: end,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: eq,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, body)],
                    default: BlockTarget::bare(exit),
                },
            );

            b.effect(
                body,
                OpKind::Drop {
                    root: Root::Cell(elem_cell),
                    path: Vec::new(),
                    glue: DropGlue::None,
                },
                NO_ORIGIN,
            );
            let one = b.op(body, u32_const(1), U32, NO_ORIGIN);
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: r,
                    r: one,
                    ty: U32,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            b.terminate(exit, RTerm::Return(Some(ret)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops));
            func.verify(&interns.types).expect("post verify");
            assert!(
                !Cfg::of(&func).has_cycle(),
                "dead eq/add loop must be pruned"
            );
        }

        // 2. Countdown loop using direct Switch on `n` (case 0 => exit) + `wrapping_sub(n, 1)`.
        {
            let mut b = make_builder(2, 1);
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let init = b.param(U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![init])));

            let n = b.block_param(header, U32, NO_ORIGIN);
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: n,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let one = b.op(body, u32_const(1), U32, NO_ORIGIN);
            let dec = b.op(
                body,
                OpKind::Intrinsic {
                    name: mires_object::jir::interns::StrId(0),
                    types: vec![U32],
                    fallback: None,
                    args: vec![n, one],
                    track_caller: CallerLocation::None,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![dec])));
            b.terminate(exit, RTerm::Return(Some(init)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops));
            func.verify(&interns.types).expect("post verify");
            assert!(
                !Cfg::of(&func).has_cycle(),
                "dead countdown loop must be pruned"
            );
        }

        // 3. Nested dead drop loops (`outer` containing `inner` with `AddWithOverflow` + `<`) peel
        //    inner-to-outer completely.
        {
            let mut b = make_builder(3, 2);
            let entry = FuncBuilder::ENTRY;
            let outer_h = b.block();
            let inner_h = b.block();
            let inner_body = b.block();
            let outer_latch = b.block();
            let exit = b.block();
            let n = b.param(U32, NO_ORIGIN);
            let m = b.param(U32, NO_ORIGIN);
            let z0 = b.op(entry, u32_const(0), U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(outer_h, vec![z0])));

            let i = b.block_param(outer_h, U32, NO_ORIGIN);
            let outer_lt = b.op(
                outer_h,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: n,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                outer_h,
                RTerm::Switch {
                    scrut: outer_lt,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::new(inner_h, vec![z0]),
                },
            );

            let j = b.block_param(inner_h, U32, NO_ORIGIN);
            let inner_eq = b.op(
                inner_h,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: j,
                    r: m,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                inner_h,
                RTerm::Switch {
                    scrut: inner_eq,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, outer_latch)],
                    default: BlockTarget::bare(inner_body),
                },
            );
            let one_j = b.op(inner_body, u32_const(1), U32, NO_ORIGIN);
            let j_next = b.op(
                inner_body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: j,
                    r: one_j,
                    ty: U32,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(
                inner_body,
                RTerm::Goto(BlockTarget::new(inner_h, vec![j_next])),
            );

            let one_i = b.op(outer_latch, u32_const(1), U32, NO_ORIGIN);
            let pair = b.op(
                outer_latch,
                OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    l: i,
                    r: one_i,
                    ty: U32,
                },
                CHECKED_U32,
                NO_ORIGIN,
            );
            let i_next = b.op(
                outer_latch,
                OpKind::Field {
                    base: pair,
                    variant: None,
                    field: 0,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(
                outer_latch,
                RTerm::Goto(BlockTarget::new(outer_h, vec![i_next])),
            );
            b.terminate(exit, RTerm::Return(Some(n)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops));
            func.verify(&interns.types).expect("post verify");
            assert!(
                !Cfg::of(&func).has_cycle(),
                "nested dead drop loops must peel completely"
            );
        }
    }

    #[test]
    fn preserves_non_terminating_effectful_or_live_loops() {
        let interns = test_interns();
        let empty_table = BTreeMap::new();
        let heap = HeapPlan::default();
        let pruner = test_pruner(&empty_table, &heap);
        let noops = BTreeSet::new();

        // 1. Potentially infinite `while r <= limit { r = r + 1 }` (infinite when limit == u32::MAX)
        {
            let mut b = make_builder(10, 1);
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let limit = b.param(U32, NO_ORIGIN);
            let z = b.op(entry, u32_const(0), U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![z])));

            let r = b.block_param(header, U32, NO_ORIGIN);
            let le = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Le,
                    l: r,
                    r: limit,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: le,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let one = b.op(body, u32_const(1), U32, NO_ORIGIN);
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: r,
                    r: one,
                    ty: U32,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            b.terminate(exit, RTerm::Return(Some(limit)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(
                !pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops),
                "while r <= limit (+1) can infinite-loop at u32::MAX and must stay"
            );
        }

        // 2. Step +2 with `Eq` (can skip `limit` and loop forever)
        {
            let mut b = make_builder(11, 1);
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let limit = b.param(U32, NO_ORIGIN);
            let z = b.op(entry, u32_const(0), U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![z])));

            let r = b.block_param(header, U32, NO_ORIGIN);
            let eq = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: r,
                    r: limit,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: eq,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let two = b.op(body, u32_const(2), U32, NO_ORIGIN);
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: r,
                    r: two,
                    ty: U32,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            b.terminate(exit, RTerm::Return(Some(limit)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(
                !pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops),
                "step +2 with Eq can miss odd limit and must stay"
            );
        }

        // 3. Loop with live unknown Call side effect
        {
            let mut b = make_builder(12, 1);
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let limit = b.param(U32, NO_ORIGIN);
            let z = b.op(entry, u32_const(0), U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![z])));

            let r = b.block_param(header, U32, NO_ORIGIN);
            let eq = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: r,
                    r: limit,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: eq,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            b.effect(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 999,
                            },
                            instantiation: 0,
                        },
                        link_name: mires_object::jir::interns::StrId(0),
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            let one = b.op(body, u32_const(1), U32, NO_ORIGIN);
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: r,
                    r: one,
                    ty: U32,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            b.terminate(exit, RTerm::Return(Some(limit)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(
                !pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops),
                "effectful loop must stay"
            );
        }

        // 4. Loop whose induction variable escapes to Return
        {
            let mut b = make_builder(13, 1);
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let limit = b.param(U32, NO_ORIGIN);
            let z = b.op(entry, u32_const(0), U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![z])));

            let r = b.block_param(header, U32, NO_ORIGIN);
            let eq = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: r,
                    r: limit,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: eq,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::new(1, BlockTarget::new(exit, vec![r]))],
                    default: BlockTarget::bare(body),
                },
            );
            let one = b.op(body, u32_const(1), U32, NO_ORIGIN);
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: r,
                    r: one,
                    ty: U32,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            let out = b.block_param(exit, U32, NO_ORIGIN);
            b.terminate(exit, RTerm::Return(Some(out)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(
                !pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops),
                "loop whose value escapes via exit arg must stay"
            );
        }
    }

    #[test]
    fn translation_validation_dead_drop_loop_pruning_preserves_semantics() {
        let interns = test_interns();
        let table = BTreeMap::new();
        let heap = HeapPlan::default();
        let pruner = test_pruner(&table, &heap);
        let noops = BTreeSet::new();

        // Build a pure dead `while r != limit { Drop(None); r += 1; }` loop that Pass 4 prunes.
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 77,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![U32],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let limit = b.param(U32, NO_ORIGIN);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            U32,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));

        let r = b.block_param(header, U32, NO_ORIGIN);
        let eq = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: r,
                r: limit,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: eq,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            U32,
            NO_ORIGIN,
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: r,
                r: one,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
        b.terminate(exit, RTerm::Return(Some(limit)));

        let before = b.finish();
        before.verify(&interns.types).expect("pre verify");
        let mut after = before.clone();
        assert!(
            pruner.prune_dead_drop_loops_in_func(&mut after, &interns, &noops),
            "dead pure drop loop should be pruned"
        );
        after.verify(&interns.types).expect("post verify");

        let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
            Err(mires_interp::Trap::Hook("unexpected".to_owned()))
        };
        let hooks = mires_interp::Hooks::new(&hook);
        let cases: Vec<mires_interp::InputCase> = vec![
            Box::new(|_| {
                vec![mires_interp::Value::from_int(
                    0,
                    mires_interp::IntWidth::W32,
                    false,
                )]
            }),
            Box::new(|_| {
                vec![mires_interp::Value::from_int(
                    1,
                    mires_interp::IntWidth::W32,
                    false,
                )]
            }),
            Box::new(|_| {
                vec![mires_interp::Value::from_int(
                    7,
                    mires_interp::IntWidth::W32,
                    false,
                )]
            }),
        ];
        mires_interp::compare_funcs(&before, &after, &interns.types, &interns, &hooks, &cases)
            .expect("dead drop loop pruning must preserve observable JIR-R semantics");
    }

    #[test]
    fn canonical_std_container_drop_and_bounded_drop_glue_prune_without_symbol_substrings() {
        use mires_object::item::{AllocatorProvider, ItemKind, LinkJir, Linkage, OptimizationInfo};
        use mires_object::jir::origin::OriginTable;
        use mires_object::jir::semantic::{BasicBlock, Body, FnBody, Local, LocalRole, Terminator};
        use mires_object::object::ItemMap;

        const UNIT: TypeId = TypeId(99);
        let mut interns = test_interns();
        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: UNIT,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let path_id = interns.intern_str("opaque");
        let interns_arc = std::sync::Arc::new(interns.clone());

        let make_loop_func = |hash: u64| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 7,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32],
                    result: UNIT,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let exit = b.block();
            let cond = b.param(U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(header)));
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(header),
                },
            );
            b.terminate(exit, RTerm::Return(None));
            b.finish()
                .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(&interns)
                .expect("loop func verifies")
        };

        let make_item = |name: &str, hash: u64, semantic: BodySemantic| {
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: hash,
                },
                instantiation: 0,
            };
            let body = Body::Function(FnBody {
                item: item_id,
                semantic,
                signature: Signature {
                    arguments: vec![U32],
                    result: UNIT,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: UNIT,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }]),
            });
            LinkItem {
                name: JsName::new(name.to_owned()),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                // Deliberately opaque debug_path & crate_name: pruning must rely ONLY on
                // canonical BodySemantic tags, never symbol/path substrings.
                debug_path: "user::unrelated_name".to_owned(),
                crate_name: "app".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Unknown,
                jir: LinkJir::from_decoded(
                    crate::jir::summary::ItemSummary::synthetic_available(
                        JsName::from(name),
                        Some(item_id),
                    ),
                    body,
                    OriginTable::empty(path_id),
                    std::sync::Arc::clone(&interns_arc),
                ),
            }
        };

        let std_drop_name = JsName::new("fn_a".to_owned());
        let bounded_dg_name = JsName::new("fn_b".to_owned());
        let general_dg_name = JsName::new("fn_c".to_owned());

        let mut table = BTreeMap::new();
        table.insert(
            std_drop_name.clone(),
            make_item("fn_a", 1, BodySemantic::StdContainerDrop),
        );
        table.insert(
            bounded_dg_name.clone(),
            make_item(
                "fn_b",
                2,
                BodySemantic::DropGlue {
                    ty: U32,
                    loop_bound: DropGlueLoop::BoundedStd,
                },
            ),
        );
        table.insert(
            general_dg_name.clone(),
            make_item("fn_c", 3, BodySemantic::drop_glue(U32)),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(std_drop_name.clone(), Ok(make_loop_func(1)));
        funcs.insert(bounded_dg_name.clone(), Ok(make_loop_func(2)));
        funcs.insert(general_dg_name.clone(), Ok(make_loop_func(3)));

        let heap = HeapPlan {
            native_vec_enabled: true,
            non_rc_raw_alloc_reachable: false,
            ..HeapPlan::default()
        };
        let modified = run(&table, &mut funcs, &heap);
        assert!(
            modified.contains(&std_drop_name),
            "BodySemantic::StdContainerDrop must be pruned without path substrings"
        );
        assert!(
            modified.contains(&bounded_dg_name),
            "DropGlueLoop::BoundedStd must allow bounded cycle pruning without path substrings"
        );
        assert!(
            !modified.contains(&general_dg_name),
            "General DropGlue with a cycle must stay live"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs multi-function DropGlue helper graphs for cycle, depth, and block-limit checks"
    )]
    fn drop_glue_helper_analysis_rejects_cycles_depth_overflow_and_large_helpers() {
        use crate::item::{
            AllocatorProvider, ItemKind, ItemMap, LinkJir, Linkage, OptimizationInfo,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::semantic::{
            BasicBlock, Body, BodySemantic, DropGlueLoop, FnBody, Local, LocalRole, Terminator,
        };
        use mires_object::jir::OriginTable;

        let mut interns = test_interns();
        const UNIT: TypeId = TypeId(10);
        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: UNIT,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let path_id = interns.intern_str("helper_guards.rs");
        let s_dg_rec = interns.intern_str("dg_calls_rec");
        let s_rec_a = interns.intern_str("rec_a");
        let s_rec_b = interns.intern_str("rec_b");
        let s_dg_loop = interns.intern_str("dg_calls_loop");
        let s_loop_h = interns.intern_str("loop_helper");
        let s_dg_big = interns.intern_str("dg_calls_big");
        let s_big_h = interns.intern_str("big_helper");
        let s_host_sym = interns.intern_str("host_side_effect");
        let s_dg_deep = interns.intern_str("dg_calls_deep");
        let deep_names: Vec<_> = (0..=7)
            .map(|i| interns.intern_str(&format!("deep_{i}")))
            .collect();
        let interns_arc = std::sync::Arc::new(interns);

        let make_item = |name: &str, hash: u64, semantic: BodySemantic| {
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: hash,
                },
                instantiation: 0,
            };
            let body = Body::Function(FnBody {
                item: item_id,
                semantic,
                signature: Signature {
                    arguments: vec![U32],
                    result: UNIT,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: UNIT,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }]),
            });
            LinkItem {
                name: JsName::new(name.to_owned()),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: name.to_owned(),
                crate_name: "app".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Unknown,
                jir: LinkJir::from_decoded(
                    crate::jir::summary::ItemSummary::synthetic_available(
                        JsName::from(name),
                        Some(item_id),
                    ),
                    body,
                    OriginTable::empty(path_id),
                    std::sync::Arc::clone(&interns_arc),
                ),
            }
        };

        let make_call_func = |hash: u64, target_hash: u64, target_sym| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32],
                    result: UNIT,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let p = b.param(U32, NO_ORIGIN);
            b.effect(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 9,
                                local_hash: target_hash,
                            },
                            instantiation: 0,
                        },
                        link_name: target_sym,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            b.terminate(entry, RTerm::Return(None));
            b.finish()
                .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(&interns_arc)
                .expect("call func verifies")
        };

        // 1. Mutually recursive helpers (`rec_a <-> rec_b`) fail `!visiting.insert(target)`.
        // 2. Looping helper (`loop_helper`) fails `Cfg::of(func).has_cycle()`.
        // 3. Large (>12 blocks) helper calling a host effect (`big_helper`) fails `blocks.len() > 12`.
        // 4. Deep helper chain (>6 hops) ending in a host effect (`deep_0 -> ... -> deep_7`) fails `depth == 0`.
        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();

        let dg_sem = BodySemantic::DropGlue {
            ty: U32,
            loop_bound: DropGlueLoop::General,
        };
        let n_dg_rec = JsName::new("dg_calls_rec".to_owned());
        let n_rec_a = JsName::new("rec_a".to_owned());
        let n_rec_b = JsName::new("rec_b".to_owned());
        table.insert(n_dg_rec.clone(), make_item("dg_calls_rec", 1, dg_sem));
        table.insert(
            n_rec_a.clone(),
            make_item("rec_a", 2, BodySemantic::Ordinary),
        );
        table.insert(
            n_rec_b.clone(),
            make_item("rec_b", 3, BodySemantic::Ordinary),
        );
        funcs.insert(n_dg_rec.clone(), Ok(make_call_func(1, 2, s_rec_a)));
        funcs.insert(n_rec_a, Ok(make_call_func(2, 3, s_rec_b)));
        funcs.insert(n_rec_b, Ok(make_call_func(3, 2, s_rec_a)));

        let n_dg_loop = JsName::new("dg_calls_loop".to_owned());
        let n_loop_h = JsName::new("loop_helper".to_owned());
        table.insert(n_dg_loop.clone(), make_item("dg_calls_loop", 10, dg_sem));
        table.insert(
            n_loop_h.clone(),
            make_item("loop_helper", 11, BodySemantic::Ordinary),
        );
        funcs.insert(n_dg_loop.clone(), Ok(make_call_func(10, 11, s_loop_h)));
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 11,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32],
                    result: UNIT,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let h = b.block();
            let exit = b.block();
            let c = b.param(U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(h)));
            b.terminate(
                h,
                RTerm::Switch {
                    scrut: c,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(h),
                },
            );
            b.terminate(exit, RTerm::Return(None));
            funcs.insert(
                n_loop_h,
                Ok(b.finish()
                    .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(&interns_arc)
                    .expect("loop helper verifies")),
            );
        }

        let n_dg_big = JsName::new("dg_calls_big".to_owned());
        let n_big_h = JsName::new("big_helper".to_owned());
        table.insert(n_dg_big.clone(), make_item("dg_calls_big", 20, dg_sem));
        table.insert(
            n_big_h.clone(),
            make_item("big_helper", 21, BodySemantic::Ordinary),
        );
        funcs.insert(n_dg_big.clone(), Ok(make_call_func(20, 21, s_big_h)));
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 21,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32],
                    result: UNIT,
                },
            );
            let _p = b.param(U32, NO_ORIGIN);
            let mut prev = FuncBuilder::ENTRY;
            for _ in 0..13 {
                let next = b.block();
                b.terminate(prev, RTerm::Goto(BlockTarget::bare(next)));
                prev = next;
            }
            b.effect(
                prev,
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 999,
                        },
                        symbol: s_host_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            b.terminate(prev, RTerm::Return(None));
            funcs.insert(
                n_big_h,
                Ok(b.finish()
                    .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(&interns_arc)
                    .expect("big helper verifies")),
            );
        }

        let n_dg_deep = JsName::new("dg_calls_deep".to_owned());
        table.insert(n_dg_deep.clone(), make_item("dg_calls_deep", 30, dg_sem));
        funcs.insert(n_dg_deep.clone(), Ok(make_call_func(30, 31, deep_names[0])));
        for i in 0..=7 {
            let name_str = format!("deep_{i}");
            let jname = JsName::new(name_str.clone());
            table.insert(
                jname.clone(),
                make_item(&name_str, 31 + i as u64, BodySemantic::Ordinary),
            );
            if i < 7 {
                funcs.insert(
                    jname,
                    Ok(make_call_func(
                        31 + i as u64,
                        32 + i as u64,
                        deep_names[i + 1],
                    )),
                );
            } else {
                let mut b = FuncBuilder::new(
                    ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 31 + i as u64,
                        },
                        instantiation: 0,
                    },
                    Signature {
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                        arguments: vec![U32],
                        result: UNIT,
                    },
                );
                let _p = b.param(U32, NO_ORIGIN);
                b.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 9,
                                local_hash: 999,
                            },
                            symbol: s_host_sym,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::NotTracked,
                        semantic: CallSemantic::Ordinary,
                    },
                    NO_ORIGIN,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
                funcs.insert(
                    jname,
                    Ok(b.finish()
                        .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(&interns_arc)
                        .expect("leaf effect verifies")),
                );
            }
        }
        let _ = s_dg_rec;
        let _ = s_dg_loop;
        let _ = s_dg_big;
        let _ = s_dg_deep;

        let heap = HeapPlan::default();
        let modified = run(&table, &mut funcs, &heap);
        for kept in [&n_dg_rec, &n_dg_loop, &n_dg_big, &n_dg_deep] {
            assert!(
                !modified.contains(kept),
                "DropGlue `{kept}` calling unsafe/cyclic/deep helper must NOT be pruned"
            );
        }
    }

    #[test]
    fn dead_loop_pruner_rejects_host_call_even_with_nop_callee() {
        let mut interns = test_interns();
        let host_bytes = interns.intern_bytes(b"host_effect");
        let empty_table = BTreeMap::new();
        let heap = HeapPlan::default();
        let pruner = test_pruner(&empty_table, &heap);
        let noops = BTreeSet::new();

        // Even if `callee` is `RCallee::Nop` (which would otherwise pass the callee match),
        // `semantic.is_host()` MUST return `false` in `is_pure_loop_op`!
        let host_call_kind = OpKind::Call {
            callee: RCallee::Nop,
            args: Vec::new(),
            track_caller: CallerLocation::NotTracked,
            semantic: CallSemantic::Host(mires_object::jir::semantic::HostPayload::Extern(
                host_bytes,
            )),
        };
        assert!(
            !pruner.is_pure_loop_op(&host_call_kind, &interns, &noops),
            "host call must never be treated as a pure loop op"
        );

        // End-to-end dead counted loop containing that host call must NOT be pruned.
        let mut b = make_builder(77, 2);
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let end = b.param(U32, NO_ORIGIN);
        let ret = b.param(U32, NO_ORIGIN);
        let zero = b.op(entry, u32_const(0), U32, NO_ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));
        let r = b.block_param(header, U32, NO_ORIGIN);
        let eq = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: r,
                r: end,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: eq,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, body)],
                default: BlockTarget::bare(exit),
            },
        );
        b.effect(body, host_call_kind, NO_ORIGIN);
        let one = b.op(body, u32_const(1), U32, NO_ORIGIN);
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: r,
                r: one,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
        b.terminate(exit, RTerm::Return(Some(ret)));
        let mut func = b.finish();
        assert!(
            !pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops),
            "dead loop containing a host call must not be pruned"
        );
    }
}
