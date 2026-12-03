//! Coinductive no-op heap drop-glue pruning.
//!
//! Empties provably no-op `DropGlue(String)`, `DropGlue(Vec<T, Global>)`,
//! `DropGlue(RawVec<T, Global>)`, and coinductively pure composite/recursive `DropGlue` JIR `Func`
//! bodies (plus rewrites `OpKind::Drop` sites targeting them across all `funcs` to
//! `DropGlue::None`) right before post-repr `o_group_with_mode`, so `prune_invoke`, `witness`,
//! `inline`, `partial_escape`, and `dce` eliminate dead `try/catch` unwind landing pads and AST
//! teardown automatically.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::jir::repr::{OpKind, RBlock, RBlockId, RTerm, ValueId};
use rcgjs_object::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, Callee, ConstTree, DropGlue, StandardOperation, UnaryOp,
};
use rcgjs_object::jir::types::TypeKind;

use crate::analysis::heap::HeapPlan;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::Func;
use crate::jir::Interns;
use crate::opt::cfg::{Cfg, DefUse};

/// Runs no-op heap drop-glue pruning and dead pure drop-loop pruning over `funcs` in place,
/// returning the names of modified items.
pub fn run(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
    heap: &HeapPlan,
) -> BTreeSet<JsName> {
    let pruner = DropPruner::new(table, heap);
    let mut modified = BTreeSet::new();
    let noop_funcs = if pruner.enabled() {
        let direct_noop = pruner.clear_direct_noops(funcs, &mut modified);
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
}

impl<'a> DropPruner<'a> {
    fn new(table: &'a BTreeMap<JsName, LinkItem>, heap: &HeapPlan) -> Self {
        Self {
            table,
            nstr: heap.native_string_enabled,
            nvec: heap.native_vec_enabled && !heap.non_rc_raw_alloc_reachable,
            typed_dealloc_noop: heap.typed_heap_enabled && !heap.non_rc_raw_alloc_reachable,
            typed_dealloc_raw_noop: heap.typed_heap_enabled && !heap.raw_alloc_reachable,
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
        if !self.nvec || item.linkage.exported || item.kind != rcgjs_object::object::ItemKind::Fn {
            return false;
        }
        let Some(body) = item.jir.body.as_ref() else {
            return false;
        };
        if !matches!(body.semantic, BodySemantic::Ordinary) {
            return false;
        }
        let Some(interns) = item.jir.interns() else {
            return false;
        };
        if !interns.types.is_zst(body.signature.result) {
            return false;
        }
        let dp = item.debug_path.as_str();
        let name = item.name.as_str();
        let is_drop_method = dp.ends_with("::drop") || name.contains("_drop$h");
        let is_known_container = dp.contains("alloc::vec::")
            || dp.contains("alloc::raw_vec::")
            || name.starts_with("alloc$vec$")
            || name.starts_with("alloc$raw_vec$");
        is_drop_method && is_known_container
    }

    /// Pass 1: empty directly known no-op String / POD-Vec `DropGlue`s and strip
    /// rustc-elaborated `.buf` / `String` `OpKind::Drop`s across all `funcs`.
    fn clear_direct_noops(
        &self,
        funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
        modified: &mut BTreeSet<JsName>,
    ) -> BTreeSet<JsName> {
        let mut direct_noop: BTreeSet<JsName> = BTreeSet::new();
        for (name, res) in funcs.iter_mut() {
            let Ok(func) = res else { continue };
            let item = self.table.get(name);
            let is_noop_str = self.nstr && crate::analysis::heap::is_string_drop_glue(item);
            let is_noop_vec = self.nvec
                && crate::analysis::heap::is_noop_global_vec_drop_glue(item, self.nstr, self.nvec);
            if is_noop_str || is_noop_vec {
                let pre = func.clone();
                clear_to_empty_return(func);
                if verify_mutated_func(func, item.and_then(|i| i.jir.interns())) {
                    modified.insert(name.clone());
                    direct_noop.insert(name.clone());
                } else {
                    *func = pre;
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
                        glue: DropGlue::Direct { .. },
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
                                && crate::analysis::heap::drop_targets_noop_native_vec(
                                    func,
                                    &interns.types,
                                    interns,
                                    root,
                                    path,
                                    self.nstr,
                                    self.nvec,
                                ));
                        if noop {
                            to_clear.push((bi, oi));
                        }
                    }
                }
            }
            if !to_clear.is_empty() {
                let pre = func.clone();
                for (bi, oi) in to_clear {
                    if let Some(op) = func.blocks[bi].op_mut(oi) {
                        if let OpKind::Drop { glue, .. } = &mut op.kind {
                            *glue = DropGlue::None;
                        }
                    }
                }
                if verify_mutated_func(func, Some(interns)) {
                    modified.insert(name.clone());
                } else {
                    *func = pre;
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
    fn solve_coinductive_noops(
        &self,
        funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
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
                    let pre = func.clone();
                    clear_to_empty_return(func);
                    if verify_mutated_func(func, interns) {
                        modified.insert(name.clone());
                        noop_funcs.insert(name.clone());
                    } else {
                        *func = pre;
                    }
                } else {
                    noop_funcs.insert(name.clone());
                }
            }
        }
        noop_funcs
    }

    fn candidate_drop_glues(
        &self,
        funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    ) -> BTreeSet<JsName> {
        funcs
            .iter()
            .filter_map(|(name, res)| {
                if res.is_err() {
                    return None;
                }
                let item = self.table.get(name)?;
                let is_dg = matches!(
                    item.jir.body.as_ref().map(|b| b.semantic),
                    Some(BodySemantic::DropGlue(_))
                );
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
    fn analyze_candidate(
        &self,
        name: &JsName,
        func: &Func,
        funcs: &BTreeMap<JsName, Result<Func, Decline>>,
        direct_noop: &BTreeSet<JsName>,
        cand_dg: &BTreeSet<JsName>,
    ) -> Option<Vec<JsName>> {
        let item = &self.table[name];
        let interns = item.jir.interns()?;
        let drop_ty_opt = match item.jir.body.as_ref().map(|b| b.semantic) {
            Some(BodySemantic::DropGlue(drop_ty)) => Some(drop_ty),
            Some(BodySemantic::Ordinary) if self.is_stdlib_container_drop_impl(item) => None,
            _ => return None,
        };

        // Only allow CFG loops inside DropGlues / Drop::drop impls of known bounded standard
        // containers (`Vec<T, Global>`, `[T]`, `[T; N]`, `vec::into_iter::{IntoIter, DropGuard}`,
        // `RawVec`).
        if has_cfg_cycle(func) {
            let known_bounded = match drop_ty_opt {
                Some(drop_ty) => {
                    let peeled = interns.types.peeled(drop_ty);
                    crate::analysis::heap::is_direct_global_vec_ty(&interns.types, drop_ty)
                        || matches!(
                            interns.types.get(peeled).map(|d| &d.kind),
                            Some(TypeKind::Slice(_) | TypeKind::Array { .. })
                        )
                        || item.debug_path.contains("vec::into_iter::IntoIter")
                        || item.debug_path.contains("vec::into_iter::DropGuard")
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
                    | RTerm::Goto(_, _)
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
    fn is_pure_acyclic_helper(
        &self,
        target: &'a str,
        funcs: &BTreeMap<JsName, Result<Func, Decline>>,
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
            if let Some(BodySemantic::Standard(op)) = item.jir.body.as_ref().map(|b| b.semantic) {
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
            if func.blocks.len() > 12 || has_cfg_cycle(func) {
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
                        | RTerm::Goto(_, _)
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
            | OpKind::Convert { .. }
            | OpKind::Unary { .. } => true,
            OpKind::Binary { op, .. } => !matches!(op, BinaryOp::Div | BinaryOp::Rem),
            OpKind::Intrinsic { name, .. } => interns.str(*name).is_some_and(is_pure_intrinsic),
            OpKind::Drop { glue, .. } => match glue {
                DropGlue::None => true,
                DropGlue::Direct { link_name, .. } => interns
                    .str(*link_name)
                    .is_some_and(|s| on_direct(DirectTarget::Drop(s))),
                DropGlue::Dynamic => false,
            },
            OpKind::Call {
                callee,
                semantic,
                host,
                ..
            } => {
                if host.is_some() {
                    return false;
                }
                if let CallSemantic::Standard(op) = *semantic {
                    if self.is_pure_std_op(op) {
                        return true;
                    }
                }
                match callee {
                    Callee::Nop => true,
                    Callee::Runtime {
                        member,
                        sysroot: true,
                    } => interns.str(*member).is_some_and(is_pure_runtime_member),
                    Callee::Direct { link_name, .. } => interns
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
    fn rewrite_noop_drop_sites(
        &self,
        funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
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
                        glue: DropGlue::Direct { link_name, .. },
                        ..
                    } = &op.kind
                    {
                        if interns
                            .str(*link_name)
                            .is_some_and(|s| noop_funcs.contains(s))
                        {
                            to_clear.push((bi, oi));
                        }
                    }
                }
            }
            if !to_clear.is_empty() {
                let pre = func.clone();
                for (bi, oi) in to_clear {
                    if let Some(op) = func.blocks[bi].op_mut(oi) {
                        if let OpKind::Drop { glue, .. } = &mut op.kind {
                            *glue = DropGlue::None;
                        }
                    }
                }
                if verify_mutated_func(func, Some(interns)) {
                    modified.insert(name.clone());
                } else {
                    *func = pre;
                }
            }
        }
    }

    /// Pass 4: prunes dead, pure, provably-terminating Copy/no-op-drop loops across all functions
    /// (e.g. inlined `drop_in_place::<[T]>` / `Vec<T>::drop` loops whose element drops became
    /// `DropGlue::None`, leaving `for(;;){if(r===X)break;else r=r+1>>>0}`).
    fn prune_dead_drop_loops(
        &self,
        funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
        noop_funcs: &BTreeSet<JsName>,
        modified: &mut BTreeSet<JsName>,
    ) {
        for (name, res) in funcs.iter_mut() {
            let Ok(func) = res else { continue };
            if !has_cfg_cycle(func) {
                continue;
            }
            let Some(interns) = self.table.get(name).and_then(|i| i.jir.interns()) else {
                continue;
            };
            let pre = func.clone();
            if self.prune_dead_drop_loops_in_func(func, interns, noop_funcs) {
                let mut witnesses = Vec::new();
                crate::opt::dce::run_with(
                    func,
                    &interns.types,
                    &crate::opt::dce::Options::default(),
                    &mut witnesses,
                );
                let verified = verify_mutated_func(func, Some(interns));
                let witnesses_ok = !crate::opt::witness::enabled()
                    || witnesses.is_empty()
                    || crate::opt::witness::check_all_with_interns(
                        &witnesses,
                        func,
                        &interns.types,
                        Some(interns),
                        None,
                    )
                    .is_ok();
                if verified && witnesses_ok {
                    modified.insert(name.clone());
                } else {
                    *func = pre;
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
            func.blocks[header].term = RTerm::Goto(exit_target, exit_args);
            if header != RBlockId(0) && !func.blocks[header].params.is_empty() {
                func.blocks[header].params.clear();
                clear_incoming_args_to(func, header);
            }
            compact_dead_blocks_and_values(func);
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
            if !matches!(block.term, RTerm::Goto(_, _) | RTerm::Switch { .. }) {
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
            | OpKind::Convert { .. }
            | OpKind::Unary { .. } => true,
            OpKind::Binary { op, .. } => !matches!(op, BinaryOp::Div | BinaryOp::Rem),
            OpKind::Intrinsic { name, .. } => interns.str(*name).is_some_and(is_pure_intrinsic),
            OpKind::Drop { glue, .. } => match glue {
                DropGlue::None => true,
                DropGlue::Direct { link_name, .. } => interns
                    .str(*link_name)
                    .is_some_and(|s| noop_funcs.contains(s)),
                DropGlue::Dynamic => false,
            },
            OpKind::Call {
                callee,
                semantic,
                host,
                ..
            } => {
                if host.is_some() {
                    return false;
                }
                if let CallSemantic::Standard(op) = *semantic {
                    if self.is_pure_std_op(op) {
                        return true;
                    }
                }
                match callee {
                    Callee::Nop => true,
                    Callee::Runtime {
                        member,
                        sysroot: true,
                    } => interns.str(*member).is_some_and(is_pure_runtime_member),
                    Callee::Direct { link_name, .. } => interns
                        .str(*link_name)
                        .is_some_and(|s| noop_funcs.contains(s)),
                    _ => false,
                }
            }
            _ => false,
        }
    }
}

#[allow(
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
            step_values.insert(peel_copy_move(func, def_use, next_val));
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
            let has_exit_edge =
                cases.iter().any(|(_, t, _)| *t == exit_target) || default.0 == exit_target;
            if !has_exit_edge {
                continue;
            }
            // Shape A: Switch directly on `iv` (or `iv_next`) with a representable constant case
            // exiting to `exit_target` (or `default` exiting with fewer than 2^bits loop cases).
            let peeled_scrut = peel_copy_move(func, def_use, *scrut);
            if *scrut_ty == iv_ty && (peeled_scrut == iv || single_step_val == Some(peeled_scrut)) {
                let max_val: u128 = if bits == 64 {
                    u128::from(u64::MAX)
                } else {
                    (1u128 << bits) - 1
                };
                let direct_case_exits = cases
                    .iter()
                    .any(|&(val, t, _)| t == exit_target && val <= max_val);
                let default_exits = default.0 == exit_target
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
                .find(|&&(val, _, _)| val == 0)
                .map_or(default.0, |&(_, t, _)| t);
            let true_target = cases
                .iter()
                .find(|&&(val, _, _)| val == 1)
                .map_or(default.0, |&(_, t, _)| t);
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
            let pl = peel_copy_move(func, def_use, *l);
            let pr = peel_copy_move(func, def_use, *r);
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

fn peel_copy_move(func: &Func, def_use: &DefUse, mut v: ValueId) -> ValueId {
    for _ in 0..16 {
        match def_use.def_kind(func, v) {
            Some(OpKind::Copy(inner) | OpKind::Move(inner)) => v = *inner,
            _ => break,
        }
    }
    v
}

fn const_unit_step(func: &Func, def_use: &DefUse, v: ValueId, bits: u32) -> Option<i8> {
    let v = peel_copy_move(func, def_use, v);
    let Some(OpKind::Const(ConstTree::Scalar { bits: raw, .. })) = def_use.def_kind(func, v) else {
        return None;
    };
    let mask = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    let masked = *raw & mask;
    if masked == 1 {
        Some(1)
    } else if bits >= 2 && masked == mask {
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
    let val = peel_copy_move(func, def_use, val);
    let kind = def_use.def_kind(func, val)?;
    match kind {
        OpKind::Binary {
            op: BinaryOp::Add,
            l,
            r,
            ..
        } => {
            if peel_copy_move(func, def_use, *l) == iv {
                const_unit_step(func, def_use, *r, bits)
            } else if peel_copy_move(func, def_use, *r) == iv {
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
            if peel_copy_move(func, def_use, *l) == iv {
                const_unit_step(func, def_use, *r, bits).map(|s| -s)
            } else {
                None
            }
        }
        OpKind::Field {
            base,
            variant: None,
            field: 0,
        } => match def_use.def_kind(func, peel_copy_move(func, def_use, *base))? {
            OpKind::Binary {
                op: BinaryOp::AddWithOverflow,
                l,
                r,
                ..
            } => {
                if peel_copy_move(func, def_use, *l) == iv {
                    const_unit_step(func, def_use, *r, bits)
                } else if peel_copy_move(func, def_use, *r) == iv {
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
                if peel_copy_move(func, def_use, *l) == iv {
                    const_unit_step(func, def_use, *r, bits).map(|s| -s)
                } else {
                    None
                }
            }
            _ => None,
        },
        OpKind::Intrinsic { name, args, .. } if args.len() == 2 => match interns.str(*name)? {
            "wrapping_add" | "unchecked_add" => {
                if peel_copy_move(func, def_use, args[0]) == iv {
                    const_unit_step(func, def_use, args[1], bits)
                } else if peel_copy_move(func, def_use, args[1]) == iv {
                    const_unit_step(func, def_use, args[0], bits)
                } else {
                    None
                }
            }
            "wrapping_sub" | "unchecked_sub" => {
                if peel_copy_move(func, def_use, args[0]) == iv {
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
            let succs = &cfg.doms.succs[n.0 as usize];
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
    for &succ in &cfg.doms.succs[header.0 as usize] {
        if succ == header {
            return true;
        }
        if succ != test_block && loop_blocks.contains(&succ) && seen.insert(succ) {
            stack.push(succ);
        }
    }
    while let Some(cur) = stack.pop() {
        for &succ in &cfg.doms.succs[cur.0 as usize] {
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
        match &mut block.term {
            RTerm::Goto(t, args) if *t == target => args.clear(),
            RTerm::Switch { cases, default, .. } => {
                for (_, t, args) in cases {
                    if *t == target {
                        args.clear();
                    }
                }
                if default.0 == target {
                    default.1.clear();
                }
            }
            RTerm::Invoke { normal, unwind, .. } => {
                if normal.0 == target {
                    normal.1.clear();
                }
                if unwind.0 == target {
                    unwind.1.clear();
                }
            }
            _ => {}
        }
    }
}

fn compact_dead_blocks_and_values(func: &mut Func) {
    let n_blocks = func.blocks.len();
    if n_blocks == 0 {
        return;
    }
    let mut seen = vec![false; n_blocks];
    seen[0] = true;
    let mut stack = vec![RBlockId(0)];
    while let Some(b) = stack.pop() {
        func.blocks[b].term.for_each_succ(|succ| {
            let idx = succ.0 as usize;
            if idx < n_blocks && !seen[idx] {
                seen[idx] = true;
                stack.push(succ);
            }
        });
    }
    if seen.iter().any(|&r| !r) {
        let mut remap: Vec<Option<RBlockId>> = vec![None; n_blocks];
        let mut next = 0u32;
        for (idx, &reached) in seen.iter().enumerate() {
            if reached {
                remap[idx] = Some(RBlockId(next));
                next += 1;
            }
        }
        let mut kept = Vec::with_capacity(next as usize);
        for (idx, mut block) in std::mem::take(&mut func.blocks).into_iter().enumerate() {
            if !seen[idx] {
                continue;
            }
            block.id = remap[idx].expect("kept block has new id");
            block.term.targets_mut(|target| {
                *target = remap[target.0 as usize].expect("reachable successor is kept");
            });
            kept.push(block);
        }
        func.blocks = kept.into();
    }

    let mut dead: BTreeSet<ValueId> = (0..func.values.len() as u32).map(ValueId).collect();
    for block in &func.blocks {
        for param in &block.params {
            dead.remove(param);
        }
        for op in block.all_ops() {
            if let Some(res) = op.result {
                dead.remove(&res);
            }
        }
    }
    crate::lower::ssa::compact_values(func, &dead);
}

fn clear_to_empty_return(func: &mut Func) {
    func.blocks = empty_blocks(func);
    func.cells.clear();
    compact_dead_blocks_and_values(func);
}

fn verify_mutated_func(func: &Func, interns: Option<&Interns>) -> bool {
    let Some(interns) = interns else {
        return true;
    };
    func.verify_carriers_with_interns(interns, crate::opt::pipeline::observed_carriers(func))
        .is_ok()
}

fn empty_blocks(func: &Func) -> IndexVec<RBlockId, RBlock> {
    IndexVec::from(vec![RBlock {
        id: RBlockId(0),
        params: func
            .blocks
            .first()
            .map(|b| b.params.clone())
            .unwrap_or_default(),
        plain_ops: Vec::new(),
        term: RTerm::Return(None),
    }])
}

fn has_cfg_cycle(func: &Func) -> bool {
    let n = func.blocks.len();
    if n == 0 {
        return false;
    }
    let mut color = vec![0u8; n];
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    color[0] = 1;
    while let Some((b, edge_idx)) = stack.last_mut() {
        let bi = *b;
        let succs: Vec<usize> = func.blocks[RBlockId(bi as u32)]
            .term
            .successors()
            .into_iter()
            .map(|id| id.0 as usize)
            .filter(|&s| s < n)
            .collect();
        if *edge_idx < succs.len() {
            let next = succs[*edge_idx];
            *edge_idx += 1;
            if color[next] == 1 {
                return true;
            }
            if color[next] == 0 {
                color[next] = 1;
                stack.push((next, 0));
            }
        } else {
            color[bi] = 2;
            stack.pop();
        }
    }
    false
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
    use crate::jir::repr::{FuncBuilder, Root};
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature, TypeId};
    use crate::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts, LayoutFacts, TypeDescriptor,
        TypeMeta,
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
            is_primitive_enum: false,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        };
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            layout: LayoutFacts {
                sized: true,
                size: Some(4),
                align: Some(4),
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
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts {
                sized: true,
                size: Some(1),
                align: Some(1),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: base_js(BOOL),
        });
        interns.intern_type(TypeDescriptor {
            id: CHECKED_U32,
            name: None,
            kind: TypeKind::Tuple(vec![U32, BOOL]),
            layout: LayoutFacts {
                sized: true,
                size: Some(8),
                align: Some(4),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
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

    fn test_pruner<'a>(table: &'a BTreeMap<JsName, LinkItem>, heap: &HeapPlan) -> DropPruner<'a> {
        DropPruner::new(table, heap)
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
            b.terminate(entry, RTerm::Goto(header, vec![zero]));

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
                    cases: vec![(0, body, Vec::new())],
                    default: (exit, Vec::new()),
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
            b.terminate(body, RTerm::Goto(header, vec![next]));
            b.terminate(exit, RTerm::Return(Some(ret)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops));
            func.verify(&interns.types).expect("post verify");
            assert!(!has_cfg_cycle(&func), "dead eq/add loop must be pruned");
        }

        // 2. Countdown loop using direct Switch on `n` (case 0 => exit) + `wrapping_sub(n, 1)`.
        {
            let mut b = make_builder(2, 1);
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let init = b.param(U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(header, vec![init]));

            let n = b.block_param(header, U32, NO_ORIGIN);
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: n,
                    scrut_ty: U32,
                    cases: vec![(0, exit, Vec::new())],
                    default: (body, Vec::new()),
                },
            );
            let one = b.op(body, u32_const(1), U32, NO_ORIGIN);
            let dec = b.op(
                body,
                OpKind::Intrinsic {
                    name: rcgjs_object::jir::interns::StrId(0),
                    types: vec![U32],
                    fallback: None,
                    args: vec![n, one],
                    track_caller: CallerLocation::None,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(body, RTerm::Goto(header, vec![dec]));
            b.terminate(exit, RTerm::Return(Some(init)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops));
            func.verify(&interns.types).expect("post verify");
            assert!(!has_cfg_cycle(&func), "dead countdown loop must be pruned");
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
            b.terminate(entry, RTerm::Goto(outer_h, vec![z0]));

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
                    cases: vec![(0, exit, Vec::new())],
                    default: (inner_h, vec![z0]),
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
                    cases: vec![(1, outer_latch, Vec::new())],
                    default: (inner_body, Vec::new()),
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
            b.terminate(inner_body, RTerm::Goto(inner_h, vec![j_next]));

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
            b.terminate(outer_latch, RTerm::Goto(outer_h, vec![i_next]));
            b.terminate(exit, RTerm::Return(Some(n)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops));
            func.verify(&interns.types).expect("post verify");
            assert!(
                !has_cfg_cycle(&func),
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
            b.terminate(entry, RTerm::Goto(header, vec![z]));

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
                    cases: vec![(0, exit, Vec::new())],
                    default: (body, Vec::new()),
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
            b.terminate(body, RTerm::Goto(header, vec![next]));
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
            b.terminate(entry, RTerm::Goto(header, vec![z]));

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
                    cases: vec![(1, exit, Vec::new())],
                    default: (body, Vec::new()),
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
            b.terminate(body, RTerm::Goto(header, vec![next]));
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
            b.terminate(entry, RTerm::Goto(header, vec![z]));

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
                    cases: vec![(1, exit, Vec::new())],
                    default: (body, Vec::new()),
                },
            );
            b.effect(
                body,
                OpKind::Call {
                    callee: Callee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 999,
                            },
                            instantiation: 0,
                        },
                        link_name: rcgjs_object::jir::interns::StrId(0),
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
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
            b.terminate(body, RTerm::Goto(header, vec![next]));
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
            b.terminate(entry, RTerm::Goto(header, vec![z]));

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
                    cases: vec![(1, exit, vec![r])],
                    default: (body, Vec::new()),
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
            b.terminate(body, RTerm::Goto(header, vec![next]));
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
        b.terminate(entry, RTerm::Goto(header, vec![zero]));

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
                cases: vec![(1, exit, Vec::new())],
                default: (body, Vec::new()),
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
        b.terminate(body, RTerm::Goto(header, vec![next]));
        b.terminate(exit, RTerm::Return(Some(limit)));

        let before = b.finish();
        before.verify(&interns.types).expect("pre verify");
        let mut after = before.clone();
        assert!(
            pruner.prune_dead_drop_loops_in_func(&mut after, &interns, &noops),
            "dead pure drop loop should be pruned"
        );
        after.verify(&interns.types).expect("post verify");

        let hook = |_: &rcgjs_object::jir::semantic::DirectItemRef, _: Vec<rcgjs_interp::Value>| {
            Err(rcgjs_interp::Trap::Hook("unexpected".to_owned()))
        };
        let hooks = rcgjs_interp::Hooks::new(&hook);
        let cases: Vec<rcgjs_interp::InputCase> = vec![
            Box::new(|_| vec![rcgjs_interp::Value::int(0, 32, false)]),
            Box::new(|_| vec![rcgjs_interp::Value::int(1, 32, false)]),
            Box::new(|_| vec![rcgjs_interp::Value::int(7, 32, false)]),
        ];
        rcgjs_interp::compare_funcs(&before, &after, &interns.types, &interns, &hooks, &cases)
            .expect("dead drop loop pruning must preserve observable JIR-R semantics");
    }
}
