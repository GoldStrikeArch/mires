//! General SSA reactive scope inference and `react/compiler-runtime::c(K)` memoization.
//!
//! Operates on every live function carrying an unconditional `c(0)` placeholder anchor (emitted by
//! `#[component]` under SSA memoization mode) across arbitrary control flow (early returns,
//! `if`/`else`, `match`, loops, and `RTerm::Invoke` unwinding chains).
//!
//! For each non-loop basic block dominated by the `c(0)` anchor:
//! - Identifies memoizable scope outputs on both `plain_ops` and `RTerm::Invoke` calls
//!   (render-pure derived calls, `BoxRef` calls, `BoxNew` callbacks / Context provider values,
//!   and JSX element / flattened-component constructions).
//! - Pulls single-use pure producer ops (including single-use `stable` allocations like `ObjLit`,
//!   `ArrLit`, `Callback`, and static collections) across single-predecessor linear chains into
//!   the scope's miss branch so cache hits execute zero allocations.
//! - Uses field-precise `HostBox<Struct>` comparison (`BoxRefReadSummary::Fields`) when a `BoxRef`
//!   closure reads only a strict subset of struct fields (`DerivedStructState`, `ReducerDispatch`).
//! - Uses structural value-equality output retention on non-JSX derived collections/aggregates so
//!   downstream scopes hit in O(1) when recomputation yields an equal value (`DerivedValueEqual`).
//! - Commits every function transactionally via `try_rewrite_func` (structural SSA verification) and
//!   removes unused `c(0)` anchors when a component requires zero cache slots.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{CallSemantic, ConstTree, DropGlue, TypeId};
use mires_object::jir::types::{AdtKind, TypeKind, TypeTable};

use crate::analysis::heap::HeapPlan;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::OriginId;
use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Func, Op, OpKind, PreAbi, RBlockId, RCallee, RTerm, Root,
    ValueId, VerifiedFunc,
};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};
use crate::opt::tx::{try_rewrite_func, Evidence, TxOutcome};

use super::analysis::{
    eq_class_of, field_path_ty, is_raw_js_slot_storable, match_react_element_objlit,
    BoxRefReadSummary, C0Anchor, EqClass, FunctionReactAnalysis, ProgramReactFacts,
};
use super::common::{
    is_cacheable_result_ty, is_host_handle_like, is_jsx_element_creation_call,
    is_mut_ref_or_mut_ptr, resolve_closure_fn_name, SmallFieldPath,
};
use super::eq_synth::{
    emit_boxref_fields_check_from_slot, emit_branch_bool, emit_dep_check_from_slot,
    emit_raw_from_js, emit_raw_to_js, emit_read_typed, emit_ref_eq_dep_check_from_slot,
    emit_sentinel_val, emit_slot_get, emit_slot_set, emit_strict_eq, emit_structural_eq,
    ensure_synth_interns, push_empty_block, SynthIds,
};
use super::read_only::{is_effectively_noop_drop, is_read_only_gc_result};

const MAX_SCOPE_DEPS: usize = 24;
const MAX_TOTAL_SLOTS: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ScopeDep {
    /// Direct SSA value dependency (compared via `emit_dep_check_from_slot`).
    Value(ValueId),
    /// SSA value directly produced by a dominating `retain_if_equal` scope post-dominated by this
    /// consumer on every normal return path (compared via O(1) `StrictEq`).
    RetainedValue(ValueId),
    /// Load of a single-write stack cell dominating the scope.
    CellLoad(CellId),
    /// Field-precise `HostBox<Struct>` dependency for a `BoxRef` closure reading a strict subset
    /// of fields.
    BoxRefFields {
        box_handle: ValueId,
        struct_ty: TypeId,
        fields: Vec<SmallFieldPath>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScopeKind {
    /// Non-JSX derived computation (`rank`, `even_ids`, `describe`, `export_decode_prop`, etc.).
    Derived,
    /// `HostIntrinsic::BoxNew` allocation (`Callback::new` or Context provider box).
    BoxAlloc,
    /// JSX element, flattened component call, or JSX-producing `BoxRef`/list call.
    Jsx,
}

struct PlannedScope {
    anchor_block: RBlockId,
    /// Index in `anchor_block`: `0..plain_ops.len()` for a plain op, or `plain_ops.len()` when
    /// `anchor_is_invoke == true`.
    anchor_oi: usize,
    anchor_is_invoke: bool,
    /// All ops (both plain ops and absorbed `RTerm::Invoke` ops, including `(anchor_block,
    /// anchor_oi)`) pulled exclusively into this scope's `miss_bb` in topological order.
    slice_ops: Vec<(RBlockId, usize)>,
    out_val: ValueId,
    out_ty: TypeId,
    use_raw_js: bool,
    retain_if_equal: bool,
    deps: Vec<ScopeDep>,
}

enum ExtractedOp {
    Plain(Op),
    Invoke {
        op: Box<crate::jir::repr::InvokeOp>,
        unwind: BlockTarget,
    },
}

/// Runs general SSA reactive scope memoization over every live function with a `c(0)` anchor,
/// removing unused `c(0)` anchors immediately. Returns the set of modified function names.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "convenience entrypoint for tests; production pipeline keeps c(0) until keyed.rs finishes"
    )
)]
pub(super) fn memoize_c0_components(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
) -> BTreeSet<JsName> {
    memoize_c0_components_impl(table, funcs, live, items, heap, facts, true).0
}

/// Runs general SSA reactive scope memoization while retaining `c(0)` anchors on components with
/// 0 non-list scopes so `keyed.rs` can still upgrade them before [`strip_unused_c0_anchors`] runs.
pub(super) fn memoize_c0_components_keeping_empty(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
) -> (BTreeSet<JsName>, BTreeMap<JsName, u32>) {
    memoize_c0_components_impl(table, funcs, live, items, heap, facts, false)
}

/// Removes any remaining `c(0)` placeholder anchors on `facts.c0_anchors` components that needed
/// zero cache slots across both `scopes.rs` and `keyed.rs`.
pub(super) fn strip_unused_c0_anchors(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    facts: &ProgramReactFacts,
) -> BTreeSet<JsName> {
    let mut touched = BTreeSet::new();
    for fn_name in facts.c0_anchors.keys() {
        let Some(interns) = table.get(fn_name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let Some(Ok(func_mut)) = funcs.get_mut(fn_name) else {
            continue;
        };
        let du = super::common::build_defs_and_uses(func_mut);
        let doms = crate::jir::repr::Dominators::of(func_mut);
        let in_loop = super::common::blocks_in_loops(func_mut);
        let (Some(anchor), false) =
            super::analysis::inspect_memo_cache_anchors(func_mut, interns, &du, &doms, &in_loop)
        else {
            continue;
        };
        let outcome = try_rewrite_func(func_mut, &interns.types, |candidate| {
            remove_c0_anchor(candidate, &interns.types, anchor);
            Some((
                (),
                Evidence::StructuralOnly(
                    "strip unused React c(0) anchor; structural SSA transformation",
                ),
            ))
        });
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            *func_mut = updated;
            touched.insert(fn_name.clone());
        }
    }
    touched
}

fn memoize_c0_components_impl(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    strip_empty_c0: bool,
) -> (BTreeSet<JsName>, BTreeMap<JsName, u32>) {
    if facts.c0_anchors.is_empty() {
        return (BTreeSet::new(), BTreeMap::new());
    }

    let mut touched = BTreeSet::new();
    let mut scopes_by_fn = BTreeMap::new();
    let targets: Vec<(JsName, C0Anchor)> = facts
        .c0_anchors
        .iter()
        .map(|(n, &a)| (n.clone(), a))
        .collect();

    for (fn_name, anchor) in targets {
        let Some(orig_interns) = table.get(&fn_name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        // Clear unreachable blocks left by `prune_invoke` and eliminate trivial single-incoming-arg
        // non-entry block parameters so `ObjLit` props, `Box::new` closures, and local cells absorb
        // cleanly into their consuming scopes without false dead-unwind uses. Commit this
        // semantics-preserving cleanup into `funcs` BEFORE planning so interprocedural analyses
        // (`is_read_only_gc_result`) see the exact compacted `ValueId`s.
        let mut work_anchor = anchor;
        let pre_cleanup_committed = {
            let Some(Ok(func_mut)) = funcs.get_mut(&fn_name) else {
                continue;
            };
            let cleanup_outcome = try_rewrite_func(func_mut, &orig_interns.types, |candidate| {
                cleanup_c0_cfg_and_params(candidate).then_some((
                    (),
                    Evidence::StructuralOnly(
                        "React c(0) pre-planning CFG/param cleanup; structural SSA transformation",
                    ),
                ))
            });
            if let TxOutcome::Committed { func: updated, .. } = cleanup_outcome {
                work_anchor.result =
                    updated.blocks[work_anchor.block].plain_ops[work_anchor.op_idx].result;
                *func_mut = updated;
                true
            } else {
                false
            }
        };
        if pre_cleanup_committed {
            touched.insert(fn_name.clone());
        }
        let Some(Ok(func)) = funcs.get(&fn_name) else {
            continue;
        };

        let an = FunctionReactAnalysis::analyze(func, orig_interns, items, facts);
        let scopes = plan_function_scopes(
            &fn_name,
            func,
            orig_interns,
            table,
            funcs,
            live,
            items,
            heap,
            facts,
            &an,
            work_anchor,
        );

        let mut next_interns = orig_interns.clone();
        let ids = ensure_synth_interns(&mut next_interns);

        let total_slots: usize = scopes.iter().map(|s| s.deps.len() + 1).sum();
        if total_slots > MAX_TOTAL_SLOTS {
            continue;
        }

        let Some(Ok(func_mut)) = funcs.get_mut(&fn_name) else {
            continue;
        };
        let outcome = if total_slots == 0 {
            if !strip_empty_c0 {
                continue;
            }
            try_rewrite_func(func_mut, &next_interns.types, |candidate| {
                remove_c0_anchor(candidate, &next_interns.types, work_anchor);
                Some((
                    (),
                    Evidence::StructuralOnly(
                        "strip empty React c(0) anchor; structural SSA transformation",
                    ),
                ))
            })
        } else {
            try_rewrite_func(func_mut, &next_interns.types, |candidate| {
                apply_planned_scopes(
                    candidate,
                    &next_interns,
                    heap,
                    &ids,
                    work_anchor,
                    &scopes,
                    total_slots,
                )
                .map(|()| {
                    (
                        (),
                        Evidence::StructuralOnly(
                            "React c(N) memo scope instrumentation; structural SSA transformation",
                        ),
                    )
                })
            })
        };

        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(&fn_name) {
                item.jir.use_interns(next_interns);
            }
            *func_mut = updated;
            if !scopes.is_empty() {
                scopes_by_fn.insert(fn_name.clone(), scopes.len() as u32);
            }
            touched.insert(fn_name);
        }
    }

    (touched, scopes_by_fn)
}

/// Clears unreachable blocks (e.g. dead unwind pads left by `prune_invoke` right before
/// `react_memo`, preserving reachable block indices so `C0Anchor` stays valid) and substitutes
/// trivial non-entry block parameters whose reachable incoming arguments are all one dominating
/// unmoved value.
#[expect(
    clippy::too_many_lines,
    reason = "single fixpoint loop folding constant Switch terminators, pruning unreachable unwind blocks, and peeling trivial single-arg params"
)]
pub(super) fn cleanup_c0_cfg_and_params(func: &mut Func) -> bool {
    let mut changed_any = false;

    for _ in 0..10 {
        // Fold constant `Switch` terminators (e.g. `match None { Some(sp) => ..., None => ... }`
        // in `extern_components!` prop builders) so dead branches become unreachable and their
        // merge-block params collapse to the single live value (`ObjLit`).
        let mut folded_switch = false;
        let defs0 = super::common::build_defs_and_uses(func).defs;
        let mut single_cell_store: BTreeMap<CellId, Option<ValueId>> = BTreeMap::new();
        let mut cell_alloc_seen: BTreeSet<CellId> = BTreeSet::new();
        let mut mutated_vals: BTreeSet<ValueId> = BTreeSet::new();
        let doms_pre = crate::jir::repr::Dominators::of(func);
        for (bi, blk) in func.blocks.iter_enumerated() {
            if !doms_pre.is_reachable(bi) {
                continue;
            }
            for op in blk.all_ops() {
                match &op.kind {
                    OpKind::CellAlloc(cell) => {
                        if !cell_alloc_seen.insert(*cell) {
                            single_cell_store.insert(*cell, None);
                        }
                    }
                    OpKind::CellStore { cell, v } => {
                        single_cell_store
                            .entry(*cell)
                            .and_modify(|slot| *slot = None)
                            .or_insert(Some(*v));
                    }
                    OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                        mutated_vals.insert(*base);
                    }
                    // Any borrow (including shared `&`, which may reach `UnsafeCell`/`Cell`) or
                    // non-noop drop can mutate cell/value storage; fail closed.
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(cell),
                        ..
                    } => {
                        single_cell_store.insert(*cell, None);
                    }
                    OpKind::Drop {
                        root: Root::Cell(cell),
                        glue,
                        ..
                    } if !matches!(glue, crate::jir::semantic::DropGlue::None) => {
                        single_cell_store.insert(*cell, None);
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(v),
                        ..
                    } => {
                        mutated_vals.insert(*v);
                    }
                    _ => {}
                }
            }
        }
        let resolve_const_discrim = |func: &Func, mut v: ValueId| -> Option<u128> {
            fn eval_const_tree_field<'a>(
                ct: &'a ConstTree,
                field_stack: &[u32],
            ) -> Option<&'a ConstTree> {
                let mut cur = ct;
                for &fi in field_stack.iter().rev() {
                    match cur {
                        ConstTree::Aggregate(elems) => cur = elems.get(fi as usize)?,
                        _ => return None,
                    }
                }
                Some(cur)
            }
            for _ in 0..24 {
                if mutated_vals.contains(&v) {
                    return None;
                }
                let (db, do_) = defs0[v]?;
                let dop = func.blocks[db].op(do_)?;
                match &dop.kind {
                    OpKind::Const(ConstTree::Scalar { bits, .. }) => return Some(*bits),
                    OpKind::Copy(s) | OpKind::Move(s) => v = *s,
                    OpKind::Discriminant(base) => {
                        let mut b = *base;
                        let mut field_stack: Vec<u32> = Vec::new();
                        for _ in 0..32 {
                            if mutated_vals.contains(&b) {
                                return None;
                            }
                            let (bb, bo) = defs0[b]?;
                            let bop = func.blocks[bb].op(bo)?;
                            match &bop.kind {
                                OpKind::Copy(s) | OpKind::Move(s) => b = *s,
                                OpKind::Field {
                                    base: fb,
                                    variant: None,
                                    field,
                                } => {
                                    field_stack.push(*field);
                                    b = *fb;
                                }
                                OpKind::Aggregate {
                                    variant, fields, ..
                                } => {
                                    if let Some(fi) = field_stack.pop() {
                                        b = *fields.get(fi as usize)?;
                                    } else {
                                        return Some(u128::from(*variant));
                                    }
                                }
                                OpKind::Const(ct) => {
                                    let leaf = eval_const_tree_field(ct, &field_stack)?;
                                    return match leaf {
                                        ConstTree::Variant { variant, .. } => {
                                            Some(u128::from(*variant))
                                        }
                                        ConstTree::Scalar { bits, .. } => Some(*bits),
                                        _ => None,
                                    };
                                }
                                OpKind::CellLoad(c) => {
                                    b = single_cell_store.get(c).copied().flatten()?;
                                }
                                _ => return None,
                            }
                        }
                        return None;
                    }
                    OpKind::CellLoad(c) => {
                        v = single_cell_store.get(c).copied().flatten()?;
                    }
                    _ => return None,
                }
            }
            None
        };
        let mut switch_rewrites: Vec<(RBlockId, BlockTarget)> = Vec::new();
        for (bi, blk) in func.blocks.iter_enumerated() {
            if !doms_pre.is_reachable(bi) {
                continue;
            }
            if let RTerm::Switch {
                scrut,
                cases,
                default,
                ..
            } = &blk.term
            {
                if let Some(val) = resolve_const_discrim(func, *scrut) {
                    let target = cases
                        .iter()
                        .find(|c| c.value == val)
                        .map_or_else(|| default.clone(), |c| c.target.clone());
                    switch_rewrites.push((bi, target));
                }
            }
        }
        for (bi, target) in switch_rewrites {
            func.blocks[bi].term = RTerm::Goto(target);
            folded_switch = true;
            changed_any = true;
        }

        let doms0 = crate::jir::repr::Dominators::of(func);
        for (bi, blk) in func.blocks.iter_enumerated_mut() {
            if !doms0.is_reachable(bi)
                && (!blk.params.is_empty()
                    || !blk.plain_ops.is_empty()
                    || !matches!(blk.term, RTerm::Unreachable))
            {
                blk.params.clear();
                blk.plain_ops.clear();
                blk.term = RTerm::Unreachable;
                changed_any = true;
            }
        }

        let doms = crate::jir::repr::Dominators::of(func);
        let in_loop = super::common::blocks_in_loops(func);
        let mut preds: IndexVec<RBlockId, Vec<RBlockId>> =
            IndexVec::from_elem(Vec::new(), func.blocks.len());
        let mut backedges: Vec<(RBlockId, RBlockId)> = Vec::new();
        for (bi, blk) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            blk.term.for_each_target(|t| {
                preds[t.block].push(bi);
                if doms.dominates(t.block, bi) {
                    backedges.push((bi, t.block));
                }
            });
        }
        let natural_loops: Vec<BTreeSet<RBlockId>> = backedges
            .into_iter()
            .map(|(tail, hdr)| {
                let mut lset = BTreeSet::from([hdr]);
                let mut stack = Vec::new();
                if lset.insert(tail) {
                    stack.push(tail);
                }
                while let Some(cur) = stack.pop() {
                    for &p in &preds[cur] {
                        if lset.insert(p) {
                            stack.push(p);
                        }
                    }
                }
                lset
            })
            .collect();
        let n_vals = func.values.len();
        let mut def_block: IndexVec<ValueId, Option<RBlockId>> = IndexVec::from_elem(None, n_vals);
        let mut is_moved: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
        let mut op_use_blocks: IndexVec<ValueId, BTreeSet<RBlockId>> =
            IndexVec::from_elem(BTreeSet::new(), n_vals);
        let mut non_edge_term_use: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
        let mut edge_use_count: IndexVec<ValueId, u32> = IndexVec::from_elem(0, n_vals);
        for (bi, blk) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            for &p in &blk.params {
                def_block[p] = Some(bi);
            }
            for op in blk.all_ops() {
                if let Some(res) = op.result {
                    def_block[res] = Some(bi);
                }
                if let OpKind::Move(s) = op.kind {
                    is_moved[s] = true;
                }
                op.kind.for_each_use(|v| {
                    op_use_blocks[v].insert(bi);
                });
            }
            match &blk.term {
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                    non_edge_term_use[*v] = true;
                }
                RTerm::Switch { scrut, .. } => {
                    non_edge_term_use[*scrut] = true;
                }
                _ => {}
            }
            blk.term.for_each_target(|t| {
                for &arg in &t.args {
                    edge_use_count[arg] = edge_use_count[arg].saturating_add(1);
                }
            });
        }

        // Collect reachable incoming arguments per `(block, param_idx)`.
        let mut incoming: BTreeMap<(RBlockId, usize), Vec<ValueId>> = BTreeMap::new();
        for (bi, blk) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            blk.term.for_each_target(|t| {
                for (pos, &arg) in t.args.iter().enumerate() {
                    incoming.entry((t.block, pos)).or_default().push(arg);
                }
            });
        }

        let mut subst: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        let mut used_as_rep: BTreeSet<ValueId> = BTreeSet::new();
        let mut remove_pos: BTreeMap<RBlockId, BTreeSet<usize>> = BTreeMap::new();
        for (bi, blk) in func.blocks.iter_enumerated() {
            if bi == RBlockId(0) || !doms.is_reachable(bi) || blk.params.is_empty() {
                continue;
            }
            for (pos, &p) in blk.params.iter().enumerate() {
                let Some(args) = incoming.get(&(bi, pos)) else {
                    continue;
                };
                let mut unique: Option<ValueId> = None;
                let mut u_edge_hits = 0u32;
                let mut ok = true;
                for &a in args {
                    if a == p {
                        continue;
                    }
                    if let Some(u) = unique {
                        if u != a {
                            ok = false;
                            break;
                        }
                    } else {
                        unique = Some(a);
                    }
                    u_edge_hits = u_edge_hits.saturating_add(1);
                }
                let Some(u) = unique.filter(|_| ok) else {
                    continue;
                };
                if is_moved[u] || subst.contains_key(&u) {
                    continue;
                }
                let Some(db) = def_block[u] else {
                    continue;
                };
                if !doms.dominates(db, bi) {
                    continue;
                }
                // If `p` itself is moved (e.g. `props: JsObject` passed by value to
                // `JsObject::as_value(self)`, `Box<dyn Fn>` moved into `BoxNew`, or a freshly
                // built per-iteration props struct passed to `Into::into` inside a keyed loop),
                // substituting `p -> u` is `UseAfterMove`-safe when every natural loop containing
                // `bi` also contains `db` (so `u` is redefined before every subsequent iteration),
                // `u` has no op uses outside its strictly dominating def block `db`, no non-edge
                // term uses, and no other edge uses.
                if is_moved[p] {
                    let same_loop_nesting = !in_loop[bi.0 as usize]
                        || natural_loops
                            .iter()
                            .all(|lset| !lset.contains(&bi) || lset.contains(&db));
                    let only_in_strict_dom_def =
                        db != bi && op_use_blocks[u].iter().all(|&ub| ub == db);
                    let no_op_uses = op_use_blocks[u].is_empty();
                    if !same_loop_nesting
                        || !(no_op_uses || only_in_strict_dom_def)
                        || non_edge_term_use[u]
                        || edge_use_count[u] != u_edge_hits
                        || used_as_rep.contains(&u)
                    {
                        continue;
                    }
                }
                subst.insert(p, u);
                used_as_rep.insert(u);
                remove_pos.entry(bi).or_default().insert(pos);
            }
        }

        if subst.is_empty() {
            if folded_switch {
                continue;
            }
            break;
        }
        changed_any = true;

        // Apply substitutions and strip removed block params and incoming args.
        for blk in &mut func.blocks {
            for op in &mut blk.plain_ops {
                op.kind.visit_values_mut(|v| {
                    if let Some(&rep) = subst.get(v) {
                        *v = rep;
                    }
                });
            }
            if let Some(inv) = blk.invoke_op_mut() {
                inv.visit_values_mut(|v| {
                    if let Some(&rep) = subst.get(v) {
                        *v = rep;
                    }
                });
            }
            blk.term.visit_values_mut(|v| {
                if let Some(&rep) = subst.get(v) {
                    *v = rep;
                }
            });
            blk.term.for_each_target_mut(|t| {
                if let Some(rem) = remove_pos.get(&t.block) {
                    let mut idx = 0usize;
                    t.args.retain(|_| {
                        let keep = !rem.contains(&idx);
                        idx += 1;
                        keep
                    });
                }
            });
        }
        for (bi, rem) in remove_pos {
            let mut idx = 0usize;
            func.blocks[bi].params.retain(|_| {
                let keep = !rem.contains(&idx);
                idx += 1;
                keep
            });
        }
    }
    if changed_any {
        crate::opt::dce::cleanup::compact_values(func);
    }
    changed_any
}

fn remove_c0_anchor(func: &mut Func, types: &TypeTable, anchor: C0Anchor) {
    let op = &mut func.blocks[anchor.block].plain_ops[anchor.op_idx];
    if let Some(res) = op.result {
        let bytes = types
            .get(func.values[res].ty)
            .and_then(|d| d.layout.size())
            .and_then(|s| u8::try_from(s).ok())
            .filter(|&s| matches!(s, 1 | 2 | 4 | 8 | 16))
            .unwrap_or(4);
        op.kind = OpKind::Const(ConstTree::Scalar { bits: 0, bytes });
    } else {
        func.blocks[anchor.block].plain_ops.remove(anchor.op_idx);
    }
}

/// Computes an RPO (reverse postorder) block traversal order so dominating predecessors are always
/// planned before dominated successors.
fn rpo_blocks(func: &Func) -> Vec<RBlockId> {
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack: Vec<(RBlockId, bool)> = vec![(RBlockId(0), false)];
    while let Some((bi, expanded)) = stack.pop() {
        if expanded {
            post.push(bi);
            continue;
        }
        if visited[bi.0 as usize] {
            continue;
        }
        visited[bi.0 as usize] = true;
        stack.push((bi, true));
        let mut succs = Vec::new();
        func.blocks[bi]
            .term
            .for_each_target(|t| succs.push(t.block));
        for s in succs.into_iter().rev() {
            if !visited[s.0 as usize] {
                stack.push((s, false));
            }
        }
    }
    post.reverse();
    post
}

/// Plans non-overlapping memo scopes across every non-loop block dominated by `anchor.block`.
#[expect(
    clippy::too_many_arguments,
    reason = "whole-program scope planner reads type/heap/purity/read-only context without globals"
)]
fn plan_function_scopes(
    fn_name: &JsName,
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    an: &FunctionReactAnalysis,
    anchor: C0Anchor,
) -> Vec<PlannedScope> {
    let types = &interns.types;
    let block_order = rpo_blocks(func);
    let mut rpo_rank: IndexVec<RBlockId, usize> =
        IndexVec::from_elem(usize::MAX, func.blocks.len());
    for (rank, &bi) in block_order.iter().enumerate() {
        rpo_rank[bi] = rank;
    }

    // Record `OpKind::Move(src)` sites so dominator-tree sinking never moves an op past a Move of
    // one of its operands.
    let mut move_locs: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), func.values.len());
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let OpKind::Move(src) = op.kind {
                move_locs[src].push((bi, oi));
            }
        }
    }

    // Precompute cell store/use/drop locations so we know which cells are strictly local
    // single-store temps (absorbable into a scope) vs read-only shared cells (`Dep::CellLoad`).
    let n_cells = func.cells.len();
    let mut cell_stores: IndexVec<CellId, Vec<(RBlockId, usize, ValueId)>> =
        IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_uses: IndexVec<CellId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_mut_locs: IndexVec<CellId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_cells);
    let mut val_mut_locs: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), func.values.len());
    let mut cell_has_real_drop: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            record_cell_op(
                bi,
                oi,
                op,
                func,
                interns,
                funcs,
                heap,
                &mut cell_stores,
                &mut cell_uses,
                &mut cell_mut_locs,
                &mut val_mut_locs,
                &mut cell_has_real_drop,
            );
        }
        if let Some(inv) = block.invoke_op() {
            record_cell_op(
                bi,
                block.plain_ops.len(),
                inv,
                func,
                interns,
                funcs,
                heap,
                &mut cell_stores,
                &mut cell_uses,
                &mut cell_mut_locs,
                &mut val_mut_locs,
                &mut cell_has_real_drop,
            );
        }
    }

    let mut claimed: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut all_scopes: Vec<Option<PlannedScope>> = Vec::new();
    let mut scope_output_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut retained_scope_outputs: BTreeMap<ValueId, (RBlockId, usize)> = BTreeMap::new();
    let mut scope_dep_map: BTreeMap<ValueId, Vec<ScopeDep>> = BTreeMap::new();
    let mut out_val_to_scope_idx: BTreeMap<ValueId, usize> = BTreeMap::new();

    for bi in block_order {
        if an.in_loop[bi.0 as usize] || !an.doms.dominates(anchor.block, bi) {
            continue;
        }
        let block = &func.blocks[bi];
        let start_min = if bi == anchor.block {
            anchor.op_idx + 1
        } else {
            0
        };
        let has_invoke = block.invoke_op().is_some();
        let max_oi = if has_invoke {
            block.plain_ops.len() + 1
        } else {
            block.plain_ops.len()
        };
        if start_min >= max_oi {
            continue;
        }

        for oi in start_min..max_oi {
            if claimed.contains(&(bi, oi)) {
                continue;
            }
            let is_invoke = oi == block.plain_ops.len();
            let op = if is_invoke {
                let Some(inv) = block.invoke_op() else {
                    continue;
                };
                // Keep invoke-anchor handling clean: require `normal.args` empty (the invoke
                // result is an SSA `ValueId`, not passed as a block param on `normal`!).
                if let RTerm::Invoke { normal, .. } = &block.term {
                    if !normal.args.is_empty() {
                        continue;
                    }
                }
                inv
            } else {
                &block.plain_ops[oi]
            };

            let Some(out_val) = op.result else {
                continue;
            };
            let Some(kind) = classify_scope_root(op, bi, oi, func, interns, items, facts, an)
            else {
                continue;
            };

            let out_ty = func.values[out_val].ty;
            let (use_raw_js, cacheable) = if is_cacheable_result_ty(types, out_ty) {
                (false, true)
            } else if is_raw_js_slot_storable(types, heap, out_ty)
                && is_read_only_gc_result(
                    table,
                    funcs,
                    live,
                    items,
                    &facts.render_pure,
                    Some(heap),
                    fn_name,
                    out_val,
                )
            {
                (true, true)
            } else {
                (false, false)
            };
            if !cacheable {
                continue;
            }

            let Ok((mut slice_ops, mut deps)) = collect_scope_slice_and_deps(
                bi,
                oi,
                is_invoke,
                anchor,
                func,
                interns,
                items,
                heap,
                facts,
                an,
                &claimed,
                &scope_output_vals,
                &cell_stores,
                &cell_uses,
                &cell_mut_locs,
                &val_mut_locs,
                &cell_has_real_drop,
                &move_locs,
            ) else {
                continue;
            };

            if deps.len() > MAX_SCOPE_DEPS {
                continue;
            }

            let slice_has_work = slice_ops.iter().any(|&(sbi, soi)| {
                func.blocks[sbi].op(soi).is_some_and(|sop| {
                    op_is_worth_memoizing(sop, sbi, soi, func, interns, items, facts, an)
                })
            });
            if !slice_has_work {
                continue;
            }

            // Parent JSX absorption: merge single-use dominating child JSX scopes when they
            // collapse to identical or 0-dep dependency sets.
            if kind == ScopeKind::Jsx {
                absorb_matching_child_jsx_scopes(
                    bi,
                    anchor,
                    func,
                    an,
                    &mut slice_ops,
                    &mut deps,
                    &mut all_scopes,
                    &out_val_to_scope_idx,
                    &scope_dep_map,
                );
            }

            // Sort `slice_ops` in topological (RPO block rank, op index) order.
            slice_ops.sort_by_key(|&(b, o)| (rpo_rank[b], o));
            slice_ops.dedup();

            // Enable structural value-equality output retention on non-JSX derived collections /
            // strings / structs when the result feeds downstream ops and doesn't observe capacity.
            let out_eq = eq_class_of(interns, heap, out_ty);
            let retain_if_equal = kind == ScopeKind::Derived
                && use_raw_js
                && matches!(
                    out_eq,
                    EqClass::NativeString | EqClass::NativeVec(_) | EqClass::Structural
                )
                && !facts.reads_capacity.contains(fn_name)
                && (!an.du.uses[out_val].is_empty() || an.du.term_uses[out_val]);

            for &loc in &slice_ops {
                claimed.insert(loc);
            }

            let scope_idx = all_scopes.len();
            scope_output_vals.insert(out_val);
            if retain_if_equal {
                retained_scope_outputs.insert(out_val, (bi, oi));
            }
            scope_dep_map.insert(out_val, deps.clone());
            out_val_to_scope_idx.insert(out_val, scope_idx);
            all_scopes.push(Some(PlannedScope {
                anchor_block: bi,
                anchor_oi: oi,
                anchor_is_invoke: is_invoke,
                slice_ops,
                out_val,
                out_ty,
                use_raw_js,
                retain_if_equal,
                deps,
            }));
        }
    }

    let mut planned: Vec<PlannedScope> = all_scopes.into_iter().flatten().collect();
    if !retained_scope_outputs.is_empty() {
        for scope in &mut planned {
            let c_bb = scope.anchor_block;
            let c_oi = scope.anchor_oi;
            for dep in &mut scope.deps {
                if let ScopeDep::Value(v) = *dep {
                    if !matches!(
                        eq_class_of(interns, heap, func.values[v].ty),
                        EqClass::NativeVec(_) | EqClass::Structural | EqClass::NativeString
                    ) {
                        continue;
                    }
                    if let Some((p_bb, p_oi)) = resolve_retained_producer(
                        func,
                        &an.du,
                        &val_mut_locs,
                        &cell_mut_locs,
                        &retained_scope_outputs,
                        v,
                    ) {
                        let strictly_precedes =
                            an.doms.dominates(p_bb, c_bb) && (p_bb != c_bb || p_oi < c_oi);
                        if strictly_precedes && post_dominates_returns(func, p_bb, c_bb) {
                            *dep = ScopeDep::RetainedValue(v);
                        }
                    }
                }
            }
        }
    }
    planned
}

/// Resolves `val` back to a `retain_if_equal` scope output through immutable copies/casts/field
/// projections, failing closed if any value along the chain is mutated or stored in a mutated cell.
fn resolve_retained_producer(
    func: &Func,
    du: &super::common::DefsAndUses,
    val_mut_locs: &IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    cell_mut_locs: &IndexVec<CellId, Vec<(RBlockId, usize)>>,
    retained_scope_outputs: &BTreeMap<ValueId, (RBlockId, usize)>,
    start: ValueId,
) -> Option<(RBlockId, usize)> {
    let mut cur = start;
    for _ in 0..8 {
        if !val_mut_locs[cur].is_empty() {
            return None;
        }
        let stored_in_mut_cell = du.uses[cur].iter().any(|&(ubi, uoi)| {
            matches!(
                func.blocks[ubi].op(uoi).map(|op| &op.kind),
                Some(OpKind::CellStore { cell, v }) if *v == cur && !cell_mut_locs[*cell].is_empty()
            )
        });
        if stored_in_mut_cell {
            return None;
        }
        if let Some(&loc) = retained_scope_outputs.get(&cur) {
            return Some(loc);
        }
        let (bi, oi) = du.defs[cur]?;
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) | OpKind::Cast { v: src, .. } => cur = *src,
            OpKind::Field {
                base,
                variant: None,
                ..
            } => cur = *base,
            _ => return None,
        }
    }
    None
}

/// Returns `true` iff every CFG path from `producer_bb` to any `RTerm::Return` passes through
/// `consumer_bb` (iterative barrier walk so conditional branches / early returns fail closed).
fn post_dominates_returns(func: &Func, producer_bb: RBlockId, consumer_bb: RBlockId) -> bool {
    if producer_bb == consumer_bb {
        return true;
    }
    let mut visited = vec![false; func.blocks.len()];
    visited[consumer_bb.0 as usize] = true;
    visited[producer_bb.0 as usize] = true;
    let mut stack = vec![producer_bb];
    while let Some(bi) = stack.pop() {
        if matches!(func.blocks[bi].term, RTerm::Return(_)) {
            return false;
        }
        func.blocks[bi].term.for_each_target(|t| {
            let idx = t.block.0 as usize;
            if !visited[idx] {
                visited[idx] = true;
                stack.push(t.block);
            }
        });
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "records cell stores, uses, and effectively non-noop drops under GC HeapPlan"
)]
fn record_cell_op(
    bi: RBlockId,
    oi: usize,
    op: &Op,
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    heap: &HeapPlan,
    cell_stores: &mut IndexVec<CellId, Vec<(RBlockId, usize, ValueId)>>,
    cell_uses: &mut IndexVec<CellId, Vec<(RBlockId, usize)>>,
    cell_mut_locs: &mut IndexVec<CellId, Vec<(RBlockId, usize)>>,
    val_mut_locs: &mut IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    cell_has_real_drop: &mut IndexVec<CellId, bool>,
) {
    match &op.kind {
        OpKind::CellStore { cell, v } => {
            cell_stores[*cell].push((bi, oi, *v));
            cell_uses[*cell].push((bi, oi));
        }
        OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
            val_mut_locs[*base].push((bi, oi));
        }
        OpKind::CellLoad(cell) => {
            cell_uses[*cell].push((bi, oi));
        }
        OpKind::BorrowView {
            root: Root::Cell(cell),
            mutable,
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(cell),
            mutable,
            ..
        } => {
            cell_uses[*cell].push((bi, oi));
            if *mutable
                || !super::common::is_deeply_freeze_for_memo_elision(
                    &interns.types,
                    func.cells[*cell].ty,
                    8,
                )
            {
                cell_mut_locs[*cell].push((bi, oi));
            }
        }
        OpKind::BorrowView {
            root: Root::Value(v),
            mutable,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(v),
            mutable,
            ..
        } if *mutable
            || !super::common::is_deeply_freeze_for_memo_elision(
                &interns.types,
                func.values[*v].ty,
                8,
            ) =>
        {
            val_mut_locs[*v].push((bi, oi));
        }
        OpKind::Drop {
            root: Root::Cell(cell),
            path,
            glue,
        } if !is_effectively_noop_drop(
            func,
            interns,
            funcs,
            Some(heap),
            Root::Cell(*cell),
            path,
            glue,
        ) =>
        {
            cell_has_real_drop[*cell] = true;
        }
        _ => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "classifies whether an op anchors a JSX, BoxAlloc, or Derived memo scope"
)]
fn classify_scope_root(
    op: &Op,
    bi: RBlockId,
    oi: usize,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
    an: &FunctionReactAnalysis,
) -> Option<ScopeKind> {
    if an.jsx_ops.contains(&(bi, oi)) {
        return Some(ScopeKind::Jsx);
    }
    let OpKind::Call {
        callee,
        args,
        semantic,
        ..
    } = &op.kind
    else {
        return None;
    };
    if let Some(intr) = call_host_intrinsic(op, interns) {
        return match intr {
            HostIntrinsic::BoxNew => Some(ScopeKind::BoxAlloc),
            HostIntrinsic::BoxRef if args.len() == 2 => {
                let clos = args[1];
                let clos_fn = resolve_closure_fn_name(func.values[clos].ty, interns, items)?;
                if facts.arg_mut_pure.contains(&clos_fn) {
                    if facts.produces_jsx.contains(&clos_fn) {
                        Some(ScopeKind::Jsx)
                    } else if facts.nontrivial_fn.contains(&clos_fn) {
                        Some(ScopeKind::Derived)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
    }
    if !matches!(semantic, CallSemantic::Ordinary) {
        return None;
    }
    let RCallee::Direct { link_name, .. } = callee else {
        return None;
    };
    let cname = JsName::new(interns.str(*link_name)?.to_owned());
    if facts.render_pure.contains(&cname) && facts.nontrivial_fn.contains(&cname) {
        // Defer single-use cheap scalar decodes (`export_decode_prop::<u32>`) so they absorb into
        // their consuming JSX/Derived scope (saving a slot and skipping the decode on hit).
        if let Some(res) = op.result {
            let res_ty = func.values[res].ty;
            let is_single_use_in_block =
                !an.du.term_uses[res] && an.du.uses[res].len() == 1 && an.du.uses[res][0].0 == bi;
            if is_single_use_in_block && is_cacheable_result_ty(&interns.types, res_ty) {
                let use_oi = an.du.uses[res][0].1;
                let use_op = if use_oi == func.blocks[bi].plain_ops.len() {
                    func.blocks[bi].invoke_op().map(|inv| &**inv)
                } else {
                    func.blocks[bi].plain_ops.get(use_oi)
                };
                if let Some(uop) = use_op {
                    if classify_scope_root(uop, bi, use_oi, func, interns, items, facts, an)
                        .is_some()
                    {
                        return None;
                    }
                }
            }
        }
        Some(ScopeKind::Derived)
    } else {
        None
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks whether a slice op performs memo-worthy work (JSX, BoxNew/BoxRef, callbacks, nontrivial calls)"
)]
fn op_is_worth_memoizing(
    op: &Op,
    bi: RBlockId,
    oi: usize,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
    an: &FunctionReactAnalysis,
) -> bool {
    if an.jsx_ops.contains(&(bi, oi))
        || is_jsx_element_creation_call(op, interns)
        || match_react_element_objlit(op, func, interns, &an.du.defs).is_some()
    {
        return true;
    }
    if let Some(intr) = call_host_intrinsic(op, interns) {
        return matches!(
            intr,
            HostIntrinsic::BoxNew
                | HostIntrinsic::BoxRef
                | HostIntrinsic::Callback0
                | HostIntrinsic::Callback1
                | HostIntrinsic::Callback2
                | HostIntrinsic::Callback3
                | HostIntrinsic::Callback4
        );
    }
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    {
        if let Some(cname) = interns.str(*link_name) {
            let jn = JsName::new(cname.to_owned());
            return facts.nontrivial_fn.contains(&jn) || facts.produces_jsx.contains(&jn);
        }
    }
    let _ = items;
    false
}

/// Returns `true` for zero-cost/hoisted stable leaves that should NOT be pulled into `miss_bb`
/// (kept outside so they stay shared or folded).
fn is_stable_leaf_op(op: &Op, interns: &Interns) -> bool {
    match &op.kind {
        OpKind::Const(_) => true,
        OpKind::Call { .. } => matches!(
            call_host_intrinsic(op, interns),
            Some(
                HostIntrinsic::Undefined
                    | HostIntrinsic::Null
                    | HostIntrinsic::Init
                    | HostIntrinsic::Once
            )
        ),
        _ => false,
    }
}

/// Checks if a `plain_op` is safe to pull into a scope's `miss_bb` when all its outputs are
/// exclusively consumed within the scope.
fn op_is_absorbable_pure(
    op: &Op,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
) -> bool {
    match &op.kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Unary { .. }
        | OpKind::Binary { .. }
        | OpKind::Cast { .. }
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::Deref(_)
        | OpKind::SliceView { .. } => true,
        OpKind::BorrowView { mutable: false, .. } | OpKind::RawView { mutable: false, .. } => true,
        OpKind::BorrowView {
            root: Root::Cell(_),
            mutable: true,
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(_),
            mutable: true,
            ..
        } => true,
        OpKind::BorrowView {
            root: Root::Value(_),
            path,
            mutable: true,
        }
        | OpKind::RawView {
            root: Root::Value(_),
            path,
            mutable: true,
        } if path.is_empty() => true,
        OpKind::CellStore { .. } | OpKind::CellLoad(_) => true,
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if is_memo_cache_alloc(op, interns).is_some()
                || super::common::is_direct_react_hook_call(op, interns)
            {
                return false;
            }
            if let Some(intr) = call_host_intrinsic(op, interns) {
                return matches!(
                    intr,
                    HostIntrinsic::Undefined
                        | HostIntrinsic::Null
                        | HostIntrinsic::IsUndefined
                        | HostIntrinsic::IsNull
                        | HostIntrinsic::Truthy
                        | HostIntrinsic::StrictEq
                        | HostIntrinsic::Add
                        | HostIntrinsic::Erase
                        | HostIntrinsic::Read
                        | HostIntrinsic::ObjLit
                        | HostIntrinsic::ArrLit
                        | HostIntrinsic::PropGet
                        | HostIntrinsic::SlotGet
                        | HostIntrinsic::VecArr
                        | HostIntrinsic::RawToJs
                        | HostIntrinsic::RawFromJs
                        | HostIntrinsic::Init
                        | HostIntrinsic::Once
                        | HostIntrinsic::Callback0
                        | HostIntrinsic::Callback1
                        | HostIntrinsic::Callback2
                        | HostIntrinsic::Callback3
                        | HostIntrinsic::Callback4
                );
            }
            if is_jsx_element_creation_call(op, interns) {
                return true;
            }
            if matches!(semantic, CallSemantic::GlobalAllocator) {
                return true;
            }
            if matches!(semantic, CallSemantic::Standard(_)) {
                return !args
                    .iter()
                    .any(|&a| is_mut_ref_or_mut_ptr(&interns.types, func.values[a].ty));
            }
            if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) = (semantic, callee)
            {
                if let Some(cname) = interns.str(*link_name) {
                    return facts.render_pure.contains(&JsName::new(cname.to_owned()));
                }
            }
            let _ = items;
            false
        }
        OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => true,
        _ => false,
    }
}

type SliceAndDeps = (Vec<(RBlockId, usize)>, Vec<ScopeDep>);

/// Collects the backward single-use pure slice across dominating non-loop blocks ending at
/// `(bi, anchor_oi)` and its exact reactive dependencies.
#[expect(
    clippy::too_many_arguments,
    reason = "SSA backward-slice builder validates dominator-tree safety, cell exclusivity, moves, and dep comparability"
)]
#[expect(
    clippy::too_many_lines,
    reason = "handles dominator-tree slicing, stable allocation absorption, local BoxRef cells, and BoxRef field paths"
)]
fn collect_scope_slice_and_deps(
    bi: RBlockId,
    anchor_oi: usize,
    anchor_is_invoke: bool,
    anchor: C0Anchor,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    an: &FunctionReactAnalysis,
    claimed: &BTreeSet<(RBlockId, usize)>,
    scope_output_vals: &BTreeSet<ValueId>,
    cell_stores: &IndexVec<CellId, Vec<(RBlockId, usize, ValueId)>>,
    cell_uses: &IndexVec<CellId, Vec<(RBlockId, usize)>>,
    cell_mut_locs: &IndexVec<CellId, Vec<(RBlockId, usize)>>,
    val_mut_locs: &IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    cell_has_real_drop: &IndexVec<CellId, bool>,
    move_locs: &IndexVec<ValueId, Vec<(RBlockId, usize)>>,
) -> Result<SliceAndDeps, &'static str> {
    let types = &interns.types;
    let anchor_op = if anchor_is_invoke {
        func.blocks[bi].invoke_op().ok_or("no-invoke")?
    } else {
        &func.blocks[bi].plain_ops[anchor_oi]
    };

    let is_in_slice_window = |b: RBlockId, o: usize| -> bool {
        if an.in_loop[b.0 as usize]
            || !an.doms.dominates(anchor.block, b)
            || !an.doms.dominates(b, bi)
        {
            return false;
        }
        if b == anchor.block && o <= anchor.op_idx {
            return false;
        }
        if b == bi {
            o < anchor_oi
        } else {
            o < func.blocks[b].plain_ops.len()
                || (o == func.blocks[b].plain_ops.len() && func.blocks[b].invoke_op().is_some())
        }
    };

    let boxref_anchor_info = extract_boxref_field_dep(anchor_op, func, interns, items, heap, facts);

    // `slice_set` tracks ALL `(block, op_idx)` inside the scope (including `(bi, anchor_oi)` for
    // use-containment checks; `plain_slice` excludes the invoke op itself).
    let mut slice_set: BTreeSet<(RBlockId, usize)> = BTreeSet::from([(bi, anchor_oi)]);
    let mut local_cells_in_slice: BTreeSet<CellId> = BTreeSet::new();
    let mut dep_set: BTreeSet<ScopeDep> = BTreeSet::new();
    let mut worklist: Vec<ValueId> = Vec::new();

    if let Some((box_handle, struct_ty, ref field_paths)) = boxref_anchor_info {
        if !an.stable_values[box_handle] {
            dep_set.insert(ScopeDep::BoxRefFields {
                box_handle,
                struct_ty,
                fields: field_paths.clone(),
            });
        }
        if let OpKind::Call { args, .. } = &anchor_op.kind {
            if let Some(&clos) = args.get(1) {
                worklist.push(clos);
            }
        }
    } else {
        anchor_op.kind.for_each_use(|v| {
            worklist.push(v);
        });
    }

    let mut visited_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut deferred_multi_use: BTreeSet<ValueId> = BTreeSet::new();
    let mut finalized_external: BTreeSet<ValueId> = BTreeSet::new();

    loop {
        while let Some(v) = worklist.pop() {
            if !visited_vals.insert(v) {
                continue;
            }
            if types.is_zst(func.values[v].ty) {
                continue;
            }

            let is_stable = an.stable_values[v];

            // Hard reactive boundaries (raw JS export prop reads & outputs of earlier scopes).
            if an.raw_prop_reads.contains_key(&v) || scope_output_vals.contains(&v) {
                if !is_stable {
                    if !eq_class_of(interns, heap, func.values[v].ty).is_comparable() {
                        return Err("hard-boundary-incomparable");
                    }
                    dep_set.insert(ScopeDep::Value(v));
                }
                continue;
            }

            // Attempt to absorb single-use pure ops (both `plain_ops` and preceding `RTerm::Invoke`
            // ops) along the unique-predecessor chain — EVEN when `is_stable == true`, so 0-dep
            // allocations like `ObjLit`/`ArrLit`/`Callback`/`Vec`/`to_js_string` move inside `miss_bb`
            // instead of executing on cache hits. Allow absorbing a locally mutated value ONLY when
            // every in-place mutation of `v` is already inside `slice_set` (e.g. `let mut slot =
            // Some(f)` borrowed mutably inside a `BoxRef` closure).
            if val_mut_locs[v].iter().all(|loc| slice_set.contains(loc)) {
                if let Some((def_bi, def_oi)) = an.du.defs[v] {
                    if is_in_slice_window(def_bi, def_oi) && !claimed.contains(&(def_bi, def_oi)) {
                        let def_is_invoke = def_oi == func.blocks[def_bi].plain_ops.len();
                        let invoke_edges_bare = !def_is_invoke
                            || matches!(
                                &func.blocks[def_bi].term,
                                RTerm::Invoke { normal, unwind, .. }
                                    if normal.args.is_empty() && unwind.args.is_empty()
                            );
                        if invoke_edges_bare {
                            if let Some(def_op) = func.blocks[def_bi].op(def_oi) {
                                // Never pull zero-cost stable leaves (`Const`, `Once`, `Init`,
                                // `Undefined`, `Null`) or stable projections off reactive bases
                                // (e.g. `set_selected = Field(use_state_pair, 1)`), which would
                                // expose the reactive base aggregate as a false dependency.
                                let mut reads_reactive_operand = false;
                                if is_stable {
                                    def_op.kind.for_each_use(|u| {
                                        if !types.is_zst(func.values[u].ty) && !an.stable_values[u]
                                        {
                                            reads_reactive_operand = true;
                                        }
                                    });
                                }
                                if is_stable
                                    && (is_stable_leaf_op(def_op, interns)
                                        || reads_reactive_operand)
                                {
                                    continue;
                                }
                                let single_scope_use = !an.du.term_uses[v]
                                    && an.du.uses[v].iter().all(|loc| slice_set.contains(loc));
                                // Keep independent nontrivial derived calls (`rank`, `visible`, `describe`)
                                // as their own cached scopes when reactive, while absorbing pure glue
                                // (`ObjLit`, `ArrLit`, `Callback`, `Erase`, `JsObject::as_value`, etc.),
                                // 0-dep stable builders (`StaticCollectionProp`, `"tick"` strings), and
                                // unclaimed single-use pure calls whose output cannot serve as an
                                // external dep (e.g. a prop-decoded `Vec<String>`/`Vec<i32>` consumed by
                                // `.into_iter()` or moved into a map closure, which already failed
                                // standalone caching in RPO order).
                                let v_ty = func.values[v].ty;
                                let cannot_be_ext_dep = !eq_class_of(interns, heap, v_ty)
                                    .is_comparable()
                                    || !move_locs[v].is_empty()
                                    || !is_cacheable_result_ty(types, v_ty);
                                let is_reactive_nontrivial_call = !is_stable
                                    && !cannot_be_ext_dep
                                    && matches!(
                                        &def_op.kind,
                                        OpKind::Call {
                                            callee: RCallee::Direct { link_name, .. },
                                            semantic: CallSemantic::Ordinary,
                                            ..
                                        } if interns.str(*link_name).is_some_and(|s| {
                                            facts.nontrivial_fn.contains(&JsName::new(s.to_owned()))
                                        })
                                    );

                                // Never absorb a reactive `StandardOperation` converting an incomparable
                                // slice/str ref (like `&str -> String` in `Context::provider`) into a
                                // comparable value, or a `Field` projecting an O(1) host handle (like
                                // `state = hook_pair.0`) out of a larger hook tuple — unless that tuple
                                // is a locally constructed exclusive `Aggregate` (e.g. a props builder
                                // returning `(JsObject, bool)` whose fresh object must be absorbed).
                                let field_from_local_agg = if let OpKind::Field {
                                    base,
                                    variant: None,
                                    ..
                                } = &def_op.kind
                                {
                                    let mut cur = *base;
                                    let mut use_loc = (def_bi, def_oi);
                                    let mut steps = 0usize;
                                    loop {
                                        if steps >= 8 {
                                            break false;
                                        }
                                        steps += 1;
                                        if an.du.term_uses[cur]
                                            || !an.du.uses[cur].iter().all(|loc| {
                                                *loc == use_loc || slice_set.contains(loc)
                                            })
                                        {
                                            break false;
                                        }
                                        let Some((bbi, boi)) = an.du.defs[cur] else {
                                            break false;
                                        };
                                        if !is_in_slice_window(bbi, boi)
                                            || claimed.contains(&(bbi, boi))
                                        {
                                            break false;
                                        }
                                        match func.blocks[bbi].op(boi).map(|o| &o.kind) {
                                            Some(OpKind::Aggregate { .. }) => break true,
                                            Some(OpKind::Copy(s) | OpKind::Move(s)) => {
                                                cur = *s;
                                                use_loc = (bbi, boi);
                                            }
                                            _ => break false,
                                        }
                                    }
                                } else {
                                    false
                                };
                                let keep_as_comparable_dep = !is_stable
                                    && eq_class_of(interns, heap, func.values[v].ty)
                                        .is_comparable()
                                    && (matches!(
                                        &def_op.kind,
                                        OpKind::Call {
                                            semantic: CallSemantic::Standard(_),
                                            args,
                                            ..
                                        } if args.iter().any(|&a| {
                                            !an.stable_values[a]
                                                && !eq_class_of(interns, heap, func.values[a].ty)
                                                    .is_comparable()
                                        })
                                    ) || (is_host_handle_like(types, func.values[v].ty)
                                        && !field_from_local_agg
                                        && matches!(
                                            &def_op.kind,
                                            OpKind::Field {
                                                base,
                                                variant: None,
                                                ..
                                            } if super::common::single_non_zst_field(
                                                types,
                                                func.values[*base].ty
                                            )
                                            .is_none()
                                        )));

                                let absorbable_candidate = !is_reactive_nontrivial_call
                                    && !keep_as_comparable_dep
                                    && op_is_absorbable_pure(def_op, func, interns, items, facts);

                                if absorbable_candidate
                                    && !single_scope_use
                                    && !finalized_external.contains(&v)
                                    && !an.jsx_ops.contains(&(def_bi, def_oi))
                                {
                                    // Sibling uses (e.g. multiple `Field` projections off a pure
                                    // props builder `Aggregate`) may enter `slice_set` later in
                                    // the worklist; defer until the worklist drains.
                                    deferred_multi_use.insert(v);
                                    continue;
                                }

                                if single_scope_use && absorbable_candidate {
                                    match &def_op.kind {
                                        OpKind::BorrowView {
                                            root: Root::Cell(cell),
                                            path,
                                            mutable,
                                        }
                                        | OpKind::RawView {
                                            root: Root::Cell(cell),
                                            path,
                                            mutable,
                                        } => {
                                            if !path.is_empty() {
                                                if is_stable {
                                                    continue;
                                                }
                                                return Err("borrow-cell-nonempty-path");
                                            }
                                            let cell_ty = func.cells[*cell].ty;
                                            let stores = &cell_stores[*cell];
                                            if stores.len() != 1 {
                                                if !*mutable
                                                    && !stores.is_empty()
                                                    && !an.in_loop[bi.0 as usize]
                                                    && !cell_written_after_anchor(
                                                        func,
                                                        stores,
                                                        &cell_mut_locs[*cell],
                                                        bi,
                                                        anchor_oi,
                                                    )
                                                    && eq_class_of(interns, heap, cell_ty)
                                                        .is_comparable()
                                                {
                                                    dep_set.insert(ScopeDep::CellLoad(*cell));
                                                    slice_set.insert((def_bi, def_oi));
                                                    continue;
                                                }
                                                if is_stable {
                                                    continue;
                                                }
                                                return Err("borrow-cell-multi-store");
                                            }
                                            let (sbi, soi, stored_v) = stores[0];
                                            if *mutable {
                                                if !is_in_slice_window(sbi, soi) {
                                                    if is_stable {
                                                        continue;
                                                    }
                                                    return Err("mut-cell-store-outside-window");
                                                }
                                                if claimed.contains(&(sbi, soi)) {
                                                    if is_stable {
                                                        continue;
                                                    }
                                                    return Err("mut-cell-store-claimed");
                                                }
                                                if cell_has_real_drop[*cell] {
                                                    if is_stable {
                                                        continue;
                                                    }
                                                    return Err("mut-cell-real-drop");
                                                }
                                                let exclusive =
                                                    cell_uses[*cell].iter().all(|loc| {
                                                        *loc == (def_bi, def_oi)
                                                            || *loc == (sbi, soi)
                                                            || slice_set.contains(loc)
                                                    });
                                                if !exclusive {
                                                    if is_stable {
                                                        continue;
                                                    }
                                                    return Err("mut-cell-not-exclusive");
                                                }
                                                slice_set.insert((def_bi, def_oi));
                                                slice_set.insert((sbi, soi));
                                                local_cells_in_slice.insert(*cell);
                                                worklist.push(stored_v);
                                                continue;
                                            }
                                            if an.doms.dominates(sbi, bi)
                                                && (sbi != bi || soi < anchor_oi)
                                            {
                                                if !cell_mut_locs[*cell].is_empty() {
                                                    let all_muts_precede = !an.in_loop
                                                        [bi.0 as usize]
                                                        && cell_mut_locs[*cell].iter().all(
                                                            |&(mb, mo)| {
                                                                an.doms.dominates(mb, bi)
                                                                    && (mb != bi || mo < anchor_oi)
                                                            },
                                                        );
                                                    if all_muts_precede
                                                        && eq_class_of(interns, heap, cell_ty)
                                                            .is_comparable()
                                                    {
                                                        dep_set.insert(ScopeDep::CellLoad(*cell));
                                                        slice_set.insert((def_bi, def_oi));
                                                        continue;
                                                    }
                                                    return Err("imm-cell-mutated-in-place");
                                                }
                                                if !an.stable_values[stored_v] {
                                                    if eq_class_of(
                                                        interns,
                                                        heap,
                                                        func.values[stored_v].ty,
                                                    )
                                                    .is_comparable()
                                                    {
                                                        dep_set.insert(ScopeDep::Value(stored_v));
                                                    } else if eq_class_of(interns, heap, cell_ty)
                                                        .is_comparable()
                                                    {
                                                        dep_set.insert(ScopeDep::CellLoad(*cell));
                                                    } else {
                                                        return Err("imm-cell-incomparable");
                                                    }
                                                }
                                                slice_set.insert((def_bi, def_oi));
                                                continue;
                                            }
                                            if is_stable {
                                                continue;
                                            }
                                            return Err("imm-cell-store-no-dom");
                                        }
                                        OpKind::BorrowView {
                                            root: Root::Value(base),
                                            path,
                                            mutable: true,
                                        }
                                        | OpKind::RawView {
                                            root: Root::Value(base),
                                            path,
                                            mutable: true,
                                        } => {
                                            if !path.is_empty() {
                                                if is_stable {
                                                    continue;
                                                }
                                                return Err("mut-val-nonempty-path");
                                            }
                                            let exclusive_base = !an.du.term_uses[*base]
                                                && an.du.uses[*base].iter().all(|loc| {
                                                    *loc == (def_bi, def_oi)
                                                        || slice_set.contains(loc)
                                                });
                                            if !exclusive_base {
                                                if is_stable {
                                                    continue;
                                                }
                                                return Err("mut-val-not-exclusive");
                                            }
                                            slice_set.insert((def_bi, def_oi));
                                            worklist.push(*base);
                                            continue;
                                        }
                                        OpKind::CellLoad(cell) => {
                                            let stores = &cell_stores[*cell];
                                            if !cell_mut_locs[*cell].is_empty() {
                                                let all_writes_precede = !an.in_loop[bi.0 as usize]
                                                    && !stores.is_empty()
                                                    && stores.iter().all(|&(sbi, soi, _)| {
                                                        an.doms.dominates(sbi, bi)
                                                            && (sbi != bi || soi < anchor_oi)
                                                    })
                                                    && cell_mut_locs[*cell].iter().all(
                                                        |&(mb, mo)| {
                                                            an.doms.dominates(mb, bi)
                                                                && (mb != bi || mo < anchor_oi)
                                                        },
                                                    );
                                                if all_writes_precede
                                                    && eq_class_of(
                                                        interns,
                                                        heap,
                                                        func.cells[*cell].ty,
                                                    )
                                                    .is_comparable()
                                                {
                                                    dep_set.insert(ScopeDep::CellLoad(*cell));
                                                    slice_set.insert((def_bi, def_oi));
                                                    continue;
                                                }
                                                return Err("cell-load-mutated-in-place");
                                            }
                                            if stores.len() == 1 {
                                                let (sbi, soi, stored_v) = stores[0];
                                                if is_in_slice_window(sbi, soi)
                                                    && !claimed.contains(&(sbi, soi))
                                                    && !cell_has_real_drop[*cell]
                                                    && val_mut_locs[stored_v]
                                                        .iter()
                                                        .all(|loc| slice_set.contains(loc))
                                                    && cell_uses[*cell].iter().all(|loc| {
                                                        *loc == (def_bi, def_oi)
                                                            || *loc == (sbi, soi)
                                                            || slice_set.contains(loc)
                                                    })
                                                {
                                                    slice_set.insert((def_bi, def_oi));
                                                    slice_set.insert((sbi, soi));
                                                    local_cells_in_slice.insert(*cell);
                                                    worklist.push(stored_v);
                                                    continue;
                                                }
                                                if an.doms.dominates(sbi, bi)
                                                    && (sbi != bi || soi < anchor_oi)
                                                {
                                                    if !an.stable_values[stored_v] {
                                                        if eq_class_of(
                                                            interns,
                                                            heap,
                                                            func.values[stored_v].ty,
                                                        )
                                                        .is_comparable()
                                                        {
                                                            dep_set
                                                                .insert(ScopeDep::Value(stored_v));
                                                        } else {
                                                            return Err("cell-load-incomparable");
                                                        }
                                                    }
                                                    slice_set.insert((def_bi, def_oi));
                                                    continue;
                                                }
                                            } else if !stores.is_empty()
                                                && !an.in_loop[bi.0 as usize]
                                                && !cell_written_after_anchor(
                                                    func,
                                                    stores,
                                                    &cell_mut_locs[*cell],
                                                    bi,
                                                    anchor_oi,
                                                )
                                                && eq_class_of(interns, heap, func.cells[*cell].ty)
                                                    .is_comparable()
                                            {
                                                dep_set.insert(ScopeDep::CellLoad(*cell));
                                                slice_set.insert((def_bi, def_oi));
                                                continue;
                                            }
                                            if is_stable {
                                                continue;
                                            }
                                            return Err("cell-load-multi-store");
                                        }
                                        _ => {
                                            if !an.jsx_ops.contains(&(def_bi, def_oi)) {
                                                slice_set.insert((def_bi, def_oi));
                                                def_op.kind.for_each_use(|u| {
                                                    worklist.push(u);
                                                });
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // If `v` is stable and couldn't be absorbed (leaf / hook setter / multi-use), it adds 0
            // reactive dependencies.
            if is_stable {
                continue;
            }

            // External reactive dependency: check comparability, or peel non-comparable view/copy ops
            // (`&visible`, `VecAsSlice`, `StringAsStr`, `Copy`, `Move`) to their underlying value.
            if super::common::val_mutated_after_anchor(
                func,
                &an.du,
                v,
                &val_mut_locs[v],
                bi,
                anchor_oi,
            ) {
                return Err("ext-dep-val-mutated-after-scope");
            }
            let v_ty = func.values[v].ty;
            if eq_class_of(interns, heap, v_ty).is_comparable() {
                dep_set.insert(ScopeDep::Value(v));
            } else if val_mut_locs[v].is_empty() {
                if let Some((def_bi, def_oi)) = an.du.defs[v] {
                    if an.doms.dominates(def_bi, bi) && (def_bi != bi || def_oi < anchor_oi) {
                        let def_op = func.blocks[def_bi].op(def_oi).ok_or("def-op-missing")?;
                        match &def_op.kind {
                            OpKind::Copy(s) | OpKind::Move(s) => {
                                worklist.push(*s);
                                continue;
                            }
                            OpKind::BorrowView {
                                root: Root::Value(base),
                                mutable: false,
                                ..
                            }
                            | OpKind::RawView {
                                root: Root::Value(base),
                                mutable: false,
                                ..
                            } => {
                                worklist.push(*base);
                                continue;
                            }
                            OpKind::BorrowView {
                                root: Root::Cell(cell),
                                path,
                                mutable: false,
                            }
                            | OpKind::RawView {
                                root: Root::Cell(cell),
                                path,
                                mutable: false,
                            } if path.is_empty() && !cell_stores[*cell].is_empty() => {
                                if cell_mut_locs[*cell].is_empty() && cell_stores[*cell].len() == 1
                                {
                                    let (sbi, soi, stored_v) = cell_stores[*cell][0];
                                    if an.doms.dominates(sbi, bi) && (sbi != bi || soi < anchor_oi)
                                    {
                                        worklist.push(stored_v);
                                        continue;
                                    }
                                }
                                if !an.in_loop[bi.0 as usize]
                                    && !cell_written_after_anchor(
                                        func,
                                        &cell_stores[*cell],
                                        &cell_mut_locs[*cell],
                                        bi,
                                        anchor_oi,
                                    )
                                    && eq_class_of(interns, heap, func.cells[*cell].ty)
                                        .is_comparable()
                                {
                                    dep_set.insert(ScopeDep::CellLoad(*cell));
                                    continue;
                                }
                                return Err("ext-cell-no-dom");
                            }
                            OpKind::Call {
                                args,
                                semantic: CallSemantic::Standard(std_op),
                                ..
                            } if matches!(
                                std_op,
                                crate::jir::semantic::StandardOperation::VecAsSlice
                                    | crate::jir::semantic::StandardOperation::NativeVecAsSlice
                                    | crate::jir::semantic::StandardOperation::StringAsStr
                                    | crate::jir::semantic::StandardOperation::NativeStrAsStr
                            ) && args.len() == 1 =>
                            {
                                worklist.push(args[0]);
                                continue;
                            }
                            _ => return Err("ext-dep-incomparable-op"),
                        }
                    } else {
                        return Err("ext-dep-no-dom");
                    }
                } else {
                    return Err("ext-dep-param-incomparable");
                }
            } else {
                return Err("ext-dep-mutated-val-incomparable");
            }
        }

        // Re-check deferred multi-use values now that sibling uses may have entered `slice_set`.
        let ready: Vec<ValueId> = deferred_multi_use
            .iter()
            .copied()
            .filter(|&dv| {
                !an.du.term_uses[dv] && an.du.uses[dv].iter().all(|loc| slice_set.contains(loc))
            })
            .collect();
        if !ready.is_empty() {
            for dv in ready {
                deferred_multi_use.remove(&dv);
                visited_vals.remove(&dv);
                worklist.push(dv);
            }
            continue;
        }
        if deferred_multi_use.is_empty() {
            break;
        }
        // Remaining deferred values genuinely have uses outside `slice_set`; finalize them as
        // external dependencies.
        let remaining: Vec<ValueId> = core::mem::take(&mut deferred_multi_use)
            .into_iter()
            .collect();
        for dv in remaining {
            finalized_external.insert(dv);
            visited_vals.remove(&dv);
            worklist.push(dv);
        }
    }

    // Safety check 1: every op in `slice_set` (except the anchor itself) must have ALL uses
    // strictly inside `slice_set`.
    for &(sb, so) in &slice_set {
        if (sb, so) == (bi, anchor_oi) {
            continue;
        }
        if let Some(res) = func.blocks[sb].op(so).and_then(|o| o.result) {
            if an.du.term_uses[res] || an.du.uses[res].iter().any(|loc| !slice_set.contains(loc)) {
                return Err("safety-use-outside-slice");
            }
        }
    }

    // Safety check 2: never sink an op from an earlier position past an external `OpKind::Move(u)`
    // of one of its operands (which would cause `UseAfterMove` in `miss_bb`), and ensure every
    // cell in `local_cells_in_slice` / `ScopeDep::CellLoad` has no writes outside `slice_set`.
    for &(sb, so) in &slice_set {
        if (sb, so) == (bi, anchor_oi) {
            continue;
        }
        let mut bad_move = false;
        if let Some(sop) = func.blocks[sb].op(so) {
            sop.kind.for_each_use(|u| {
                for &(mb, mo) in &move_locs[u] {
                    if !slice_set.contains(&(mb, mo)) {
                        let strictly_after =
                            an.doms.dominates(bi, mb) && (mb != bi || mo > anchor_oi);
                        if !strictly_after {
                            bad_move = true;
                        }
                    }
                }
            });
        }
        if bad_move {
            return Err("safety-sunk-past-move");
        }
    }
    for cell in &local_cells_in_slice {
        if cell_stores[*cell]
            .iter()
            .any(|&(sb, so, _)| !slice_set.contains(&(sb, so)))
        {
            return Err("safety-local-cell-external-store");
        }
    }

    // Safety check 3: every external `ScopeDep` value must be defined outside `slice_set` and
    // dominate `(bi, anchor_oi)`.
    for dep in &dep_set {
        let v = match dep {
            ScopeDep::Value(v)
            | ScopeDep::RetainedValue(v)
            | ScopeDep::BoxRefFields { box_handle: v, .. } => *v,
            ScopeDep::CellLoad(_) => continue,
        };
        if let Some((dbi, doi)) = an.du.defs[v] {
            if slice_set.contains(&(dbi, doi)) {
                return Err("safety-dep-inside-slice");
            }
            if !an.doms.dominates(dbi, bi) || (dbi == bi && doi >= anchor_oi) {
                return Err("safety-dep-no-dom");
            }
        }
    }

    let slice_ops: Vec<(RBlockId, usize)> = slice_set.into_iter().collect();
    Ok((slice_ops, dep_set.into_iter().collect()))
}

/// Returns `true` if any store or in-place mutation of a cell can execute at or after
/// `(anchor_bi, anchor_oi)` in the CFG.
fn cell_written_after_anchor(
    func: &Func,
    stores: &[(RBlockId, usize, ValueId)],
    muts: &[(RBlockId, usize)],
    anchor_bi: RBlockId,
    anchor_oi: usize,
) -> bool {
    let mut has_other_block = false;
    for &(b, o, _) in stores {
        if b == anchor_bi {
            if o >= anchor_oi {
                return true;
            }
        } else {
            has_other_block = true;
        }
    }
    for &(b, o) in muts {
        if b == anchor_bi {
            if o >= anchor_oi {
                return true;
            }
        } else {
            has_other_block = true;
        }
    }
    if !has_other_block {
        return false;
    }
    let mut reachable: BTreeSet<RBlockId> = BTreeSet::new();
    let mut work: Vec<RBlockId> = Vec::new();
    func.blocks[anchor_bi].term.for_each_target(|t| {
        if reachable.insert(t.block) {
            work.push(t.block);
        }
    });
    while let Some(cur) = work.pop() {
        func.blocks[cur].term.for_each_target(|t| {
            if reachable.insert(t.block) {
                work.push(t.block);
            }
        });
    }
    stores.iter().any(|&(b, _, _)| reachable.contains(&b))
        || muts.iter().any(|&(b, _)| reachable.contains(&b))
}

/// Checks if `op` is `HostIntrinsic::BoxRef(box_handle, clos)` where `clos` only reads a strict
/// subset of struct fields of `*box_handle` whose types all support structural equality.
fn extract_boxref_field_dep(
    op: &Op,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
) -> Option<(ValueId, TypeId, Vec<SmallFieldPath>)> {
    if call_host_intrinsic(op, interns) != Some(HostIntrinsic::BoxRef) {
        return None;
    }
    let OpKind::Call { args, .. } = &op.kind else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let box_handle = args[0];
    let clos = args[1];
    if !is_host_handle_like(&interns.types, func.values[box_handle].ty) {
        return None;
    }
    let clos_fn = resolve_closure_fn_name(func.values[clos].ty, interns, items)?;
    let BoxRefReadSummary::Fields(paths) = facts.boxref_field_reads.get(&clos_fn)? else {
        return None;
    };
    let types = &interns.types;
    let struct_ty_from_arg = items
        .values()
        .find(|e| e.name == clos_fn.as_str())
        .and_then(|e| e.arguments.get(1).copied())
        .and_then(|arg1| {
            let p1 = types.peeled(arg1);
            let ref_ty = match types.get(p1).map(|d| &d.kind) {
                Some(TypeKind::Tuple(elems)) if elems.len() == 1 => types.peeled(elems[0]),
                _ => p1,
            };
            match types.get(ref_ty).map(|d| &d.kind) {
                Some(
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                ) => Some(*pointee),
                _ => None,
            }
        })
        .filter(|&st| {
            matches!(
                types.get(types.peeled(st)).map(|d| &d.kind),
                Some(TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                })
            )
        });
    let struct_ty = struct_ty_from_arg.or_else(|| {
        match types.get(func.values[box_handle].ty).map(|d| &d.kind) {
            Some(TypeKind::Adt { args, .. }) => args.first().copied().filter(|&st| {
                matches!(
                    types.get(types.peeled(st)).map(|d| &d.kind),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Struct { .. },
                        ..
                    })
                )
            }),
            _ => None,
        }
    })?;
    let total_non_zst = match types.get(types.peeled(struct_ty)).map(|d| &d.kind) {
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        }) => fields
            .iter()
            .filter(|f| !interns.types.is_zst(f.ty))
            .count(),
        _ => return None,
    };
    if paths.is_empty() || paths.len() >= total_non_zst || facts.reads_capacity.contains(&clos_fn) {
        return None;
    }
    let field_vec: Vec<SmallFieldPath> = paths.iter().copied().collect();
    for p in &field_vec {
        let leaf_ty = field_path_ty(&interns.types, struct_ty, p)?;
        if !eq_class_of(interns, heap, leaf_ty).is_comparable() {
            return None;
        }
    }
    Some((box_handle, struct_ty, field_vec))
}

/// Absorbs single-use child JSX scopes along the same linear chain into a parent JSX scope when
/// they collapse to identical or 0-dep dependency sets.
#[expect(
    clippy::too_many_arguments,
    reason = "merges matching-dep dominating child JSX scopes into parent JSX scope in-place"
)]
fn absorb_matching_child_jsx_scopes(
    bi: RBlockId,
    anchor: C0Anchor,
    func: &Func,
    an: &FunctionReactAnalysis,
    parent_slice_ops: &mut Vec<(RBlockId, usize)>,
    parent_deps: &mut Vec<ScopeDep>,
    all_scopes: &mut [Option<PlannedScope>],
    out_val_to_scope_idx: &BTreeMap<ValueId, usize>,
    scope_dep_map: &BTreeMap<ValueId, Vec<ScopeDep>>,
) {
    loop {
        let mut absorbed_any = false;
        let current_deps = parent_deps.clone();
        for dep in &current_deps {
            let ScopeDep::Value(child_val) = *dep else {
                continue;
            };
            let Some(&child_idx) = out_val_to_scope_idx.get(&child_val) else {
                continue;
            };
            let Some(child_ref) = all_scopes[child_idx].as_ref() else {
                continue;
            };
            if child_ref.retain_if_equal {
                continue;
            }
            if !an.doms.dominates(anchor.block, child_ref.anchor_block)
                || !an.doms.dominates(child_ref.anchor_block, bi)
            {
                continue;
            }
            if child_ref.anchor_is_invoke {
                let bare = matches!(
                    &func.blocks[child_ref.anchor_block].term,
                    RTerm::Invoke { normal, unwind, .. }
                        if normal.args.is_empty() && unwind.args.is_empty()
                );
                if !bare {
                    continue;
                }
            }
            let Some(child_deps) = scope_dep_map.get(&child_val) else {
                continue;
            };
            let single_parent_use = !an.du.term_uses[child_val]
                && an.du.uses[child_val]
                    .iter()
                    .all(|loc| parent_slice_ops.contains(loc));
            if !single_parent_use {
                continue;
            }
            let parent_only_child =
                parent_deps.len() == 1 && parent_deps[0] == ScopeDep::Value(child_val);
            let all_deps_zero_dep_children = child_deps.is_empty()
                && parent_deps.iter().all(|d| match d {
                    ScopeDep::Value(v) => scope_dep_map.get(v).is_some_and(Vec::is_empty),
                    _ => false,
                });
            if !parent_only_child && !all_deps_zero_dep_children {
                continue;
            }
            if let Some(child_scope) = all_scopes[child_idx].take() {
                parent_slice_ops.extend(child_scope.slice_ops);
                parent_deps.retain(|d| *d != ScopeDep::Value(child_val));
                for cd in child_scope.deps {
                    if !parent_deps.contains(&cd) {
                        parent_deps.push(cd);
                    }
                }
                parent_deps.sort();
                absorbed_any = true;
                break;
            }
        }
        if !absorbed_any {
            break;
        }
    }
}

/// Applies all planned scopes transactionally to `candidate`, upgrading `c(0)` -> `c(total_slots)`
/// and hoisting `sentinel = Symbol.for("react.memo_cache_sentinel")` right after `c(total_slots)`.
#[expect(
    clippy::too_many_lines,
    reason = "transactional JIR-R CFG synthesis across plain ops, Invoke anchors, cross-block slices, and retention"
)]
fn apply_planned_scopes(
    candidate: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    anchor: C0Anchor,
    scopes: &[PlannedScope],
    total_slots: usize,
) -> Option<()> {
    let types = &interns.types;
    let total_u32 = u32::try_from(total_slots).ok()?;
    let orig_plain_len: IndexVec<RBlockId, usize> =
        candidate.blocks.iter().map(|b| b.plain_ops.len()).collect();

    // 1. Upgrade `c(0)` -> `c(total_slots)` in place and compute `sentinel` right after it.
    let anchor_origin = candidate.blocks[anchor.block].plain_ops[anchor.op_idx].origin;
    let n_val = candidate.push_value(ids.base.u32_ty, Carrier::Baseline, anchor_origin);
    let cache_arr = match candidate.blocks[anchor.block].plain_ops[anchor.op_idx].result {
        Some(r) if is_host_handle_like(types, candidate.values[r].ty) => r,
        _ => {
            let fresh = candidate.push_value(ids.base.js_val_ty, Carrier::Baseline, anchor_origin);
            candidate.blocks[anchor.block].plain_ops[anchor.op_idx].result = Some(fresh);
            fresh
        }
    };
    if let OpKind::Call { args, .. } =
        &mut candidate.blocks[anchor.block].plain_ops[anchor.op_idx].kind
    {
        if args.len() != 1 {
            return None;
        }
        args[0] = n_val;
    } else {
        return None;
    }

    let needs_sentinel = scopes.iter().any(|s| {
        s.deps.is_empty()
            || s.retain_if_equal
            || s.deps.iter().any(|d| match d {
                ScopeDep::BoxRefFields { .. } => true,
                ScopeDep::RetainedValue(_) => false,
                ScopeDep::Value(v) => {
                    !super::eq_synth::is_direct_strict_eq_slot_ty(types, candidate.values[*v].ty)
                }
                ScopeDep::CellLoad(c) => {
                    !super::eq_synth::is_direct_strict_eq_slot_ty(types, candidate.cells[*c].ty)
                }
            })
    });

    let old_anchor_ops = std::mem::take(&mut candidate.blocks[anchor.block].plain_ops);
    let mut new_anchor_ops = Vec::with_capacity(old_anchor_ops.len() + 3);
    let mut sentinel_val: Option<ValueId> = None;
    let mut anchor_shift_after = 1usize;
    for (idx, op) in old_anchor_ops.into_iter().enumerate() {
        if idx == anchor.op_idx {
            new_anchor_ops.push(Op {
                result: Some(n_val),
                origin: anchor_origin,
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(total_u32),
                    bytes: 4,
                }),
            });
            new_anchor_ops.push(op);
            if needs_sentinel {
                let k = candidate.push_value(ids.str_ref_ty, Carrier::Baseline, anchor_origin);
                let s = candidate.push_value(ids.base.js_val_ty, Carrier::Baseline, anchor_origin);
                new_anchor_ops.push(Op {
                    result: Some(k),
                    origin: anchor_origin,
                    kind: OpKind::Const(ConstTree::Str(ids.s_sentinel_str)),
                });
                new_anchor_ops.push(Op {
                    result: Some(s),
                    origin: anchor_origin,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: crate::jir::semantic::ItemId {
                                definition: super::common::synthetic_def(101),
                                instantiation: 0,
                            },
                            link_name: ids.base.s_memo_synth,
                        },
                        args: vec![k],
                        track_caller: crate::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Host(crate::jir::semantic::HostPayload::Extern(
                            ids.symbol_for_bytes,
                        )),
                    },
                });
                sentinel_val = Some(s);
                anchor_shift_after += 2;
            }
        } else {
            new_anchor_ops.push(op);
        }
    }
    candidate.blocks[anchor.block].plain_ops = new_anchor_ops;

    // 2. Assign dense cache slot ranges and build ownership maps across ALL original blocks.
    let mut base_slots: Vec<u32> = Vec::with_capacity(scopes.len());
    let mut next_slot = 0u32;
    for scope in scopes {
        base_slots.push(next_slot);
        next_slot = next_slot.checked_add((scope.deps.len() + 1) as u32)?;
    }

    let shift_of = |bi: RBlockId| -> usize {
        if bi == anchor.block {
            anchor_shift_after
        } else {
            0
        }
    };

    // Map every moved plain op `(orig_block, shifted_plain_oi)` -> `(scope_idx, position_in_scope)`
    // and every moved non-anchor invoke `orig_block` -> `(scope_idx, position_in_scope)`.
    let mut op_to_scope: BTreeMap<(RBlockId, usize), (usize, usize)> = BTreeMap::new();
    let mut invoke_to_scope: BTreeMap<RBlockId, (usize, usize)> = BTreeMap::new();
    let mut anchor_invoke_pos: Vec<Option<usize>> = vec![None; scopes.len()];
    let mut block_anchor_scopes: BTreeMap<RBlockId, Vec<usize>> = BTreeMap::new();
    let mut blocks_with_removed_ops: BTreeSet<RBlockId> = BTreeSet::new();

    for (si, scope) in scopes.iter().enumerate() {
        for (pos, &(b, raw_oi)) in scope.slice_ops.iter().enumerate() {
            if raw_oi == orig_plain_len[b] {
                if scope.anchor_is_invoke && b == scope.anchor_block && raw_oi == scope.anchor_oi {
                    anchor_invoke_pos[si] = Some(pos);
                } else {
                    invoke_to_scope.insert(b, (si, pos));
                    blocks_with_removed_ops.insert(b);
                }
            } else {
                let shifted_oi = raw_oi + shift_of(b);
                op_to_scope.insert((b, shifted_oi), (si, pos));
                blocks_with_removed_ops.insert(b);
            }
        }
        block_anchor_scopes
            .entry(scope.anchor_block)
            .or_default()
            .push(si);
        blocks_with_removed_ops.insert(scope.anchor_block);
    }

    // 3. Extract all moved plain ops AND moved non-anchor `RTerm::Invoke` ops into per-scope
    //    ordered slots BEFORE rewriting blocks, so cross-block slices (`B0 -> B1 -> B2`) are
    //    available when the anchor block's scope is emitted regardless of block ID ordering.
    let mut extracted_scope_ops: Vec<Vec<Option<ExtractedOp>>> = scopes
        .iter()
        .map(|s| (0..s.slice_ops.len()).map(|_| None).collect())
        .collect();
    let mut kept_block_ops: BTreeMap<RBlockId, Vec<(usize, Op)>> = BTreeMap::new();

    for &orig_bi in &blocks_with_removed_ops {
        let old_ops = std::mem::take(&mut candidate.blocks[orig_bi].plain_ops);
        let mut kept = Vec::with_capacity(old_ops.len());
        for (oi, op) in old_ops.into_iter().enumerate() {
            if let Some(&(si, pos)) = op_to_scope.get(&(orig_bi, oi)) {
                extracted_scope_ops[si][pos] = Some(ExtractedOp::Plain(op));
            } else {
                kept.push((oi, op));
            }
        }
        kept_block_ops.insert(orig_bi, kept);
        if let Some(&(si, pos)) = invoke_to_scope.get(&orig_bi) {
            let old_term =
                std::mem::replace(&mut candidate.blocks[orig_bi].term, RTerm::Unreachable);
            let RTerm::Invoke { op, normal, unwind } = old_term else {
                return None;
            };
            extracted_scope_ops[si][pos] = Some(ExtractedOp::Invoke { op, unwind });
            candidate.blocks[orig_bi].term = RTerm::Goto(normal);
        }
    }

    // 4. Rewrite every touched block: emit kept non-scope ops in order, splitting `cur_bb` at
    //    each scope anchored in `orig_bi` (including an optional trailing `RTerm::Invoke` anchor).
    let mut val_subst: BTreeMap<ValueId, ValueId> = BTreeMap::new();

    for &orig_bi in &blocks_with_removed_ops {
        let kept = kept_block_ops.remove(&orig_bi).unwrap_or_default();
        let Some(mut anchor_list) = block_anchor_scopes.remove(&orig_bi) else {
            // Only had plain/invoke ops moved out to a downstream block — restore remaining ops.
            candidate.blocks[orig_bi].plain_ops = kept.into_iter().map(|(_, op)| op).collect();
            continue;
        };

        let shift = shift_of(orig_bi);
        anchor_list.sort_by_key(|&si| {
            let s = &scopes[si];
            (s.anchor_is_invoke, s.anchor_oi)
        });

        let old_term = std::mem::replace(&mut candidate.blocks[orig_bi].term, RTerm::Unreachable);
        let mut cur_bb = orig_bi;
        let mut kept_iter = kept.into_iter().peekable();
        let mut invoke_scope_idx: Option<usize> = None;

        for si in anchor_list {
            let scope = &scopes[si];
            if scope.anchor_is_invoke {
                invoke_scope_idx = Some(si);
                continue;
            }
            let anch_shifted = scope.anchor_oi + shift;
            while let Some(&(oi, _)) = kept_iter.peek() {
                if oi < anch_shifted {
                    let (_, op) = kept_iter.next().expect("peeked");
                    candidate.blocks[cur_bb].plain_ops.push(op);
                } else {
                    break;
                }
            }
            let memo_ops: Vec<ExtractedOp> = extracted_scope_ops[si]
                .iter_mut()
                .map(|slot| slot.take())
                .collect::<Option<Vec<ExtractedOp>>>()?;
            let origin = memo_ops.last().map_or(OriginId(0), ExtractedOp::origin);
            let next_bb = emit_scope_cfg(
                candidate,
                interns,
                heap,
                ids,
                cur_bb,
                cache_arr,
                sentinel_val,
                base_slots[si],
                scope,
                memo_ops,
                None,
                origin,
            )?;
            let join_param = candidate.blocks[next_bb].params[0];
            val_subst.insert(scope.out_val, join_param);
            cur_bb = next_bb;
        }

        // Flush remaining kept plain ops after the last plain-op anchor in `orig_bi`.
        for (_, op) in kept_iter {
            candidate.blocks[cur_bb].plain_ops.push(op);
        }

        if let Some(si) = invoke_scope_idx {
            let scope = &scopes[si];
            let RTerm::Invoke {
                op: inv_op,
                normal: orig_normal,
                unwind: orig_unwind,
            } = old_term
            else {
                return None;
            };
            let origin = inv_op.origin;
            let pos = anchor_invoke_pos[si]?;
            extracted_scope_ops[si][pos] = Some(ExtractedOp::Invoke {
                op: inv_op,
                unwind: orig_unwind,
            });
            let memo_ops: Vec<ExtractedOp> = extracted_scope_ops[si]
                .iter_mut()
                .map(|slot| slot.take())
                .collect::<Option<Vec<ExtractedOp>>>()?;
            let join_bb = emit_scope_cfg(
                candidate,
                interns,
                heap,
                ids,
                cur_bb,
                cache_arr,
                sentinel_val,
                base_slots[si],
                scope,
                memo_ops,
                Some(orig_normal),
                origin,
            )?;
            let join_param = candidate.blocks[join_bb].params[0];
            val_subst.insert(scope.out_val, join_param);
        } else {
            candidate.blocks[cur_bb].term = old_term;
        }
    }

    // 5. Globally substitute every original `scope.out_val` -> `join_param` outside the single
    //    block that defines `scope.out_val` (safe because every scope immediately creates
    //    `fresh_out = Copy(scope.out_val)` inside its own defining/post-miss block!).
    if !val_subst.is_empty() {
        let mut defs_of_orig: BTreeMap<ValueId, RBlockId> = BTreeMap::new();
        for (bi, blk) in candidate.blocks.iter_enumerated() {
            for op in blk.all_ops() {
                if let Some(res) = op.result {
                    if val_subst.contains_key(&res) {
                        defs_of_orig.insert(res, bi);
                    }
                }
            }
        }
        // Also remember the single `post_miss_bb` for every `Invoke` scope (whose first op is
        // `fresh_out = Copy(scope.out_val)`) so we don't substitute that single `Copy`!
        let mut post_miss_copy_blocks: BTreeMap<ValueId, RBlockId> = BTreeMap::new();
        for (bi, blk) in candidate.blocks.iter_enumerated() {
            if let Some(first_op) = blk.plain_ops.first() {
                if let OpKind::Copy(src) = first_op.kind {
                    if val_subst.contains_key(&src) && defs_of_orig.get(&src) != Some(&bi) {
                        // Only skip if `bi` is the normal target of the block defining `src`.
                        if let Some(&def_bi) = defs_of_orig.get(&src) {
                            if matches!(
                                &candidate.blocks[def_bi].term,
                                RTerm::Invoke { normal, .. } if normal.block == bi
                            ) {
                                post_miss_copy_blocks.insert(src, bi);
                            }
                        }
                    }
                }
            }
        }

        for (bi, blk) in candidate.blocks.iter_enumerated_mut() {
            for (oi, op) in blk.plain_ops.iter_mut().enumerate() {
                op.kind.visit_values_mut(|v| {
                    if defs_of_orig.get(v) == Some(&bi) {
                        return;
                    }
                    if oi == 0 && post_miss_copy_blocks.get(v) == Some(&bi) {
                        return;
                    }
                    if let Some(&rep) = val_subst.get(v) {
                        *v = rep;
                    }
                });
            }
            if let Some(inv) = blk.invoke_op_mut() {
                inv.visit_values_mut(|v| {
                    if defs_of_orig.get(v) != Some(&bi) {
                        if let Some(&rep) = val_subst.get(v) {
                            *v = rep;
                        }
                    }
                });
            }
            blk.term.visit_values_mut(|v| {
                if defs_of_orig.get(v) != Some(&bi) {
                    if let Some(&rep) = val_subst.get(v) {
                        *v = rep;
                    }
                }
            });
        }
    }

    Some(())
}

enum ResolvedDep {
    Val {
        val: ValueId,
        ty: TypeId,
        ref_eq_only: bool,
    },
    BoxFields(ValueId, TypeId, Vec<SmallFieldPath>),
}

#[expect(
    clippy::too_many_arguments,
    reason = "materializes scope dependencies and emits sequential cache-hit checks"
)]
fn materialize_deps_and_checks(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    cur_bb: RBlockId,
    cache_arr: ValueId,
    sentinel_opt: Option<ValueId>,
    base_slot: u32,
    scope: &PlannedScope,
    hit_bb: RBlockId,
    miss_bb: RBlockId,
    origin: OriginId,
) -> Option<(Vec<ResolvedDep>, u32)> {
    let mut resolved_deps = Vec::with_capacity(scope.deps.len());
    for dep in &scope.deps {
        match dep {
            ScopeDep::Value(v) => {
                let ty = func.values[*v].ty;
                resolved_deps.push(ResolvedDep::Val {
                    val: *v,
                    ty,
                    ref_eq_only: false,
                });
            }
            ScopeDep::RetainedValue(v) => {
                let ty = func.values[*v].ty;
                resolved_deps.push(ResolvedDep::Val {
                    val: *v,
                    ty,
                    ref_eq_only: true,
                });
            }
            ScopeDep::CellLoad(cell) => {
                let ty = func.cells[*cell].ty;
                let loaded = func.push_value(ty, Carrier::Baseline, origin);
                func.blocks[cur_bb].plain_ops.push(Op {
                    result: Some(loaded),
                    origin,
                    kind: OpKind::CellLoad(*cell),
                });
                resolved_deps.push(ResolvedDep::Val {
                    val: loaded,
                    ty,
                    ref_eq_only: false,
                });
            }
            ScopeDep::BoxRefFields {
                box_handle,
                struct_ty,
                fields,
            } => {
                resolved_deps.push(ResolvedDep::BoxFields(
                    *box_handle,
                    *struct_ty,
                    fields.clone(),
                ));
            }
        }
    }

    let val_slot = base_slot + resolved_deps.len() as u32;

    if resolved_deps.is_empty() {
        let sentinel = sentinel_opt.unwrap_or_else(|| emit_sentinel_val(func, cur_bb, ids, origin));
        let prev = emit_slot_get(func, cur_bb, ids, cache_arr, val_slot, origin);
        let is_sent = emit_strict_eq(func, cur_bb, ids, prev, sentinel, origin);
        emit_branch_bool(func, cur_bb, ids, is_sent, miss_bb, hit_bb);
    } else {
        let mut chk_bb = cur_bb;
        for (j, rdep) in resolved_deps.iter().enumerate() {
            let dep_slot = base_slot + j as u32;
            let next_ok = if j + 1 < resolved_deps.len() {
                push_empty_block(func)
            } else {
                hit_bb
            };
            let ok = match rdep {
                ResolvedDep::Val {
                    val,
                    ref_eq_only: true,
                    ..
                } => {
                    emit_ref_eq_dep_check_from_slot(
                        func, ids, chk_bb, cache_arr, dep_slot, *val, next_ok, miss_bb, origin,
                    );
                    true
                }
                ResolvedDep::Val {
                    val,
                    ty,
                    ref_eq_only: false,
                } => emit_dep_check_from_slot(
                    func,
                    interns,
                    heap,
                    ids,
                    chk_bb,
                    cache_arr,
                    dep_slot,
                    sentinel_opt,
                    *val,
                    *ty,
                    next_ok,
                    miss_bb,
                    origin,
                ),
                ResolvedDep::BoxFields(bh, sty, fields) => {
                    let sentinel = sentinel_opt
                        .unwrap_or_else(|| emit_sentinel_val(func, chk_bb, ids, origin));
                    emit_boxref_fields_check_from_slot(
                        func, interns, heap, ids, chk_bb, cache_arr, dep_slot, sentinel, *bh, *sty,
                        fields, next_ok, miss_bb, origin,
                    )
                }
            };
            if !ok {
                return None;
            }
            chk_bb = next_ok;
        }
    }

    Some((resolved_deps, val_slot))
}

#[expect(
    clippy::too_many_arguments,
    reason = "emits dep+value slot writes with optional value-equality retention into join_bb"
)]
fn emit_store_and_join(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    store_bb: RBlockId,
    cache_arr: ValueId,
    sentinel_opt: Option<ValueId>,
    base_slot: u32,
    val_slot: u32,
    saved_deps: &[ValueId],
    scope: &PlannedScope,
    join_bb: RBlockId,
    origin: OriginId,
) -> Option<()> {
    // Emit `fresh_out = Copy(scope.out_val)` FIRST in `store_bb` so `post_miss_copy_blocks`
    // recognizes it cleanly for `Invoke` scopes as well as plain scopes.
    let fresh_out = func.push_value(scope.out_ty, Carrier::Baseline, origin);
    func.blocks[store_bb].plain_ops.push(Op {
        result: Some(fresh_out),
        origin,
        kind: OpKind::Copy(scope.out_val),
    });

    for (j, &stored_dep) in saved_deps.iter().enumerate() {
        let dep_slot = base_slot + j as u32;
        emit_slot_set(func, store_bb, ids, cache_arr, dep_slot, stored_dep, origin);
    }

    if scope.retain_if_equal {
        let sentinel =
            sentinel_opt.unwrap_or_else(|| emit_sentinel_val(func, store_bb, ids, origin));
        let prev_raw = emit_slot_get(func, store_bb, ids, cache_arr, val_slot, origin);
        let is_sent = emit_strict_eq(func, store_bb, ids, prev_raw, sentinel, origin);
        let store_new_bb = push_empty_block(func);
        let cmp_prev_bb = push_empty_block(func);
        let keep_prev_bb = push_empty_block(func);
        emit_branch_bool(func, store_bb, ids, is_sent, store_new_bb, cmp_prev_bb);

        let prev_val = emit_raw_from_js(func, cmp_prev_bb, ids, prev_raw, scope.out_ty, origin);
        if !emit_structural_eq(
            func,
            interns,
            heap,
            ids,
            cmp_prev_bb,
            scope.out_ty,
            prev_val,
            fresh_out,
            keep_prev_bb,
            store_new_bb,
            origin,
        ) {
            return None;
        }
        func.blocks[keep_prev_bb].term = RTerm::Goto(BlockTarget {
            block: join_bb,
            args: vec![prev_val],
        });

        let packed_new = emit_raw_to_js(func, store_new_bb, ids, fresh_out, origin);
        emit_slot_set(
            func,
            store_new_bb,
            ids,
            cache_arr,
            val_slot,
            packed_new,
            origin,
        );
        func.blocks[store_new_bb].term = RTerm::Goto(BlockTarget {
            block: join_bb,
            args: vec![fresh_out],
        });
    } else {
        let stored_val = if scope.use_raw_js {
            emit_raw_to_js(func, store_bb, ids, fresh_out, origin)
        } else {
            fresh_out
        };
        emit_slot_set(func, store_bb, ids, cache_arr, val_slot, stored_val, origin);
        func.blocks[store_bb].term = RTerm::Goto(BlockTarget {
            block: join_bb,
            args: vec![fresh_out],
        });
    }
    Some(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "emits cached slot read and jump into join_bb on cache hit"
)]
fn populate_hit_bb(
    func: &mut Func,
    ids: &SynthIds,
    hit_bb: RBlockId,
    cache_arr: ValueId,
    val_slot: u32,
    scope: &PlannedScope,
    join_bb: RBlockId,
    origin: OriginId,
) {
    let raw_cached = emit_slot_get(func, hit_bb, ids, cache_arr, val_slot, origin);
    let cached_val = if scope.use_raw_js {
        emit_raw_from_js(func, hit_bb, ids, raw_cached, scope.out_ty, origin)
    } else {
        emit_read_typed(func, hit_bb, ids, raw_cached, scope.out_ty, origin)
    };
    func.blocks[hit_bb].term = RTerm::Goto(BlockTarget {
        block: join_bb,
        args: vec![cached_val],
    });
}

impl ExtractedOp {
    fn origin(&self) -> OriginId {
        match self {
            Self::Plain(op) => op.origin,
            Self::Invoke { op, .. } => op.origin,
        }
    }
}

fn emit_miss_chain(func: &mut Func, start_bb: RBlockId, memo_ops: Vec<ExtractedOp>) -> RBlockId {
    let mut cur = start_bb;
    for item in memo_ops {
        match item {
            ExtractedOp::Plain(op) => {
                func.blocks[cur].plain_ops.push(op);
            }
            ExtractedOp::Invoke { op, unwind } => {
                let next = push_empty_block(func);
                func.blocks[cur].term = RTerm::Invoke {
                    op,
                    normal: BlockTarget::bare(next),
                    unwind,
                };
                cur = next;
            }
        }
    }
    cur
}

#[expect(
    clippy::too_many_arguments,
    reason = "emits unified plain/Invoke scope CFG preserving every unwind target and returning join_bb"
)]
fn emit_scope_cfg(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    cur_bb: RBlockId,
    cache_arr: ValueId,
    sentinel_opt: Option<ValueId>,
    base_slot: u32,
    scope: &PlannedScope,
    memo_ops: Vec<ExtractedOp>,
    join_goto: Option<BlockTarget>,
    origin: OriginId,
) -> Option<RBlockId> {
    let miss_bb = push_empty_block(func);
    let hit_bb = push_empty_block(func);
    let join_bb = push_empty_block(func);
    let join_param = func.push_value(scope.out_ty, Carrier::Baseline, origin);
    func.blocks[join_bb].params.push(join_param);
    if let Some(target) = join_goto {
        func.blocks[join_bb].term = RTerm::Goto(target);
    }

    let (resolved_deps, val_slot) = materialize_deps_and_checks(
        func,
        interns,
        heap,
        ids,
        cur_bb,
        cache_arr,
        sentinel_opt,
        base_slot,
        scope,
        hit_bb,
        miss_bb,
        origin,
    )?;

    // Save/pack every dependency value at the TOP of `miss_bb` BEFORE `memo_ops` runs, so if
    // `memo_ops` executes `OpKind::Move(dv)` on any dep, `store_bb` still writes the saved copy /
    // `RawToJs` handle without triggering `UseAfterMove`.
    let mut saved_deps: Vec<ValueId> = Vec::with_capacity(resolved_deps.len());
    for rdep in &resolved_deps {
        let stored_dep = match rdep {
            ResolvedDep::Val {
                val: dv, ty: dty, ..
            } => {
                if super::eq_synth::is_direct_strict_eq_slot_ty(&interns.types, *dty) {
                    let copied = func.push_value(*dty, Carrier::Baseline, origin);
                    func.blocks[miss_bb].plain_ops.push(Op {
                        result: Some(copied),
                        origin,
                        kind: OpKind::Copy(*dv),
                    });
                    copied
                } else {
                    emit_raw_to_js(func, miss_bb, ids, *dv, origin)
                }
            }
            ResolvedDep::BoxFields(bh, _, _) => {
                let bh_ty = func.values[*bh].ty;
                let copied = func.push_value(bh_ty, Carrier::Baseline, origin);
                func.blocks[miss_bb].plain_ops.push(Op {
                    result: Some(copied),
                    origin,
                    kind: OpKind::Copy(*bh),
                });
                copied
            }
        };
        saved_deps.push(stored_dep);
    }

    let store_bb = emit_miss_chain(func, miss_bb, memo_ops);
    emit_store_and_join(
        func,
        interns,
        heap,
        ids,
        store_bb,
        cache_arr,
        sentinel_opt,
        base_slot,
        val_slot,
        &saved_deps,
        scope,
        join_bb,
        origin,
    )?;
    populate_hit_bb(
        func, ids, hit_bb, cache_arr, val_slot, scope, join_bb, origin,
    );
    Some(join_bb)
}
