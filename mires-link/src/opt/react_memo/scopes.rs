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
//! - Commits every function transactionally via `try_rewrite_func_with_interns` /
//!   `try_run_plan_with_interns` (structural SSA verification) and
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
    BlockTarget, Carrier, CellId, Decision, Dominators, Func, Op, OpKind, PreAbi, Proj, RBlockId,
    RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};
use crate::opt::tx::{
    try_rewrite_func_with_interns, try_run_plan_with_interns, Evidence, TxOutcome,
};

use super::analysis::{
    eq_class_of, field_path_ty, is_raw_js_slot_storable, match_react_element_objlit,
    BoxRefReadSummary, C0Anchor, EqClass, FunctionReactAnalysis, ProgramReactFacts,
};
use super::common::{
    build_defs_and_uses, collect_host_mutations, is_cacheable_result_ty, is_host_handle_like,
    is_jsx_element_creation_call, is_mut_ref_or_mut_ptr, resolve_closure_fn_name,
    single_non_zst_field, DefsAndUses, SmallFieldPath,
};
use super::eq_synth::{
    emit_boxref_fields_check_from_slot, emit_branch_bool, emit_dep_check_from_slot,
    emit_raw_from_js, emit_raw_to_js, emit_read_typed, emit_ref_eq_dep_check_from_slot,
    emit_sentinel_val, emit_slot_get, emit_slot_set, emit_strict_eq, emit_structural_eq,
    ensure_synth_interns, push_empty_block, BoxRefFieldsDep, CacheSlot, EqPair, EqSynthCtx,
    EqTargets, SynthIds,
};
use super::mutable_box::BoxReadCheckCtx;
use super::read_only::{is_effectively_noop_drop, is_read_only_gc_result, ReadOnlyAuditEnv};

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
        let outcome = try_run_plan_with_interns(
            func_mut,
            interns,
            |func| {
                let du = super::common::build_defs_and_uses(func);
                let doms = crate::jir::repr::Dominators::of(func);
                let in_loop = super::common::blocks_in_loops(func);
                match super::analysis::inspect_memo_cache_anchors(
                    func, interns, &du, &doms, &in_loop,
                ) {
                    (Some(anchor), false) => Decision::Rewrite(anchor),
                    _ => Decision::Skip(()),
                }
            },
            |candidate, anchor| {
                remove_c0_anchor(candidate, &interns.types, anchor);
                (
                    (),
                    Evidence::StructuralOnly(
                        "strip unused React c(0) anchor; structural SSA transformation",
                    ),
                )
            },
        );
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
            let cleanup_outcome = try_rewrite_func_with_interns(
                func_mut,
                orig_interns,
                |candidate| {
                    cleanup_c0_cfg_and_params(candidate).then_some((
                        (),
                        Evidence::StructuralOnly(
                            "React c(0) pre-planning CFG/param cleanup; structural SSA transformation",
                        ),
                    ))
                },
            );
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
        let scopes = ScopePlanner::new(ScopePlanCtx {
            fn_name: &fn_name,
            func,
            interns: orig_interns,
            table,
            funcs,
            live,
            items,
            heap,
            facts,
            an: &an,
            anchor: work_anchor,
        })
        .plan();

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
            try_run_plan_with_interns(
                func_mut,
                &next_interns,
                |_| Decision::Rewrite(work_anchor),
                |candidate, anchor| {
                    remove_c0_anchor(candidate, &next_interns.types, anchor);
                    (
                        (),
                        Evidence::StructuralOnly(
                            "strip empty React c(0) anchor; structural SSA transformation",
                        ),
                    )
                },
            )
        } else {
            try_rewrite_func_with_interns(func_mut, &next_interns, |candidate| {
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
pub(super) fn cleanup_c0_cfg_and_params(func: &mut Func) -> bool {
    let mut changed_any = false;

    for _ in 0..10 {
        let folded_switch = fold_constant_switches(func);
        if folded_switch {
            changed_any = true;
        }
        if clear_unreachable_blocks(func) {
            changed_any = true;
        }
        if peel_trivial_block_params(func) {
            changed_any = true;
        } else if !folded_switch {
            break;
        }
    }
    if changed_any {
        crate::opt::dce::cleanup::compact_values(func);
    }
    changed_any
}

fn eval_const_tree_field<'a>(ct: &'a ConstTree, field_stack: &[u32]) -> Option<&'a ConstTree> {
    let mut cur = ct;
    for &fi in field_stack.iter().rev() {
        match cur {
            ConstTree::Aggregate(elems) => cur = elems.get(fi as usize)?,
            _ => return None,
        }
    }
    Some(cur)
}

fn resolve_const_discrim(
    func: &Func,
    defs0: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    single_cell_store: &BTreeMap<CellId, Option<ValueId>>,
    mutated_vals: &BTreeSet<ValueId>,
    mut v: ValueId,
) -> Option<u128> {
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
                                ConstTree::Variant { variant, .. } => Some(u128::from(variant.0)),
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
}

/// Folds constant `Switch` terminators (e.g. `match None { Some(sp) => ..., None => ... }`
/// in `extern_components!` prop builders) so dead branches become unreachable and their
/// merge-block params collapse to the single live value (`ObjLit`).
fn fold_constant_switches(func: &mut Func) -> bool {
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
                } if !matches!(glue, DropGlue::None) => {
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
            if let Some(val) =
                resolve_const_discrim(func, &defs0, &single_cell_store, &mutated_vals, *scrut)
            {
                let target = cases
                    .iter()
                    .find(|c| c.value == val)
                    .map_or_else(|| default.clone(), |c| c.target.clone());
                switch_rewrites.push((bi, target));
            }
        }
    }
    if switch_rewrites.is_empty() {
        return false;
    }
    for (bi, target) in switch_rewrites {
        func.blocks[bi].term = RTerm::Goto(target);
    }
    true
}

fn clear_unreachable_blocks(func: &mut Func) -> bool {
    let doms0 = crate::jir::repr::Dominators::of(func);
    let mut cleared = false;
    for (bi, blk) in func.blocks.iter_enumerated_mut() {
        if !doms0.is_reachable(bi)
            && (!blk.params.is_empty()
                || !blk.plain_ops.is_empty()
                || !matches!(blk.term, RTerm::Unreachable))
        {
            blk.params.clear();
            blk.plain_ops.clear();
            blk.term = RTerm::Unreachable;
            cleared = true;
        }
    }
    cleared
}

fn peel_trivial_block_params(func: &mut Func) -> bool {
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
    let mut incoming: BTreeMap<(RBlockId, usize), Vec<ValueId>> = BTreeMap::new();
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
            for (pos, &arg) in t.args.iter().enumerate() {
                edge_use_count[arg] = edge_use_count[arg].saturating_add(1);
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
        return false;
    }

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
    true
}

fn remove_c0_anchor(func: &mut Func, types: &TypeTable, anchor: C0Anchor) {
    let op = &mut func.blocks[anchor.block].plain_ops[anchor.op_idx];
    if let Some(res) = op.result {
        let width = types
            .get(func.values[res].ty)
            .and_then(|d| d.layout.size())
            .and_then(|s| u8::try_from(s).ok())
            .and_then(mires_object::jir::types::IntWidth::from_bytes)
            .unwrap_or(mires_object::jir::types::IntWidth::W32);
        op.kind = OpKind::Const(ConstTree::Scalar { bits: 0, width });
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

/// Read-only whole-program & per-function inputs shared across scope planning and backward slicing.
struct ScopePlanCtx<'a> {
    fn_name: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &'a BTreeSet<JsName>,
    items: &'a ItemIndex,
    heap: &'a HeapPlan,
    facts: &'a ProgramReactFacts,
    an: &'a FunctionReactAnalysis,
    anchor: C0Anchor,
}

/// Precomputed per-function cell store/use/mutation/drop and move locations used by scope slicing.
struct FunctionCellFacts {
    move_locs: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    cell_stores: IndexVec<CellId, Vec<(RBlockId, usize, ValueId)>>,
    cell_uses: IndexVec<CellId, Vec<(RBlockId, usize)>>,
    /// Combined Rust-level and JS host-handle mutation locations per cell.
    cell_mut_locs: IndexVec<CellId, Vec<(RBlockId, usize)>>,
    /// Rust-level cell mutations only (for [`is_fresh_obj_lit_val`], which checks that a cell
    /// holding a fresh `ObjLit` was not Rust-overwritten).
    cell_rust_mut_locs: IndexVec<CellId, Vec<(RBlockId, usize)>>,
    val_mut_locs: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    val_mut_fields: BTreeMap<ValueId, BTreeSet<u32>>,
    cell_has_real_drop: IndexVec<CellId, bool>,
}

impl FunctionCellFacts {
    fn collect(
        func: &Func,
        interns: &Interns,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        items: &ItemIndex,
        heap: &HeapPlan,
        program_facts: &ProgramReactFacts,
    ) -> Self {
        let n_cells = func.cells.len();
        let n_vals = func.values.len();
        let mut facts = Self {
            move_locs: IndexVec::from_elem(Vec::new(), n_vals),
            cell_stores: IndexVec::from_elem(Vec::new(), n_cells),
            cell_uses: IndexVec::from_elem(Vec::new(), n_cells),
            cell_mut_locs: IndexVec::from_elem(Vec::new(), n_cells),
            cell_rust_mut_locs: IndexVec::from_elem(Vec::new(), n_cells),
            val_mut_locs: IndexVec::from_elem(Vec::new(), n_vals),
            val_mut_fields: BTreeMap::new(),
            cell_has_real_drop: IndexVec::from_elem(false, n_cells),
        };
        for (bi, block) in func.blocks.iter_enumerated() {
            for (oi, op) in block.plain_ops.iter().enumerate() {
                if let OpKind::Move(src) = op.kind {
                    facts.move_locs[src].push((bi, oi));
                }
                facts.record_op((bi, oi), op, func, interns, funcs, heap);
            }
            if let Some(inv) = block.invoke_op() {
                facts.record_op((bi, block.plain_ops.len()), inv, func, interns, funcs, heap);
            }
        }
        let host_muts = collect_host_mutations(
            func,
            interns,
            items,
            &program_facts.host_args_readonly,
            &program_facts.produces_jsx,
        );
        for (v, locs) in host_muts.val_mut_locs.iter_enumerated() {
            for &loc in locs {
                if !facts.val_mut_locs[v].contains(&loc) {
                    facts.val_mut_locs[v].push(loc);
                }
            }
        }
        for (c, locs) in host_muts.cell_mut_locs.iter_enumerated() {
            for &loc in locs {
                if !facts.cell_mut_locs[c].contains(&loc) {
                    facts.cell_mut_locs[c].push(loc);
                }
            }
        }
        facts.val_mut_fields = host_muts.val_mut_fields;
        facts
    }

    fn record_op(
        &mut self,
        (bi, oi): (RBlockId, usize),
        op: &Op,
        func: &Func,
        interns: &Interns,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        heap: &HeapPlan,
    ) {
        match &op.kind {
            OpKind::CellStore { cell, v } => {
                self.cell_stores[*cell].push((bi, oi, *v));
                self.cell_uses[*cell].push((bi, oi));
            }
            OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                self.val_mut_locs[*base].push((bi, oi));
            }
            OpKind::CellLoad(cell) => {
                self.cell_uses[*cell].push((bi, oi));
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
                self.cell_uses[*cell].push((bi, oi));
                if *mutable
                    || !super::common::is_deeply_freeze_for_memo_elision(
                        &interns.types,
                        func.cells[*cell].ty,
                        8,
                    )
                {
                    self.cell_mut_locs[*cell].push((bi, oi));
                    self.cell_rust_mut_locs[*cell].push((bi, oi));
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
                self.val_mut_locs[*v].push((bi, oi));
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
                self.cell_has_real_drop[*cell] = true;
            }
            _ => {}
        }
    }
}

/// Plans non-overlapping memo scopes across every non-loop block dominated by `anchor.block`.
struct ScopePlanner<'a> {
    ctx: ScopePlanCtx<'a>,
    cell_facts: FunctionCellFacts,
    block_order: Vec<RBlockId>,
    rpo_rank: IndexVec<RBlockId, usize>,
    claimed: BTreeSet<(RBlockId, usize)>,
    all_scopes: Vec<Option<PlannedScope>>,
    scope_output_vals: BTreeSet<ValueId>,
    retained_scope_outputs: BTreeMap<ValueId, (RBlockId, usize)>,
    scope_dep_map: BTreeMap<ValueId, Vec<ScopeDep>>,
    out_val_to_scope_idx: BTreeMap<ValueId, usize>,
}

impl<'a> ScopePlanner<'a> {
    fn new(ctx: ScopePlanCtx<'a>) -> Self {
        let block_order = rpo_blocks(ctx.func);
        let mut rpo_rank: IndexVec<RBlockId, usize> =
            IndexVec::from_elem(usize::MAX, ctx.func.blocks.len());
        for (rank, &bi) in block_order.iter().enumerate() {
            rpo_rank[bi] = rank;
        }
        let cell_facts = FunctionCellFacts::collect(
            ctx.func,
            ctx.interns,
            ctx.funcs,
            ctx.items,
            ctx.heap,
            ctx.facts,
        );
        Self {
            ctx,
            cell_facts,
            block_order,
            rpo_rank,
            claimed: BTreeSet::new(),
            all_scopes: Vec::new(),
            scope_output_vals: BTreeSet::new(),
            retained_scope_outputs: BTreeMap::new(),
            scope_dep_map: BTreeMap::new(),
            out_val_to_scope_idx: BTreeMap::new(),
        }
    }

    fn plan(mut self) -> Vec<PlannedScope> {
        let block_order = std::mem::take(&mut self.block_order);
        for bi in block_order {
            self.plan_block(bi);
        }
        let mut planned: Vec<PlannedScope> = self
            .all_scopes
            .iter_mut()
            .filter_map(Option::take)
            .collect();
        self.upgrade_retained_deps(&mut planned);
        planned
    }

    fn plan_block(&mut self, bi: RBlockId) {
        let ctx = &self.ctx;
        if ctx.an.in_loop[bi.0 as usize] || !ctx.an.doms.dominates(ctx.anchor.block, bi) {
            return;
        }
        let block = &ctx.func.blocks[bi];
        let start_min = if bi == ctx.anchor.block {
            ctx.anchor.op_idx + 1
        } else {
            0
        };
        let has_invoke = block.invoke_op().is_some();
        let max_oi = block.plain_ops.len() + usize::from(has_invoke);
        if start_min >= max_oi {
            return;
        }

        for oi in start_min..max_oi {
            self.try_plan_anchor_op(bi, oi);
        }
    }

    fn try_plan_anchor_op(&mut self, bi: RBlockId, oi: usize) {
        if self.claimed.contains(&(bi, oi)) {
            return;
        }
        let block = &self.ctx.func.blocks[bi];
        let is_invoke = oi == block.plain_ops.len();
        let op = if is_invoke {
            let Some(inv) = block.invoke_op() else {
                return;
            };
            // Keep invoke-anchor handling clean: require `normal.args` empty (the invoke
            // result is an SSA `ValueId`, not passed as a block param on `normal`!).
            if let RTerm::Invoke { normal, .. } = &block.term {
                if !normal.args.is_empty() {
                    return;
                }
            }
            inv
        } else {
            &block.plain_ops[oi]
        };

        let Some(out_val) = op.result else {
            return;
        };
        if !self.cell_facts.val_mut_locs[out_val].is_empty()
            || self.cell_facts.val_mut_fields.contains_key(&out_val)
            || self.ctx.an.mutable_box.vals[out_val]
        {
            return;
        }
        let Some(kind) = self.classify_scope_root(op, bi, oi) else {
            return;
        };

        let types = &self.ctx.interns.types;
        let out_ty = self.ctx.func.values[out_val].ty;
        let (use_raw_js, cacheable) = if is_cacheable_result_ty(types, out_ty) {
            (false, true)
        } else if is_raw_js_slot_storable(types, self.ctx.heap, out_ty)
            && is_read_only_gc_result(
                ReadOnlyAuditEnv {
                    table: self.ctx.table,
                    funcs: self.ctx.funcs,
                    live: self.ctx.live,
                    items: self.ctx.items,
                    render_pure: &self.ctx.facts.render_pure,
                    heap: Some(self.ctx.heap),
                },
                self.ctx.fn_name,
                out_val,
            )
        {
            (true, true)
        } else {
            (false, false)
        };
        if !cacheable {
            return;
        }

        let Ok((mut slice_ops, mut deps)) = ScopeSliceBuilder::new(
            &self.ctx,
            &self.cell_facts,
            &self.claimed,
            &self.scope_output_vals,
            (bi, oi, is_invoke),
        )
        .build() else {
            return;
        };

        if deps.len() > MAX_SCOPE_DEPS {
            return;
        }

        let slice_has_work = slice_ops.iter().any(|&(sbi, soi)| {
            self.ctx.func.blocks[sbi]
                .op(soi)
                .is_some_and(|sop| self.op_is_worth_memoizing(sop, sbi, soi))
        });
        if !slice_has_work {
            return;
        }

        // Parent JSX absorption: merge single-use dominating child JSX scopes when they
        // collapse to identical or 0-dep dependency sets.
        if kind == ScopeKind::Jsx {
            self.absorb_matching_child_jsx_scopes(bi, &mut slice_ops, &mut deps);
        }

        // Sort `slice_ops` in topological (RPO block rank, op index) order.
        slice_ops.sort_by_key(|&(b, o)| (self.rpo_rank[b], o));
        slice_ops.dedup();

        // Enable structural value-equality output retention on non-JSX derived collections /
        // strings / structs when the result feeds downstream ops and doesn't observe capacity.
        let out_eq = eq_class_of(self.ctx.interns, self.ctx.heap, out_ty);
        let retain_if_equal = kind == ScopeKind::Derived
            && use_raw_js
            && matches!(
                out_eq,
                EqClass::NativeString | EqClass::NativeVec(_) | EqClass::Structural
            )
            && !self.ctx.facts.reads_capacity.contains(self.ctx.fn_name)
            && (!self.ctx.an.du.uses[out_val].is_empty() || self.ctx.an.du.term_uses[out_val]);

        for &loc in &slice_ops {
            self.claimed.insert(loc);
        }

        let scope_idx = self.all_scopes.len();
        self.scope_output_vals.insert(out_val);
        if retain_if_equal {
            self.retained_scope_outputs.insert(out_val, (bi, oi));
        }
        self.scope_dep_map.insert(out_val, deps.clone());
        self.out_val_to_scope_idx.insert(out_val, scope_idx);
        self.all_scopes.push(Some(PlannedScope {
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

    fn box_read_check_ctx(&self) -> BoxReadCheckCtx<'a> {
        let ctx = &self.ctx;
        BoxReadCheckCtx {
            func: ctx.func,
            interns: ctx.interns,
            items: ctx.items,
            mb_facts: &ctx.facts.mutable_box,
            du: &ctx.an.du,
            stable_values: Some(&ctx.an.stable_values),
        }
    }

    fn classify_scope_root(&self, op: &Op, bi: RBlockId, oi: usize) -> Option<ScopeKind> {
        let ctx = &self.ctx;
        if ctx
            .an
            .mutable_box
            .op_reads_mutable_host_box(op, &self.box_read_check_ctx())
        {
            return None;
        }
        if ctx.an.jsx_ops.contains(&(bi, oi)) {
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
        if let Some(intr) = call_host_intrinsic(op, ctx.interns) {
            return match intr {
                HostIntrinsic::BoxNew if args.len() == 1 => {
                    let res = op.result?;
                    (!ctx.an.mutable_box.vals[res] && self.is_immutable_box_alloc(res))
                        .then_some(ScopeKind::BoxAlloc)
                }
                HostIntrinsic::BoxRef if args.len() == 2 => {
                    let clos = args[1];
                    let clos_fn =
                        resolve_closure_fn_name(ctx.func.values[clos].ty, ctx.interns, ctx.items)?;
                    if ctx.facts.arg_mut_pure.contains(&clos_fn) {
                        if ctx.facts.produces_jsx.contains(&clos_fn) {
                            Some(ScopeKind::Jsx)
                        } else if ctx.facts.nontrivial_fn.contains(&clos_fn) {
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
        let cname = JsName::new(ctx.interns.str(*link_name)?.to_owned());
        if ctx.facts.render_pure.contains(&cname) && ctx.facts.nontrivial_fn.contains(&cname) {
            // Defer single-use cheap scalar decodes (`export_decode_prop::<u32>`) so they absorb into
            // their consuming JSX/Derived scope (saving a slot and skipping the decode on hit).
            if let Some(res) = op.result {
                let res_ty = ctx.func.values[res].ty;
                let is_single_use_in_block = !ctx.an.du.term_uses[res]
                    && ctx.an.du.uses[res].len() == 1
                    && ctx.an.du.uses[res][0].0 == bi;
                if is_single_use_in_block && is_cacheable_result_ty(&ctx.interns.types, res_ty) {
                    let use_oi = ctx.an.du.uses[res][0].1;
                    let use_op = if use_oi == ctx.func.blocks[bi].plain_ops.len() {
                        ctx.func.blocks[bi].invoke_op().map(|inv| &**inv)
                    } else {
                        ctx.func.blocks[bi].plain_ops.get(use_oi)
                    };
                    if let Some(uop) = use_op {
                        if self.classify_scope_root(uop, bi, use_oi).is_some() {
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

    fn op_is_worth_memoizing(&self, op: &Op, bi: RBlockId, oi: usize) -> bool {
        let ctx = &self.ctx;
        if ctx.an.jsx_ops.contains(&(bi, oi))
            || is_jsx_element_creation_call(op, ctx.interns)
            || match_react_element_objlit(op, ctx.func, ctx.interns, &ctx.an.du.defs).is_some()
        {
            return true;
        }
        if let Some(intr) = call_host_intrinsic(op, ctx.interns) {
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
            if let Some(cname) = ctx.interns.str(*link_name) {
                let jn = JsName::new(cname.to_owned());
                return ctx.facts.nontrivial_fn.contains(&jn)
                    || ctx.facts.produces_jsx.contains(&jn);
            }
        }
        false
    }

    /// Absorbs single-use child JSX scopes along the same linear chain into a parent JSX scope when
    /// they collapse to identical or 0-dep dependency sets.
    fn absorb_matching_child_jsx_scopes(
        &mut self,
        bi: RBlockId,
        parent_slice_ops: &mut Vec<(RBlockId, usize)>,
        parent_deps: &mut Vec<ScopeDep>,
    ) {
        let ctx = &self.ctx;
        loop {
            let mut absorbed_any = false;
            let current_deps = parent_deps.clone();
            for dep in &current_deps {
                let ScopeDep::Value(child_val) = *dep else {
                    continue;
                };
                let Some(&child_idx) = self.out_val_to_scope_idx.get(&child_val) else {
                    continue;
                };
                let Some(child_ref) = self.all_scopes[child_idx].as_ref() else {
                    continue;
                };
                if child_ref.retain_if_equal {
                    continue;
                }
                if !ctx
                    .an
                    .doms
                    .dominates(ctx.anchor.block, child_ref.anchor_block)
                    || !ctx.an.doms.dominates(child_ref.anchor_block, bi)
                {
                    continue;
                }
                if child_ref.anchor_is_invoke {
                    let bare = matches!(
                        &ctx.func.blocks[child_ref.anchor_block].term,
                        RTerm::Invoke { normal, unwind, .. }
                            if normal.args.is_empty() && unwind.args.is_empty()
                    );
                    if !bare {
                        continue;
                    }
                }
                let Some(child_deps) = self.scope_dep_map.get(&child_val) else {
                    continue;
                };
                let single_parent_use = !ctx.an.du.term_uses[child_val]
                    && ctx.an.du.uses[child_val]
                        .iter()
                        .all(|loc| parent_slice_ops.contains(loc));
                if !single_parent_use {
                    continue;
                }
                let parent_only_child =
                    parent_deps.len() == 1 && parent_deps[0] == ScopeDep::Value(child_val);
                let all_deps_zero_dep_children = child_deps.is_empty()
                    && parent_deps.iter().all(|d| match d {
                        ScopeDep::Value(v) => self.scope_dep_map.get(v).is_some_and(Vec::is_empty),
                        _ => false,
                    });
                if !parent_only_child && !all_deps_zero_dep_children {
                    continue;
                }
                if let Some(child_scope) = self.all_scopes[child_idx].take() {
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

    fn upgrade_retained_deps(&self, planned: &mut [PlannedScope]) {
        if self.retained_scope_outputs.is_empty() {
            return;
        }
        let ctx = &self.ctx;
        for scope in planned {
            let c_bb = scope.anchor_block;
            let c_oi = scope.anchor_oi;
            for dep in &mut scope.deps {
                if let ScopeDep::Value(v) = *dep {
                    if !matches!(
                        eq_class_of(ctx.interns, ctx.heap, ctx.func.values[v].ty),
                        EqClass::NativeVec(_) | EqClass::Structural | EqClass::NativeString
                    ) {
                        continue;
                    }
                    if let Some((p_bb, p_oi)) = self.resolve_retained_producer(v) {
                        let strictly_precedes =
                            ctx.an.doms.dominates(p_bb, c_bb) && (p_bb != c_bb || p_oi < c_oi);
                        if strictly_precedes && post_dominates_returns(ctx.func, p_bb, c_bb) {
                            *dep = ScopeDep::RetainedValue(v);
                        }
                    }
                }
            }
        }
    }

    /// Resolves `val` back to a `retain_if_equal` scope output through immutable copies/casts/field
    /// projections, failing closed if any value along the chain is mutated or stored in a mutated cell.
    fn resolve_retained_producer(&self, start: ValueId) -> Option<(RBlockId, usize)> {
        let func = self.ctx.func;
        let du = &self.ctx.an.du;
        let mut cur = start;
        for _ in 0..8 {
            if !self.cell_facts.val_mut_locs[cur].is_empty() {
                return None;
            }
            let stored_in_mut_cell = du.uses[cur].iter().any(|&(ubi, uoi)| {
                matches!(
                    func.blocks[ubi].op(uoi).map(|op| &op.kind),
                    Some(OpKind::CellStore { cell, v })
                        if *v == cur && !self.cell_facts.cell_mut_locs[*cell].is_empty()
                )
            });
            if stored_in_mut_cell {
                return None;
            }
            if let Some(&loc) = self.retained_scope_outputs.get(&cur) {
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

    /// Returns `true` iff the 1-arg `HostIntrinsic::BoxNew` producing `start` is never observed
    /// reaching `BoxMut`, `BoxTake`, `BoxDrop`, `BoxAlive`, 2-arg `BoxNew` (`box_replace`), or a
    /// `PropSet` onto a non-fresh-`ObjLit` host object (such as `use_ref`'s `ref.current = box`).
    ///
    /// Caching a mutated, taken, dropped, or externally-mutably-stored `HostBox` in a `c(N)` slot
    /// is unsound because subsequent renders would alias the modified/destroyed box from render 1.
    fn is_immutable_box_alloc(&self, start: ValueId) -> bool {
        let audit = BoxAllocImmutabilityAudit {
            table: self.ctx.table,
            funcs: self.ctx.funcs,
        };
        audit.check_value(
            BoxAllocFnView {
                func: self.ctx.func,
                interns: self.ctx.interns,
                du: &self.ctx.an.du,
                cell_facts: Some(&self.cell_facts),
                doms: &self.ctx.an.doms,
            },
            start,
            3,
        )
    }
}

struct BoxAllocImmutabilityAudit<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
}

#[derive(Clone, Copy)]
struct BoxAllocFnView<'a> {
    func: &'a Func,
    interns: &'a Interns,
    du: &'a DefsAndUses,
    cell_facts: Option<&'a FunctionCellFacts>,
    doms: &'a Dominators,
}

struct BoxAllocWalk<'a> {
    audit: &'a BoxAllocImmutabilityAudit<'a>,
    view: BoxAllocFnView<'a>,
    depth: u8,
    seen_vals: BTreeSet<ValueId>,
    seen_cells: BTreeSet<CellId>,
    work: Vec<ValueId>,
}

impl BoxAllocImmutabilityAudit<'_> {
    fn check_value(&self, view: BoxAllocFnView<'_>, start: ValueId, depth: u8) -> bool {
        let mut walk = BoxAllocWalk {
            audit: self,
            view,
            depth,
            seen_vals: BTreeSet::from([start]),
            seen_cells: BTreeSet::new(),
            work: vec![start],
        };
        walk.run()
    }
}

impl BoxAllocWalk<'_> {
    fn run(&mut self) -> bool {
        const MAX_VISITED: usize = 256;
        while let Some(cur) = self.work.pop() {
            if self.seen_vals.len() + self.seen_cells.len() > MAX_VISITED {
                return false;
            }
            if self.view.du.term_uses[cur] {
                enqueue_block_param_targets(
                    self.view.func,
                    self.view.doms,
                    cur,
                    &mut self.seen_vals,
                    &mut self.work,
                );
            }
            for &(ubi, uoi) in &self.view.du.uses[cur] {
                if !self.view.doms.is_reachable(ubi) {
                    continue;
                }
                let Some(uop) = self.view.func.blocks[ubi].op(uoi) else {
                    return false;
                };
                if !self.step_use(cur, uop) {
                    return false;
                }
            }
        }
        true
    }

    fn enqueue_val(&mut self, v: ValueId) {
        if self.seen_vals.insert(v) {
            self.work.push(v);
        }
    }

    fn step_use(&mut self, cur: ValueId, uop: &Op) -> bool {
        match &uop.kind {
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Cast { .. }
            | OpKind::Aggregate { .. }
            | OpKind::Field { .. }
            | OpKind::Deref(_) => {
                if let Some(res) = uop.result {
                    self.enqueue_val(res);
                }
                true
            }
            OpKind::SetField { base, v, .. } if *v == cur => {
                self.enqueue_val(*base);
                true
            }
            OpKind::BorrowView {
                root: Root::Value(base),
                ..
            }
            | OpKind::RawView {
                root: Root::Value(base),
                ..
            } if *base == cur => {
                if let Some(res) = uop.result {
                    self.enqueue_val(res);
                }
                true
            }
            OpKind::CellStore { cell, v } if *v == cur => {
                enqueue_cell_reads(
                    self.view.func,
                    self.view.doms,
                    self.view.cell_facts,
                    *cell,
                    &mut self.seen_cells,
                    &mut self.seen_vals,
                    &mut self.work,
                );
                true
            }
            OpKind::StoreThrough { ptr, v } if *v == cur => {
                if let Some((pbi, poi)) = self.view.du.defs[*ptr] {
                    if let Some(
                        OpKind::BorrowView {
                            root: Root::Cell(cell),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(cell),
                            ..
                        },
                    ) = self.view.func.blocks[pbi].op(poi).map(|op| &op.kind)
                    {
                        enqueue_cell_reads(
                            self.view.func,
                            self.view.doms,
                            self.view.cell_facts,
                            *cell,
                            &mut self.seen_cells,
                            &mut self.seen_vals,
                            &mut self.work,
                        );
                    }
                }
                true
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => self.step_call_use(cur, uop, callee, args, semantic),
            _ => true,
        }
    }

    fn step_call_use(
        &mut self,
        cur: ValueId,
        uop: &Op,
        callee: &RCallee,
        args: &[ValueId],
        semantic: &CallSemantic,
    ) -> bool {
        if let Some(intr) = call_host_intrinsic(uop, self.view.interns) {
            return match intr {
                HostIntrinsic::BoxMut
                | HostIntrinsic::BoxTake
                | HostIntrinsic::BoxDrop
                | HostIntrinsic::BoxAlive => false,
                HostIntrinsic::BoxNew if args.len() != 1 => false,
                HostIntrinsic::PropSet if args.len() == 3 && args[2] == cur => {
                    is_fresh_obj_lit_val(
                        self.view.func,
                        self.view.interns,
                        self.view.du,
                        self.view.cell_facts,
                        args[0],
                    )
                }
                HostIntrinsic::Erase
                | HostIntrinsic::Read
                | HostIntrinsic::RawToJs
                | HostIntrinsic::RawFromJs => {
                    if let Some(res) = uop.result {
                        self.enqueue_val(res);
                    }
                    true
                }
                _ => true,
            };
        }
        if self.depth == 0 || !matches!(semantic, CallSemantic::Ordinary) {
            return true;
        }
        let RCallee::Direct { link_name, .. } = callee else {
            return true;
        };
        let Some(cname_str) = self.view.interns.str(*link_name) else {
            return true;
        };
        let cname = JsName::new(cname_str.to_owned());
        let (Some(Ok(callee_fn)), Some(callee_interns)) = (
            self.audit.funcs.get(&cname),
            self.audit.table.get(&cname).and_then(|it| it.jir.interns()),
        ) else {
            return true;
        };
        let mut callee_cache = None;
        for (arg_idx, &arg) in args.iter().enumerate() {
            if arg != cur {
                continue;
            }
            let Some(&param) = callee_fn.params().get(arg_idx) else {
                continue;
            };
            let (cdu, cdoms) = callee_cache
                .get_or_insert_with(|| (build_defs_and_uses(callee_fn), Dominators::of(callee_fn)));
            if !self.audit.check_value(
                BoxAllocFnView {
                    func: callee_fn,
                    interns: callee_interns,
                    du: cdu,
                    cell_facts: None,
                    doms: cdoms,
                },
                param,
                self.depth - 1,
            ) {
                return false;
            }
        }
        true
    }
}

fn enqueue_block_param_targets(
    func: &Func,
    doms: &Dominators,
    cur: ValueId,
    seen_vals: &mut BTreeSet<ValueId>,
    work: &mut Vec<ValueId>,
) {
    for (tbi, tblk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(tbi) {
            continue;
        }
        tblk.term.for_each_target(|t| {
            for (pos, &arg) in t.args.iter().enumerate() {
                if arg == cur {
                    if let Some(&param) = func.blocks[t.block].params.get(pos) {
                        if seen_vals.insert(param) {
                            work.push(param);
                        }
                    }
                }
            }
        });
    }
}

fn enqueue_cell_reads(
    func: &Func,
    doms: &Dominators,
    cell_facts: Option<&FunctionCellFacts>,
    cell: CellId,
    seen_cells: &mut BTreeSet<CellId>,
    seen_vals: &mut BTreeSet<ValueId>,
    work: &mut Vec<ValueId>,
) {
    if !seen_cells.insert(cell) {
        return;
    }
    let mut inspect = |op: &Op| {
        let reads_cell = matches!(
            &op.kind,
            OpKind::CellLoad(c)
                | OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } if *c == cell
        );
        if reads_cell {
            if let Some(res) = op.result {
                if seen_vals.insert(res) {
                    work.push(res);
                }
            }
        }
    };
    if let Some(cf) = cell_facts {
        for &(cbi, coi) in &cf.cell_uses[cell] {
            if doms.is_reachable(cbi) {
                if let Some(op) = func.blocks[cbi].op(coi) {
                    inspect(op);
                }
            }
        }
    } else {
        for (cbi, cblk) in func.blocks.iter_enumerated() {
            if doms.is_reachable(cbi) {
                for op in cblk.all_ops() {
                    inspect(op);
                }
            }
        }
    }
}

/// Returns `true` iff `target` traces back exclusively to a fresh `HostIntrinsic::ObjLit`
/// (e.g. a JSX props object) through transparent wrappers and single-write stack cells.
fn is_fresh_obj_lit_val(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    cell_facts: Option<&FunctionCellFacts>,
    mut cur: ValueId,
) -> bool {
    for _ in 0..12 {
        let Some((bi, oi)) = du.defs[cur] else {
            return false;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => cur = *s,
            OpKind::Aggregate { fields, .. } => {
                let Some((fi, _)) = single_non_zst_field(&interns.types, func.values[cur].ty)
                else {
                    return false;
                };
                let Some(&fv) = fields.get(fi as usize) else {
                    return false;
                };
                cur = fv;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                if single_non_zst_field(&interns.types, func.values[*base].ty).map(|(f, _)| f)
                    != Some(*field)
                {
                    return false;
                }
                cur = *base;
            }
            OpKind::CellLoad(cell) => {
                let Some(cf) = cell_facts else {
                    return false;
                };
                if cf.cell_stores[*cell].len() != 1 || !cf.cell_rust_mut_locs[*cell].is_empty() {
                    return false;
                }
                cur = cf.cell_stores[*cell][0].2;
            }
            OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                Some(HostIntrinsic::ObjLit) => return true,
                Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                    cur = args[0];
                }
                _ => return false,
            },
            _ => return false,
        }
    }
    false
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

/// Stateful backward-slice builder collecting the exclusive single-use pure slice across
/// dominating non-loop blocks ending at `(bi, anchor_oi)` and its exact reactive dependencies.
struct ScopeSliceBuilder<'a> {
    ctx: &'a ScopePlanCtx<'a>,
    cell_facts: &'a FunctionCellFacts,
    claimed: &'a BTreeSet<(RBlockId, usize)>,
    scope_output_vals: &'a BTreeSet<ValueId>,
    bi: RBlockId,
    anchor_oi: usize,
    anchor_is_invoke: bool,
    /// Tracks ALL `(block, op_idx)` inside the scope (including `(bi, anchor_oi)` for
    /// use-containment checks).
    slice_set: BTreeSet<(RBlockId, usize)>,
    local_cells_in_slice: BTreeSet<CellId>,
    dep_set: BTreeSet<ScopeDep>,
    worklist: Vec<ValueId>,
    visited_vals: BTreeSet<ValueId>,
    deferred_multi_use: BTreeSet<ValueId>,
    finalized_external: BTreeSet<ValueId>,
}

impl<'a> ScopeSliceBuilder<'a> {
    fn new(
        ctx: &'a ScopePlanCtx<'a>,
        cell_facts: &'a FunctionCellFacts,
        claimed: &'a BTreeSet<(RBlockId, usize)>,
        scope_output_vals: &'a BTreeSet<ValueId>,
        (bi, anchor_oi, anchor_is_invoke): (RBlockId, usize, bool),
    ) -> Self {
        Self {
            ctx,
            cell_facts,
            claimed,
            scope_output_vals,
            bi,
            anchor_oi,
            anchor_is_invoke,
            slice_set: BTreeSet::from([(bi, anchor_oi)]),
            local_cells_in_slice: BTreeSet::new(),
            dep_set: BTreeSet::new(),
            worklist: Vec::new(),
            visited_vals: BTreeSet::new(),
            deferred_multi_use: BTreeSet::new(),
            finalized_external: BTreeSet::new(),
        }
    }

    fn build(mut self) -> Result<SliceAndDeps, &'static str> {
        let anchor_op = if self.anchor_is_invoke {
            self.ctx.func.blocks[self.bi]
                .invoke_op()
                .ok_or("no-invoke")?
        } else {
            &self.ctx.func.blocks[self.bi].plain_ops[self.anchor_oi]
        };
        self.seed_anchor(anchor_op);

        loop {
            while let Some(v) = self.worklist.pop() {
                self.process_value(v)?;
            }
            if !self.drain_deferred_multi_use() {
                break;
            }
        }

        self.verify_safety()?;
        let slice_ops: Vec<(RBlockId, usize)> = self.slice_set.into_iter().collect();
        Ok((slice_ops, self.dep_set.into_iter().collect()))
    }

    fn is_in_slice_window(&self, b: RBlockId, o: usize) -> bool {
        let ctx = self.ctx;
        if ctx.an.in_loop[b.0 as usize]
            || !ctx.an.doms.dominates(ctx.anchor.block, b)
            || !ctx.an.doms.dominates(b, self.bi)
        {
            return false;
        }
        if b == ctx.anchor.block && o <= ctx.anchor.op_idx {
            return false;
        }
        if b == self.bi {
            o < self.anchor_oi
        } else {
            let blk = &ctx.func.blocks[b];
            o < blk.plain_ops.len() || (o == blk.plain_ops.len() && blk.invoke_op().is_some())
        }
    }

    fn seed_anchor(&mut self, anchor_op: &Op) {
        let ctx = self.ctx;
        if let Some((box_handle, struct_ty, field_paths)) = extract_boxref_field_dep(
            anchor_op,
            ctx.func,
            ctx.interns,
            ctx.items,
            ctx.heap,
            ctx.facts,
        ) {
            if self.cell_facts.val_mut_locs[box_handle].is_empty()
                && !ctx.an.mutable_box.vals[box_handle]
                && !ctx.an.stable_values[box_handle]
            {
                self.dep_set.insert(ScopeDep::BoxRefFields {
                    box_handle,
                    struct_ty,
                    fields: field_paths,
                });
                if let OpKind::Call { args, .. } = &anchor_op.kind {
                    if let Some(&clos) = args.get(1) {
                        self.worklist.push(clos);
                    }
                }
                return;
            }
        }
        anchor_op.kind.for_each_use(|v| {
            self.worklist.push(v);
        });
    }

    fn is_sound_val_dep(&self, v: ValueId) -> bool {
        if self.cell_facts.val_mut_fields.contains_key(&v) {
            return false;
        }
        let eq = eq_class_of(self.ctx.interns, self.ctx.heap, self.ctx.func.values[v].ty);
        if !eq.is_comparable() {
            return false;
        }
        !(eq == EqClass::HandleStrictEq && !self.cell_facts.val_mut_locs[v].is_empty())
    }

    fn is_sound_cell_dep(&self, cell: CellId) -> bool {
        let eq = eq_class_of(
            self.ctx.interns,
            self.ctx.heap,
            self.ctx.func.cells[cell].ty,
        );
        if !eq.is_comparable() {
            return false;
        }
        !(eq == EqClass::HandleStrictEq && !self.cell_facts.cell_mut_locs[cell].is_empty())
    }

    fn process_value(&mut self, v: ValueId) -> Result<(), &'static str> {
        let ctx = self.ctx;
        if !self.visited_vals.insert(v) {
            return Ok(());
        }
        if ctx.interns.types.is_zst(ctx.func.values[v].ty) {
            return Ok(());
        }

        let is_stable = ctx.an.stable_values[v];

        // Hard reactive boundaries (raw JS export prop reads & outputs of earlier scopes).
        if ctx.an.raw_prop_reads.contains_key(&v) || self.scope_output_vals.contains(&v) {
            if !is_stable {
                if !self.is_sound_val_dep(v) {
                    return Err("hard-boundary-incomparable");
                }
                self.dep_set.insert(ScopeDep::Value(v));
            }
            return Ok(());
        }

        if self.try_absorb_def(v, is_stable)? {
            return Ok(());
        }

        // If `v` is stable and couldn't be absorbed (leaf / hook setter / multi-use), it adds 0
        // reactive dependencies.
        if is_stable {
            return Ok(());
        }

        self.process_external_dep(v)
    }

    /// Attempts to absorb single-use pure ops (both `plain_ops` and preceding `RTerm::Invoke` ops)
    /// along the unique-predecessor chain — EVEN when `is_stable == true`, so 0-dep allocations
    /// like `ObjLit`/`ArrLit`/`Callback`/`Vec`/`to_js_string` move inside `miss_bb` instead of
    /// executing on cache hits. Allow absorbing a locally mutated value ONLY when every in-place
    /// mutation of `v` is already inside `slice_set` (e.g. `let mut slot = Some(f)` borrowed
    /// mutably inside a `BoxRef` closure).
    fn try_absorb_def(&mut self, v: ValueId, is_stable: bool) -> Result<bool, &'static str> {
        let ctx = self.ctx;
        let types = &ctx.interns.types;
        if !self.cell_facts.val_mut_locs[v]
            .iter()
            .all(|loc| self.slice_set.contains(loc))
        {
            return Ok(false);
        }
        let Some((def_bi, def_oi)) = ctx.an.du.defs[v] else {
            return Ok(false);
        };
        if !self.is_in_slice_window(def_bi, def_oi) || self.claimed.contains(&(def_bi, def_oi)) {
            return Ok(false);
        }
        let def_is_invoke = def_oi == ctx.func.blocks[def_bi].plain_ops.len();
        let invoke_edges_bare = !def_is_invoke
            || matches!(
                &ctx.func.blocks[def_bi].term,
                RTerm::Invoke { normal, unwind, .. }
                    if normal.args.is_empty() && unwind.args.is_empty()
            );
        if !invoke_edges_bare {
            return Ok(false);
        }
        let Some(def_op) = ctx.func.blocks[def_bi].op(def_oi) else {
            return Ok(false);
        };

        // Never pull zero-cost stable leaves (`Const`, `Once`, `Init`, `Undefined`, `Null`) or
        // stable projections off reactive bases (e.g. `set_selected = Field(use_state_pair, 1)`),
        // which would expose the reactive base aggregate as a false dependency.
        let mut reads_reactive_operand = false;
        if is_stable {
            def_op.kind.for_each_use(|u| {
                if !types.is_zst(ctx.func.values[u].ty) && !ctx.an.stable_values[u] {
                    reads_reactive_operand = true;
                }
            });
        }
        if is_stable && (is_stable_leaf_op(def_op, ctx.interns) || reads_reactive_operand) {
            return Ok(true);
        }

        let single_scope_use = !ctx.an.du.term_uses[v]
            && ctx.an.du.uses[v]
                .iter()
                .all(|loc| self.slice_set.contains(loc));
        let absorbable_candidate =
            self.is_absorbable_candidate(v, is_stable, def_op, (def_bi, def_oi));

        if absorbable_candidate
            && !single_scope_use
            && !self.finalized_external.contains(&v)
            && !ctx.an.jsx_ops.contains(&(def_bi, def_oi))
        {
            // Sibling uses (e.g. multiple `Field` projections off a pure props builder `Aggregate`)
            // may enter `slice_set` later in the worklist; defer until the worklist drains.
            self.deferred_multi_use.insert(v);
            return Ok(true);
        }

        if !(single_scope_use && absorbable_candidate) {
            return Ok(false);
        }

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
                self.absorb_cell_view((def_bi, def_oi), *cell, path, *mutable, is_stable)?;
                Ok(true)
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
                self.absorb_mut_value_view((def_bi, def_oi), *base, path, is_stable)?;
                Ok(true)
            }
            OpKind::CellLoad(cell) => {
                self.absorb_cell_load((def_bi, def_oi), *cell, is_stable)?;
                Ok(true)
            }
            _ => {
                if !ctx.an.jsx_ops.contains(&(def_bi, def_oi)) {
                    self.slice_set.insert((def_bi, def_oi));
                    def_op.kind.for_each_use(|u| {
                        self.worklist.push(u);
                    });
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
        }
    }

    fn is_absorbable_candidate(
        &self,
        v: ValueId,
        is_stable: bool,
        def_op: &Op,
        def_loc: (RBlockId, usize),
    ) -> bool {
        let ctx = self.ctx;
        let types = &ctx.interns.types;
        // Keep independent nontrivial derived calls (`rank`, `visible`, `describe`) as their own
        // cached scopes when reactive, while absorbing pure glue (`ObjLit`, `ArrLit`, `Callback`,
        // `Erase`, `JsObject::as_value`, etc.), 0-dep stable builders (`StaticCollectionProp`,
        // `"tick"` strings), and unclaimed single-use pure calls whose output cannot serve as an
        // external dep (e.g. a prop-decoded `Vec<String>`/`Vec<i32>` consumed by `.into_iter()` or
        // moved into a map closure, which already failed standalone caching in RPO order).
        let v_ty = ctx.func.values[v].ty;
        let cannot_be_ext_dep = !eq_class_of(ctx.interns, ctx.heap, v_ty).is_comparable()
            || !self.cell_facts.move_locs[v].is_empty()
            || !is_cacheable_result_ty(types, v_ty);
        let is_reactive_nontrivial_call = !is_stable
            && !cannot_be_ext_dep
            && matches!(
                &def_op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic: CallSemantic::Ordinary,
                    ..
                } if ctx.interns.str(*link_name).is_some_and(|s| {
                    ctx.facts.nontrivial_fn.contains(&JsName::new(s.to_owned()))
                })
            );

        // Never absorb a reactive `StandardOperation` converting an incomparable slice/str ref
        // (like `&str -> String` in `Context::provider`) into a comparable value, or a `Field`
        // projecting an O(1) host handle (like `state = hook_pair.0`) out of a larger hook tuple —
        // unless that tuple is a locally constructed exclusive `Aggregate` (e.g. a props builder
        // returning `(JsObject, bool)` whose fresh object must be absorbed).
        let field_from_local_agg = self.field_from_local_agg(def_op, def_loc);
        let keep_as_comparable_dep = !is_stable
            && eq_class_of(ctx.interns, ctx.heap, v_ty).is_comparable()
            && (matches!(
                &def_op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(_),
                    args,
                    ..
                } if args.iter().any(|&a| {
                    !ctx.an.stable_values[a]
                        && !eq_class_of(ctx.interns, ctx.heap, ctx.func.values[a].ty)
                            .is_comparable()
                })
            ) || (is_host_handle_like(types, v_ty)
                && !field_from_local_agg
                && matches!(
                    &def_op.kind,
                    OpKind::Field {
                        base,
                        variant: None,
                        ..
                    } if super::common::single_non_zst_field(types, ctx.func.values[*base].ty)
                        .is_none()
                )));

        // Never sink `PropGet`/`SlotGet` across an in-place JS mutation of its base, never absorb
        // a reactive property/slot read off a stable handle (such as `useRef().current` or
        // `HostIntrinsic::Init`), and never absorb any read of a mutable `HostBox` / `useRef`
        // handle (direct `BoxRef`/`BoxVal`/`BoxAlive` or a `render_pure` wrapper reading one).
        let box_read_ctx = BoxReadCheckCtx {
            func: ctx.func,
            interns: ctx.interns,
            items: ctx.items,
            mb_facts: &ctx.facts.mutable_box,
            du: &ctx.an.du,
            stable_values: Some(&ctx.an.stable_values),
        };
        let unsafe_host_read = (matches!(
            call_host_intrinsic(def_op, ctx.interns),
            Some(HostIntrinsic::PropGet | HostIntrinsic::SlotGet)
        ) && matches!(
            &def_op.kind,
            OpKind::Call { args, .. } if args.first().is_some_and(|&base| {
                !self.cell_facts.val_mut_locs[base].is_empty()
                    || (!is_stable && ctx.an.stable_values[base])
            })
        )) || ctx
            .an
            .mutable_box
            .op_reads_mutable_host_box(def_op, &box_read_ctx);

        !is_reactive_nontrivial_call
            && !keep_as_comparable_dep
            && !unsafe_host_read
            && op_is_absorbable_pure(def_op, ctx.func, ctx.interns, ctx.facts)
    }

    fn field_from_local_agg(&self, def_op: &Op, def_loc: (RBlockId, usize)) -> bool {
        let OpKind::Field {
            base,
            variant: None,
            ..
        } = &def_op.kind
        else {
            return false;
        };
        let ctx = self.ctx;
        let mut cur = *base;
        let mut use_loc = def_loc;
        for _ in 0..8 {
            if ctx.an.du.term_uses[cur]
                || !ctx.an.du.uses[cur]
                    .iter()
                    .all(|loc| *loc == use_loc || self.slice_set.contains(loc))
            {
                return false;
            }
            let Some((bbi, boi)) = ctx.an.du.defs[cur] else {
                return false;
            };
            if !self.is_in_slice_window(bbi, boi) || self.claimed.contains(&(bbi, boi)) {
                return false;
            }
            match ctx.func.blocks[bbi].op(boi).map(|o| &o.kind) {
                Some(OpKind::Aggregate { .. }) => return true,
                Some(OpKind::Copy(s) | OpKind::Move(s)) => {
                    cur = *s;
                    use_loc = (bbi, boi);
                }
                _ => return false,
            }
        }
        false
    }

    fn absorb_cell_view(
        &mut self,
        def_loc: (RBlockId, usize),
        cell: CellId,
        path: &[Proj],
        mutable: bool,
        is_stable: bool,
    ) -> Result<(), &'static str> {
        let ctx = self.ctx;
        if !path.is_empty() {
            return if is_stable {
                Ok(())
            } else {
                Err("borrow-cell-nonempty-path")
            };
        }
        let stores = &self.cell_facts.cell_stores[cell];
        if stores.len() != 1 {
            if !mutable
                && !stores.is_empty()
                && !ctx.an.in_loop[self.bi.0 as usize]
                && !cell_written_after_anchor(
                    ctx.func,
                    stores,
                    &self.cell_facts.cell_mut_locs[cell],
                    self.bi,
                    self.anchor_oi,
                )
                && self.is_sound_cell_dep(cell)
            {
                self.dep_set.insert(ScopeDep::CellLoad(cell));
                self.slice_set.insert(def_loc);
                return Ok(());
            }
            return if is_stable {
                Ok(())
            } else {
                Err("borrow-cell-multi-store")
            };
        }
        let (sbi, soi, stored_v) = stores[0];
        if mutable {
            if !self.is_in_slice_window(sbi, soi) {
                return if is_stable {
                    Ok(())
                } else {
                    Err("mut-cell-store-outside-window")
                };
            }
            if self.claimed.contains(&(sbi, soi)) {
                return if is_stable {
                    Ok(())
                } else {
                    Err("mut-cell-store-claimed")
                };
            }
            if self.cell_facts.cell_has_real_drop[cell] {
                return if is_stable {
                    Ok(())
                } else {
                    Err("mut-cell-real-drop")
                };
            }
            let exclusive = self.cell_facts.cell_uses[cell]
                .iter()
                .all(|loc| *loc == def_loc || *loc == (sbi, soi) || self.slice_set.contains(loc));
            if !exclusive {
                return if is_stable {
                    Ok(())
                } else {
                    Err("mut-cell-not-exclusive")
                };
            }
            self.slice_set.insert(def_loc);
            self.slice_set.insert((sbi, soi));
            self.local_cells_in_slice.insert(cell);
            self.worklist.push(stored_v);
            return Ok(());
        }
        if ctx.an.doms.dominates(sbi, self.bi) && (sbi != self.bi || soi < self.anchor_oi) {
            if !self.cell_facts.cell_mut_locs[cell].is_empty() {
                let all_muts_precede = !ctx.an.in_loop[self.bi.0 as usize]
                    && self.cell_facts.cell_mut_locs[cell].iter().all(|&(mb, mo)| {
                        ctx.an.doms.dominates(mb, self.bi) && (mb != self.bi || mo < self.anchor_oi)
                    });
                if all_muts_precede && self.is_sound_cell_dep(cell) {
                    self.dep_set.insert(ScopeDep::CellLoad(cell));
                    self.slice_set.insert(def_loc);
                    return Ok(());
                }
                return Err("imm-cell-mutated-in-place");
            }
            if !ctx.an.stable_values[stored_v] {
                if self.is_sound_val_dep(stored_v) {
                    self.dep_set.insert(ScopeDep::Value(stored_v));
                } else if self.is_sound_cell_dep(cell) {
                    self.dep_set.insert(ScopeDep::CellLoad(cell));
                } else {
                    return Err("imm-cell-incomparable");
                }
            }
            self.slice_set.insert(def_loc);
            return Ok(());
        }
        if is_stable {
            Ok(())
        } else {
            Err("imm-cell-store-no-dom")
        }
    }

    fn absorb_mut_value_view(
        &mut self,
        def_loc: (RBlockId, usize),
        base: ValueId,
        path: &[Proj],
        is_stable: bool,
    ) -> Result<(), &'static str> {
        if !path.is_empty() {
            return if is_stable {
                Ok(())
            } else {
                Err("mut-val-nonempty-path")
            };
        }
        let exclusive_base = !self.ctx.an.du.term_uses[base]
            && self.ctx.an.du.uses[base]
                .iter()
                .all(|loc| *loc == def_loc || self.slice_set.contains(loc));
        if !exclusive_base {
            return if is_stable {
                Ok(())
            } else {
                Err("mut-val-not-exclusive")
            };
        }
        self.slice_set.insert(def_loc);
        self.worklist.push(base);
        Ok(())
    }

    fn absorb_cell_load(
        &mut self,
        def_loc: (RBlockId, usize),
        cell: CellId,
        is_stable: bool,
    ) -> Result<(), &'static str> {
        let ctx = self.ctx;
        let stores = &self.cell_facts.cell_stores[cell];
        if !self.cell_facts.cell_mut_locs[cell].is_empty() {
            let all_writes_precede = !ctx.an.in_loop[self.bi.0 as usize]
                && !stores.is_empty()
                && stores.iter().all(|&(sbi, soi, _)| {
                    ctx.an.doms.dominates(sbi, self.bi) && (sbi != self.bi || soi < self.anchor_oi)
                })
                && self.cell_facts.cell_mut_locs[cell].iter().all(|&(mb, mo)| {
                    ctx.an.doms.dominates(mb, self.bi) && (mb != self.bi || mo < self.anchor_oi)
                });
            if all_writes_precede && self.is_sound_cell_dep(cell) {
                self.dep_set.insert(ScopeDep::CellLoad(cell));
                self.slice_set.insert(def_loc);
                return Ok(());
            }
            return Err("cell-load-mutated-in-place");
        }
        if stores.len() == 1 {
            let (sbi, soi, stored_v) = stores[0];
            if self.is_in_slice_window(sbi, soi)
                && !self.claimed.contains(&(sbi, soi))
                && !self.cell_facts.cell_has_real_drop[cell]
                && self.cell_facts.val_mut_locs[stored_v]
                    .iter()
                    .all(|loc| self.slice_set.contains(loc))
                && self.cell_facts.cell_uses[cell].iter().all(|loc| {
                    *loc == def_loc || *loc == (sbi, soi) || self.slice_set.contains(loc)
                })
            {
                self.slice_set.insert(def_loc);
                self.slice_set.insert((sbi, soi));
                self.local_cells_in_slice.insert(cell);
                self.worklist.push(stored_v);
                return Ok(());
            }
            if ctx.an.doms.dominates(sbi, self.bi) && (sbi != self.bi || soi < self.anchor_oi) {
                if !ctx.an.stable_values[stored_v] {
                    if self.is_sound_val_dep(stored_v) {
                        self.dep_set.insert(ScopeDep::Value(stored_v));
                    } else {
                        return Err("cell-load-incomparable");
                    }
                }
                self.slice_set.insert(def_loc);
                return Ok(());
            }
        } else if !stores.is_empty()
            && !ctx.an.in_loop[self.bi.0 as usize]
            && !cell_written_after_anchor(
                ctx.func,
                stores,
                &self.cell_facts.cell_mut_locs[cell],
                self.bi,
                self.anchor_oi,
            )
            && self.is_sound_cell_dep(cell)
        {
            self.dep_set.insert(ScopeDep::CellLoad(cell));
            self.slice_set.insert(def_loc);
            return Ok(());
        }
        if is_stable {
            Ok(())
        } else {
            Err("cell-load-multi-store")
        }
    }

    /// Handles external reactive dependencies: checks comparability, or peels non-comparable
    /// view/copy ops (`&visible`, `VecAsSlice`, `StringAsStr`, `Copy`, `Move`) to their underlying
    /// value.
    fn process_external_dep(&mut self, v: ValueId) -> Result<(), &'static str> {
        let ctx = self.ctx;
        if super::common::val_mutated_after_anchor(
            ctx.func,
            &ctx.an.du,
            v,
            &self.cell_facts.val_mut_locs[v],
            self.bi,
            self.anchor_oi,
        ) {
            return Err("ext-dep-val-mutated-after-scope");
        }
        if self.is_sound_val_dep(v) {
            self.dep_set.insert(ScopeDep::Value(v));
            return Ok(());
        }
        if !self.cell_facts.val_mut_locs[v].is_empty()
            || self.cell_facts.val_mut_fields.contains_key(&v)
        {
            return Err("ext-dep-mutated-val-incomparable");
        }
        let Some((def_bi, def_oi)) = ctx.an.du.defs[v] else {
            return Err("ext-dep-param-incomparable");
        };
        if !ctx.an.doms.dominates(def_bi, self.bi)
            || (def_bi == self.bi && def_oi >= self.anchor_oi)
        {
            return Err("ext-dep-no-dom");
        }
        let def_op = ctx.func.blocks[def_bi].op(def_oi).ok_or("def-op-missing")?;
        match &def_op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => {
                self.worklist.push(*s);
                Ok(())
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
                self.worklist.push(*base);
                Ok(())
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
            } if path.is_empty() && !self.cell_facts.cell_stores[*cell].is_empty() => {
                if self.cell_facts.cell_mut_locs[*cell].is_empty()
                    && self.cell_facts.cell_stores[*cell].len() == 1
                {
                    let (sbi, soi, stored_v) = self.cell_facts.cell_stores[*cell][0];
                    if ctx.an.doms.dominates(sbi, self.bi)
                        && (sbi != self.bi || soi < self.anchor_oi)
                    {
                        self.worklist.push(stored_v);
                        return Ok(());
                    }
                }
                if !ctx.an.in_loop[self.bi.0 as usize]
                    && !cell_written_after_anchor(
                        ctx.func,
                        &self.cell_facts.cell_stores[*cell],
                        &self.cell_facts.cell_mut_locs[*cell],
                        self.bi,
                        self.anchor_oi,
                    )
                    && self.is_sound_cell_dep(*cell)
                {
                    self.dep_set.insert(ScopeDep::CellLoad(*cell));
                    return Ok(());
                }
                Err("ext-cell-no-dom")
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
                self.worklist.push(args[0]);
                Ok(())
            }
            _ => Err("ext-dep-incomparable-op"),
        }
    }

    fn drain_deferred_multi_use(&mut self) -> bool {
        // Re-check deferred multi-use values now that sibling uses may have entered `slice_set`.
        let ready: Vec<ValueId> = self
            .deferred_multi_use
            .iter()
            .copied()
            .filter(|&dv| {
                !self.ctx.an.du.term_uses[dv]
                    && self.ctx.an.du.uses[dv]
                        .iter()
                        .all(|loc| self.slice_set.contains(loc))
            })
            .collect();
        if !ready.is_empty() {
            for dv in ready {
                self.deferred_multi_use.remove(&dv);
                self.visited_vals.remove(&dv);
                self.worklist.push(dv);
            }
            return true;
        }
        if self.deferred_multi_use.is_empty() {
            return false;
        }
        // Remaining deferred values genuinely have uses outside `slice_set`; finalize them as
        // external dependencies.
        let remaining: Vec<ValueId> = core::mem::take(&mut self.deferred_multi_use)
            .into_iter()
            .collect();
        for dv in remaining {
            self.finalized_external.insert(dv);
            self.visited_vals.remove(&dv);
            self.worklist.push(dv);
        }
        true
    }

    fn verify_safety(&self) -> Result<(), &'static str> {
        let ctx = self.ctx;
        // Safety check 1: every op in `slice_set` (except the anchor itself) must have ALL uses
        // strictly inside `slice_set`.
        for &(sb, so) in &self.slice_set {
            if (sb, so) == (self.bi, self.anchor_oi) {
                continue;
            }
            if let Some(res) = ctx.func.blocks[sb].op(so).and_then(|o| o.result) {
                if ctx.an.du.term_uses[res]
                    || ctx.an.du.uses[res]
                        .iter()
                        .any(|loc| !self.slice_set.contains(loc))
                {
                    return Err("safety-use-outside-slice");
                }
            }
        }

        // Safety check 2: never sink an op from an earlier position past an external
        // `OpKind::Move(u)` of one of its operands (which would cause `UseAfterMove` in `miss_bb`),
        // and ensure every cell in `local_cells_in_slice` has no writes outside `slice_set`.
        for &(sb, so) in &self.slice_set {
            if (sb, so) == (self.bi, self.anchor_oi) {
                continue;
            }
            let mut bad_move = false;
            if let Some(sop) = ctx.func.blocks[sb].op(so) {
                sop.kind.for_each_use(|u| {
                    for &(mb, mo) in &self.cell_facts.move_locs[u] {
                        if !self.slice_set.contains(&(mb, mo)) {
                            let strictly_after = ctx.an.doms.dominates(self.bi, mb)
                                && (mb != self.bi || mo > self.anchor_oi);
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
        for cell in &self.local_cells_in_slice {
            if self.cell_facts.cell_stores[*cell]
                .iter()
                .any(|&(sb, so, _)| !self.slice_set.contains(&(sb, so)))
            {
                return Err("safety-local-cell-external-store");
            }
        }

        // Safety check 3: every external `ScopeDep` value must be defined outside `slice_set` and
        // dominate `(bi, anchor_oi)`.
        for dep in &self.dep_set {
            let v = match dep {
                ScopeDep::Value(v)
                | ScopeDep::RetainedValue(v)
                | ScopeDep::BoxRefFields { box_handle: v, .. } => *v,
                ScopeDep::CellLoad(_) => continue,
            };
            if let Some((dbi, doi)) = ctx.an.du.defs[v] {
                if self.slice_set.contains(&(dbi, doi)) {
                    return Err("safety-dep-inside-slice");
                }
                if !ctx.an.doms.dominates(dbi, self.bi) || (dbi == self.bi && doi >= self.anchor_oi)
                {
                    return Err("safety-dep-no-dom");
                }
            }
        }
        Ok(())
    }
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

struct UpgradedAnchor {
    cache_arr: ValueId,
    sentinel_val: Option<ValueId>,
    anchor_shift_after: usize,
}

fn upgrade_c0_anchor_and_sentinel(
    candidate: &mut Func,
    types: &TypeTable,
    ids: &SynthIds,
    anchor: C0Anchor,
    scopes: &[PlannedScope],
    total_u32: u32,
) -> Option<UpgradedAnchor> {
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
                    !super::eq_synth::is_sentinel_free_slot_dep_ty(types, candidate.values[*v].ty)
                }
                ScopeDep::CellLoad(c) => {
                    !super::eq_synth::is_sentinel_free_slot_dep_ty(types, candidate.cells[*c].ty)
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
                    width: mires_object::jir::types::IntWidth::W32,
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
    Some(UpgradedAnchor {
        cache_arr,
        sentinel_val,
        anchor_shift_after,
    })
}

struct ExtractedScopes {
    base_slots: Vec<u32>,
    anchor_invoke_pos: Vec<Option<usize>>,
    block_anchor_scopes: BTreeMap<RBlockId, Vec<usize>>,
    blocks_with_removed_ops: BTreeSet<RBlockId>,
    extracted_scope_ops: Vec<Vec<Option<ExtractedOp>>>,
    kept_block_ops: BTreeMap<RBlockId, Vec<(usize, Op)>>,
}

fn extract_scope_ops(
    candidate: &mut Func,
    orig_plain_len: &IndexVec<RBlockId, usize>,
    anchor_block: RBlockId,
    anchor_shift_after: usize,
    scopes: &[PlannedScope],
) -> Option<ExtractedScopes> {
    let mut base_slots: Vec<u32> = Vec::with_capacity(scopes.len());
    let mut next_slot = 0u32;
    for scope in scopes {
        base_slots.push(next_slot);
        next_slot = next_slot.checked_add((scope.deps.len() + 1) as u32)?;
    }

    let shift_of = |bi: RBlockId| -> usize {
        if bi == anchor_block {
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

    // Extract all moved plain ops AND moved non-anchor `RTerm::Invoke` ops into per-scope ordered
    // slots BEFORE rewriting blocks, so cross-block slices (`B0 -> B1 -> B2`) are available when
    // the anchor block's scope is emitted regardless of block ID ordering.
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

    Some(ExtractedScopes {
        base_slots,
        anchor_invoke_pos,
        block_anchor_scopes,
        blocks_with_removed_ops,
        extracted_scope_ops,
        kept_block_ops,
    })
}

/// Globally substitutes every original `scope.out_val` -> `join_param` outside the single block
/// that defines `scope.out_val` (safe because every scope immediately creates
/// `fresh_out = Copy(scope.out_val)` inside its own defining/post-miss block!).
fn substitute_scope_outputs(candidate: &mut Func, val_subst: &BTreeMap<ValueId, ValueId>) {
    if val_subst.is_empty() {
        return;
    }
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

/// Applies all planned scopes transactionally to `candidate`, upgrading `c(0)` -> `c(total_slots)`
/// and hoisting `sentinel = Symbol.for("react.memo_cache_sentinel")` right after `c(total_slots)`.
fn apply_planned_scopes(
    candidate: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    anchor: C0Anchor,
    scopes: &[PlannedScope],
    total_slots: usize,
) -> Option<()> {
    let total_u32 = u32::try_from(total_slots).ok()?;
    let orig_plain_len: IndexVec<RBlockId, usize> =
        candidate.blocks.iter().map(|b| b.plain_ops.len()).collect();

    let upgraded =
        upgrade_c0_anchor_and_sentinel(candidate, &interns.types, ids, anchor, scopes, total_u32)?;
    let mut extracted = extract_scope_ops(
        candidate,
        &orig_plain_len,
        anchor.block,
        upgraded.anchor_shift_after,
        scopes,
    )?;

    let mut emitter = ScopeCfgEmitter {
        func: candidate,
        interns,
        heap,
        ids,
        cache_arr: upgraded.cache_arr,
        sentinel_opt: upgraded.sentinel_val,
    };
    let mut val_subst: BTreeMap<ValueId, ValueId> = BTreeMap::new();

    for &orig_bi in &extracted.blocks_with_removed_ops {
        let kept = extracted
            .kept_block_ops
            .remove(&orig_bi)
            .unwrap_or_default();
        let Some(mut anchor_list) = extracted.block_anchor_scopes.remove(&orig_bi) else {
            // Only had plain/invoke ops moved out to a downstream block — restore remaining ops.
            emitter.func.blocks[orig_bi].plain_ops = kept.into_iter().map(|(_, op)| op).collect();
            continue;
        };

        let shift = if orig_bi == anchor.block {
            upgraded.anchor_shift_after
        } else {
            0
        };
        anchor_list.sort_by_key(|&si| {
            let s = &scopes[si];
            (s.anchor_is_invoke, s.anchor_oi)
        });

        let old_term =
            std::mem::replace(&mut emitter.func.blocks[orig_bi].term, RTerm::Unreachable);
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
                    emitter.func.blocks[cur_bb].plain_ops.push(op);
                } else {
                    break;
                }
            }
            let memo_ops: Vec<ExtractedOp> = extracted.extracted_scope_ops[si]
                .iter_mut()
                .map(|slot| slot.take())
                .collect::<Option<Vec<ExtractedOp>>>()?;
            let origin = memo_ops.last().map_or(OriginId(0), ExtractedOp::origin);
            let next_bb = emitter.emit_scope_cfg(
                ScopeEmitTarget {
                    cur_bb,
                    base_slot: extracted.base_slots[si],
                    join_goto: None,
                    origin,
                },
                scope,
                memo_ops,
            )?;
            let join_param = emitter.func.blocks[next_bb].params[0];
            val_subst.insert(scope.out_val, join_param);
            cur_bb = next_bb;
        }

        // Flush remaining kept plain ops after the last plain-op anchor in `orig_bi`.
        for (_, op) in kept_iter {
            emitter.func.blocks[cur_bb].plain_ops.push(op);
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
            let pos = extracted.anchor_invoke_pos[si]?;
            extracted.extracted_scope_ops[si][pos] = Some(ExtractedOp::Invoke {
                op: inv_op,
                unwind: orig_unwind,
            });
            let memo_ops: Vec<ExtractedOp> = extracted.extracted_scope_ops[si]
                .iter_mut()
                .map(|slot| slot.take())
                .collect::<Option<Vec<ExtractedOp>>>()?;
            let join_bb = emitter.emit_scope_cfg(
                ScopeEmitTarget {
                    cur_bb,
                    base_slot: extracted.base_slots[si],
                    join_goto: Some(orig_normal),
                    origin,
                },
                scope,
                memo_ops,
            )?;
            let join_param = emitter.func.blocks[join_bb].params[0];
            val_subst.insert(scope.out_val, join_param);
        } else {
            emitter.func.blocks[cur_bb].term = old_term;
        }
    }

    substitute_scope_outputs(candidate, &val_subst);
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

struct ScopeEmitTarget {
    cur_bb: RBlockId,
    base_slot: u32,
    join_goto: Option<BlockTarget>,
    origin: OriginId,
}

struct ScopeCfgEmitter<'a> {
    func: &'a mut Func,
    interns: &'a Interns,
    heap: &'a HeapPlan,
    ids: &'a SynthIds,
    cache_arr: ValueId,
    sentinel_opt: Option<ValueId>,
}

impl ScopeCfgEmitter<'_> {
    fn emit_scope_cfg(
        &mut self,
        target: ScopeEmitTarget,
        scope: &PlannedScope,
        memo_ops: Vec<ExtractedOp>,
    ) -> Option<RBlockId> {
        let origin = target.origin;
        let miss_bb = push_empty_block(self.func);
        let hit_bb = push_empty_block(self.func);
        let join_bb = push_empty_block(self.func);
        let join_param = self
            .func
            .push_value(scope.out_ty, Carrier::Baseline, origin);
        self.func.blocks[join_bb].params.push(join_param);
        if let Some(goto) = target.join_goto {
            self.func.blocks[join_bb].term = RTerm::Goto(goto);
        }

        let (resolved_deps, val_slot) = self.materialize_deps_and_checks(
            target.cur_bb,
            target.base_slot,
            scope,
            (hit_bb, miss_bb),
            origin,
        )?;
        let saved_deps = self.save_deps_in_miss_bb(miss_bb, &resolved_deps, origin);
        let store_bb = emit_miss_chain(self.func, miss_bb, memo_ops);
        self.emit_store_and_join(
            store_bb,
            (target.base_slot, val_slot),
            &saved_deps,
            scope,
            join_bb,
            origin,
        )?;
        self.populate_hit_bb(hit_bb, val_slot, scope, join_bb, origin);
        Some(join_bb)
    }

    fn materialize_deps_and_checks(
        &mut self,
        cur_bb: RBlockId,
        base_slot: u32,
        scope: &PlannedScope,
        (hit_bb, miss_bb): (RBlockId, RBlockId),
        origin: OriginId,
    ) -> Option<(Vec<ResolvedDep>, u32)> {
        let mut resolved_deps = Vec::with_capacity(scope.deps.len());
        for dep in &scope.deps {
            match dep {
                ScopeDep::Value(v) => {
                    let ty = self.func.values[*v].ty;
                    resolved_deps.push(ResolvedDep::Val {
                        val: *v,
                        ty,
                        ref_eq_only: false,
                    });
                }
                ScopeDep::RetainedValue(v) => {
                    let ty = self.func.values[*v].ty;
                    resolved_deps.push(ResolvedDep::Val {
                        val: *v,
                        ty,
                        ref_eq_only: true,
                    });
                }
                ScopeDep::CellLoad(cell) => {
                    let ty = self.func.cells[*cell].ty;
                    let loaded = self.func.push_value(ty, Carrier::Baseline, origin);
                    self.func.blocks[cur_bb].plain_ops.push(Op {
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
            let sentinel = self
                .sentinel_opt
                .unwrap_or_else(|| emit_sentinel_val(self.func, cur_bb, self.ids, origin));
            let prev = emit_slot_get(
                self.func,
                cur_bb,
                self.ids,
                self.cache_arr,
                val_slot,
                origin,
            );
            let is_sent = emit_strict_eq(self.func, cur_bb, self.ids, prev, sentinel, origin);
            emit_branch_bool(self.func, cur_bb, self.ids, is_sent, miss_bb, hit_bb);
        } else {
            let mut chk_bb = cur_bb;
            for (j, rdep) in resolved_deps.iter().enumerate() {
                let cache_slot = CacheSlot {
                    arr: self.cache_arr,
                    slot: base_slot + j as u32,
                };
                let next_ok = if j + 1 < resolved_deps.len() {
                    push_empty_block(self.func)
                } else {
                    hit_bb
                };
                let targets = EqTargets {
                    on_eq: next_ok,
                    on_ne: miss_bb,
                };
                let mut eq_ctx = EqSynthCtx {
                    func: self.func,
                    interns: self.interns,
                    heap: self.heap,
                    ids: self.ids,
                    origin,
                };
                let ok = match rdep {
                    ResolvedDep::Val {
                        val,
                        ref_eq_only: true,
                        ..
                    } => {
                        emit_ref_eq_dep_check_from_slot(
                            &mut eq_ctx,
                            chk_bb,
                            cache_slot,
                            *val,
                            targets,
                        );
                        true
                    }
                    ResolvedDep::Val {
                        val,
                        ty,
                        ref_eq_only: false,
                    } => emit_dep_check_from_slot(
                        &mut eq_ctx,
                        chk_bb,
                        cache_slot,
                        self.sentinel_opt,
                        (*val, *ty),
                        targets,
                    ),
                    ResolvedDep::BoxFields(bh, sty, fields) => {
                        let sentinel = self.sentinel_opt.unwrap_or_else(|| {
                            emit_sentinel_val(eq_ctx.func, chk_bb, eq_ctx.ids, origin)
                        });
                        emit_boxref_fields_check_from_slot(
                            &mut eq_ctx,
                            chk_bb,
                            cache_slot,
                            sentinel,
                            BoxRefFieldsDep {
                                cur_box: *bh,
                                struct_ty: *sty,
                                fields,
                            },
                            targets,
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

    /// Saves/packs every dependency value at the TOP of `miss_bb` BEFORE `memo_ops` runs, so if
    /// `memo_ops` executes `OpKind::Move(dv)` on any dep, `store_bb` still writes the saved copy /
    /// `RawToJs` handle without triggering `UseAfterMove`.
    fn save_deps_in_miss_bb(
        &mut self,
        miss_bb: RBlockId,
        resolved_deps: &[ResolvedDep],
        origin: OriginId,
    ) -> Vec<ValueId> {
        let mut saved_deps: Vec<ValueId> = Vec::with_capacity(resolved_deps.len());
        for rdep in resolved_deps {
            let stored_dep = match rdep {
                ResolvedDep::Val {
                    val: dv, ty: dty, ..
                } => {
                    if super::eq_synth::is_direct_strict_eq_slot_ty(&self.interns.types, *dty) {
                        let copied = self.func.push_value(*dty, Carrier::Baseline, origin);
                        self.func.blocks[miss_bb].plain_ops.push(Op {
                            result: Some(copied),
                            origin,
                            kind: OpKind::Copy(*dv),
                        });
                        copied
                    } else {
                        emit_raw_to_js(self.func, miss_bb, self.ids, *dv, origin)
                    }
                }
                ResolvedDep::BoxFields(bh, _, _) => {
                    let bh_ty = self.func.values[*bh].ty;
                    let copied = self.func.push_value(bh_ty, Carrier::Baseline, origin);
                    self.func.blocks[miss_bb].plain_ops.push(Op {
                        result: Some(copied),
                        origin,
                        kind: OpKind::Copy(*bh),
                    });
                    copied
                }
            };
            saved_deps.push(stored_dep);
        }
        saved_deps
    }

    fn emit_store_and_join(
        &mut self,
        store_bb: RBlockId,
        (base_slot, val_slot): (u32, u32),
        saved_deps: &[ValueId],
        scope: &PlannedScope,
        join_bb: RBlockId,
        origin: OriginId,
    ) -> Option<()> {
        // Emit `fresh_out = Copy(scope.out_val)` FIRST in `store_bb` so `post_miss_copy_blocks`
        // recognizes it cleanly for `Invoke` scopes as well as plain scopes.
        let fresh_out = self
            .func
            .push_value(scope.out_ty, Carrier::Baseline, origin);
        self.func.blocks[store_bb].plain_ops.push(Op {
            result: Some(fresh_out),
            origin,
            kind: OpKind::Copy(scope.out_val),
        });

        for (j, &stored_dep) in saved_deps.iter().enumerate() {
            let dep_slot = base_slot + j as u32;
            emit_slot_set(
                self.func,
                store_bb,
                self.ids,
                self.cache_arr,
                dep_slot,
                stored_dep,
                origin,
            );
        }

        if scope.retain_if_equal {
            let sentinel = self
                .sentinel_opt
                .unwrap_or_else(|| emit_sentinel_val(self.func, store_bb, self.ids, origin));
            let prev_raw = emit_slot_get(
                self.func,
                store_bb,
                self.ids,
                self.cache_arr,
                val_slot,
                origin,
            );
            let is_sent = emit_strict_eq(self.func, store_bb, self.ids, prev_raw, sentinel, origin);
            let store_new_bb = push_empty_block(self.func);
            let cmp_prev_bb = push_empty_block(self.func);
            let keep_prev_bb = push_empty_block(self.func);
            emit_branch_bool(
                self.func,
                store_bb,
                self.ids,
                is_sent,
                store_new_bb,
                cmp_prev_bb,
            );

            let prev_val = emit_raw_from_js(
                self.func,
                cmp_prev_bb,
                self.ids,
                prev_raw,
                scope.out_ty,
                origin,
            );
            let mut eq_ctx = EqSynthCtx {
                func: self.func,
                interns: self.interns,
                heap: self.heap,
                ids: self.ids,
                origin,
            };
            if !emit_structural_eq(
                &mut eq_ctx,
                cmp_prev_bb,
                EqPair {
                    ty: scope.out_ty,
                    lhs: prev_val,
                    rhs: fresh_out,
                },
                EqTargets {
                    on_eq: keep_prev_bb,
                    on_ne: store_new_bb,
                },
            ) {
                return None;
            }
            self.func.blocks[keep_prev_bb].term = RTerm::Goto(BlockTarget {
                block: join_bb,
                args: vec![prev_val],
            });

            let packed_new = emit_raw_to_js(self.func, store_new_bb, self.ids, fresh_out, origin);
            emit_slot_set(
                self.func,
                store_new_bb,
                self.ids,
                self.cache_arr,
                val_slot,
                packed_new,
                origin,
            );
            self.func.blocks[store_new_bb].term = RTerm::Goto(BlockTarget {
                block: join_bb,
                args: vec![fresh_out],
            });
        } else {
            let stored_val = if scope.use_raw_js {
                emit_raw_to_js(self.func, store_bb, self.ids, fresh_out, origin)
            } else {
                fresh_out
            };
            emit_slot_set(
                self.func,
                store_bb,
                self.ids,
                self.cache_arr,
                val_slot,
                stored_val,
                origin,
            );
            self.func.blocks[store_bb].term = RTerm::Goto(BlockTarget {
                block: join_bb,
                args: vec![fresh_out],
            });
        }
        Some(())
    }

    fn populate_hit_bb(
        &mut self,
        hit_bb: RBlockId,
        val_slot: u32,
        scope: &PlannedScope,
        join_bb: RBlockId,
        origin: OriginId,
    ) {
        let raw_cached = emit_slot_get(
            self.func,
            hit_bb,
            self.ids,
            self.cache_arr,
            val_slot,
            origin,
        );
        let cached_val = if scope.use_raw_js {
            emit_raw_from_js(
                self.func,
                hit_bb,
                self.ids,
                raw_cached,
                scope.out_ty,
                origin,
            )
        } else {
            emit_read_typed(
                self.func,
                hit_bb,
                self.ids,
                raw_cached,
                scope.out_ty,
                origin,
            )
        };
        self.func.blocks[hit_bb].term = RTerm::Goto(BlockTarget {
            block: join_bb,
            args: vec![cached_val],
        });
    }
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
