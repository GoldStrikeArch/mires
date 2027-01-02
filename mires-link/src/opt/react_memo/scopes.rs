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
use mires_object::jir::semantic::{
    CallSemantic, ConstTree, DropGlue, GlobalReference, HostPayload, StandardOperation, TypeId,
};
use mires_object::jir::types::{AdtKind, RepresentationCandidate, TypeKind, TypeTable};

use crate::analysis::heap::HeapPlan;
use crate::item::{ItemKind, JsName, LinkItem};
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
    eq_class_of_with_rcfree, field_path_ty, is_raw_js_slot_storable_with_rcfree,
    is_react_element_ctor_call, match_react_element_objlit, ty_needs_effective_drop,
    BoxRefReadSummary, C0Anchor, ElementCtorHelper, EqClass, FunctionReactAnalysis,
    ProgramReactFacts,
};
use super::common::{
    build_defs_and_uses, collect_host_mutations, is_cacheable_result_ty,
    is_deeply_freeze_with_rcfree, is_host_handle_like, is_jsx_element_creation_call,
    is_mut_ref_or_mut_ptr, is_plain_primitive_scalar, is_thin_str_ref, resolve_closure_fn_name,
    single_non_zst_field, DefsAndUses, SmallFieldPath,
};
use super::eq_synth::{
    emit_boxref_fields_check_from_slot, emit_branch_bool, emit_const_bool,
    emit_dep_check_from_slot, emit_raw_from_js, emit_raw_to_js, emit_read_typed,
    emit_ref_eq_dep_check_from_slot, emit_sentinel_val, emit_slot_get, emit_slot_set,
    emit_strict_eq, emit_structural_eq, ensure_synth_interns, make_sentinel_ops, push_empty_block,
    wrap_module_cached_sentinels, BoxRefFieldsDep, CacheSlot, EqPair, EqSynthCtx, EqTargets,
    SynthIds,
};
use super::mutable_box::BoxReadCheckCtx;
use super::read_only::{
    is_effectively_noop_drop_with_rcfree, is_read_only_gc_result, ReadOnlyAuditEnv,
};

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
    kind: ScopeKind,
    anchor_block: RBlockId,
    /// Index in `anchor_block`: `0..plain_ops.len()` for a plain op, or `plain_ops.len()` when
    /// `anchor_is_invoke == true`.
    anchor_oi: usize,
    anchor_is_invoke: bool,
    /// All ops (both plain ops and absorbed `RTerm::Invoke` ops, including `(anchor_block,
    /// anchor_oi)`) pulled exclusively into this scope's `miss_bb` in topological order.
    slice_ops: Vec<(RBlockId, usize)>,
    /// Effectively-noop `OpKind::Drop` ops on values absorbed into `slice_ops` (e.g. a temporary
    /// `NativeString` from an absorbed primitive `format!` scope) that must be erased so SSA
    /// dominance remains valid.
    noop_drops_to_erase: Vec<(RBlockId, usize)>,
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

pub(super) struct ScopesCacheCtx<'a, 'b> {
    pub(super) cache: &'a crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache,
    pub(super) digest_state: &'a mut super::ReactDigestState<'b>,
    pub(super) heap_digest: mires_object::jir::hash::Hash128,
    pub(super) items_digest: mires_object::jir::hash::Hash128,
    pub(super) rcfree_digest: mires_object::jir::hash::Hash128,
    pub(super) live_digest: mires_object::jir::hash::Hash128,
    pub(super) table_meta_digest: mires_object::jir::hash::Hash128,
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
    let touched = memoize_c0_components_impl(table, funcs, live, items, heap, facts, true, None).0;
    wrap_module_cached_sentinels(table, funcs, &touched);
    touched
}

/// Runs general SSA reactive scope memoization while retaining `c(0)` anchors on components with
/// 0 non-list scopes so `keyed.rs` can still upgrade them before [`strip_unused_c0_anchors`] runs.
pub(super) fn memoize_c0_components_keeping_empty_cached(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    cache_ctx: Option<ScopesCacheCtx<'_, '_>>,
) -> (BTreeSet<JsName>, BTreeMap<JsName, u32>) {
    memoize_c0_components_impl(table, funcs, live, items, heap, facts, false, cache_ctx)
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

/// Strips compile-time `#[component(no_memo)]` opt-out markers from `facts.no_memo_fns` so zero
/// marker JS bytes remain in optimized output.
pub(super) fn strip_no_memo_markers(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    facts: &ProgramReactFacts,
) -> BTreeSet<JsName> {
    let mut touched = BTreeSet::new();
    for fn_name in &facts.no_memo_fns {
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
                let mut sites: Vec<(RBlockId, usize)> = Vec::new();
                for (bi, blk) in func.blocks.iter_enumerated() {
                    for (oi, op) in blk.plain_ops.iter().enumerate() {
                        if super::common::is_no_memo_marker_op(func, op, interns)
                            || super::common::is_no_memo_marker_wrapper_call(
                                func,
                                op,
                                interns,
                                &facts.no_memo_marker_wrappers,
                            )
                        {
                            sites.push((bi, oi));
                        }
                    }
                }
                if sites.is_empty() {
                    Decision::Skip(())
                } else {
                    Decision::Rewrite(sites)
                }
            },
            |candidate, sites| {
                // Remove in reverse op index order per block so removals never shift earlier indices.
                for (bi, oi) in sites.into_iter().rev() {
                    let op = &mut candidate.blocks[bi].plain_ops[oi];
                    if op.result.is_some() {
                        op.kind = OpKind::Const(ConstTree::Unit);
                    } else {
                        candidate.blocks[bi].plain_ops.remove(oi);
                    }
                }
                (
                    (),
                    Evidence::StructuralOnly(
                        "strip React #[component(no_memo)] opt-out marker; structural SSA transformation",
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

/// Anchor for reactive scope planning: either an explicit `c(0)` placeholder emitted by
/// `#[component]`, a synthetic entry-block anchor for a non-recursive function that
/// unconditionally calls React hooks and produces JSX, or a synthetic entry-block anchor for a
/// hookless registered component (committed only when it contains a `ScopeKind::Derived` scope).
#[derive(Clone, Copy)]
enum ScopeAnchor {
    C0(C0Anchor),
    SyntheticHookEntry,
    SyntheticHooklessEntry,
}

impl ScopeAnchor {
    fn block(self) -> RBlockId {
        match self {
            Self::C0(a) => a.block,
            Self::SyntheticHookEntry | Self::SyntheticHooklessEntry => RBlockId(0),
        }
    }

    fn is_at_or_before(self, b: RBlockId, o: usize) -> bool {
        match self {
            Self::C0(a) => b == a.block && o <= a.op_idx,
            Self::SyntheticHookEntry | Self::SyntheticHooklessEntry => false,
        }
    }

    fn block_start_min(self, bi: RBlockId) -> usize {
        match self {
            Self::C0(a) if bi == a.block => a.op_idx + 1,
            _ => 0,
        }
    }
}

fn hash_scope_anchor(h: &mut mires_object::jir::hash::Hasher128, anchor: ScopeAnchor) {
    match anchor {
        ScopeAnchor::C0(c0) => {
            h.write(&[0]);
            h.write(&c0.block.0.to_le_bytes());
            h.write(&(c0.op_idx as u64).to_le_bytes());
            match c0.result {
                Some(v) => {
                    h.write(&[1]);
                    h.write(&v.0.to_le_bytes());
                }
                None => h.write(&[0]),
            }
        }
        ScopeAnchor::SyntheticHookEntry => h.write(&[1]),
        ScopeAnchor::SyntheticHooklessEntry => h.write(&[2]),
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "component scope memoization driver with deterministic sequential per-component daemon caching"
)]
fn memoize_c0_components_impl(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    strip_empty_c0: bool,
    mut cache_ctx: Option<ScopesCacheCtx<'_, '_>>,
) -> (BTreeSet<JsName>, BTreeMap<JsName, u32>) {
    use crate::link::thin_lto::stage2::post_o_cache::CachedReactScopeResult;
    use mires_object::jir::hash::{Hash128, Hasher128};
    use std::sync::Arc;

    let c_import = JsName::new(mires_jsast::host::extern_import_name(
        "react/compiler-runtime",
        "c",
    ));
    let mut targets: Vec<(JsName, ScopeAnchor)> = facts
        .c0_anchors
        .iter()
        .filter(|(n, _)| !facts.no_memo_fns.contains(*n))
        .map(|(n, &a)| (n.clone(), ScopeAnchor::C0(a)))
        .collect();
    if live.contains(&c_import) {
        let mut target_set: BTreeSet<JsName> = targets.iter().map(|(n, _)| n.clone()).collect();
        for fn_name in &facts.unconditional_custom_hooks {
            if target_set.contains(fn_name)
                || facts.no_memo_fns.contains(fn_name)
                || !facts.produces_jsx.contains(fn_name)
            {
                continue;
            }
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(fn_name),
                table.get(fn_name).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            if !super::common::func_has_memo_cache(func, interns) {
                target_set.insert(fn_name.clone());
                targets.push((fn_name.clone(), ScopeAnchor::SyntheticHookEntry));
            }
        }
        let hookless_targets: Vec<JsName> = if let Some(ctx) = cache_ctx.as_mut() {
            let prog_eq = ctx
                .digest_state
                .program_react_equiv(live, table, funcs, Some(ctx.cache));
            let mut kh = Hasher128::new();
            kh.write(b"mires.react.hookless_targets.v1\0");
            kh.write(&prog_eq.to_bytes());
            kh.write(&ctx.heap_digest.to_bytes());
            kh.write(&ctx.items_digest.to_bytes());
            kh.write(&ctx.rcfree_digest.to_bytes());
            kh.write(&ctx.live_digest.to_bytes());
            kh.write(&ctx.table_meta_digest.to_bytes());
            kh.write(&(target_set.len() as u64).to_le_bytes());
            for n in &target_set {
                crate::link::thin_lto::stage2::post_o_cache::hash_str_lp(&mut kh, n.as_str());
            }
            let key = kh.finish();
            if let Some(hit) = ctx.cache.get_react_hookless_targets(key) {
                (*hit).clone()
            } else {
                let computed = collect_registered_hookless_component_targets(
                    table,
                    funcs,
                    live,
                    items,
                    facts,
                    &target_set,
                );
                ctx.cache
                    .insert_react_hookless_targets(key, Arc::new(computed.clone()));
                computed
            }
        } else {
            collect_registered_hookless_component_targets(
                table,
                funcs,
                live,
                items,
                facts,
                &target_set,
            )
        };
        for fn_name in hookless_targets {
            if target_set.insert(fn_name.clone()) {
                targets.push((fn_name, ScopeAnchor::SyntheticHooklessEntry));
            }
        }
    }
    if targets.is_empty() {
        return (BTreeSet::new(), BTreeMap::new());
    }

    let mut touched = BTreeSet::new();
    let mut scopes_by_fn = BTreeMap::new();
    // Deduplicate `orig_ins.clone() + ensure_synth_interns` across components sharing the same
    // `Arc<Interns>` handle (retaining strong `orig_arc` so `Arc::ptr_eq` is ABA-free).
    let mut synth_ins_pool: Vec<(Arc<Interns>, Arc<Interns>, Hash128)> = Vec::new();

    for (fn_name, anchor) in targets {
        let cache_key: Option<Hash128> = if let Some(ctx) = cache_ctx.as_mut() {
            let fn_policy = funcs
                .get(&fn_name)
                .and_then(|r| r.as_ref().ok())
                .map(VerifiedFunc::carrier_policy);
            if let (Some(local_raw), Some(policy)) =
                (ctx.digest_state.local_raw_of(&fn_name), fn_policy)
            {
                let prog_eq =
                    ctx.digest_state
                        .program_react_equiv(live, table, funcs, Some(ctx.cache));
                let mut kh = Hasher128::new();
                kh.write(b"mires.react.scope_fn.v3\0");
                kh.write(&local_raw.to_bytes());
                crate::link::thin_lto::stage2::post_o_cache::hash_carrier_policy(&mut kh, policy);
                hash_scope_anchor(&mut kh, anchor);
                kh.write(&[u8::from(strip_empty_c0)]);
                kh.write(&prog_eq.to_bytes());
                kh.write(&ctx.heap_digest.to_bytes());
                kh.write(&ctx.items_digest.to_bytes());
                kh.write(&ctx.rcfree_digest.to_bytes());
                kh.write(&ctx.live_digest.to_bytes());
                kh.write(&ctx.table_meta_digest.to_bytes());
                let key = kh.finish();
                if let Some(hit) = ctx.cache.get_react_scopes_fn(key) {
                    let applied = match hit {
                        CachedReactScopeResult::Unchanged => true,
                        CachedReactScopeResult::Modified {
                            func: cached_fn,
                            synth_ids_hash,
                            scope_count,
                        } => {
                            let next_ins_opt: Option<Arc<Interns>> = if let Some(expected_ids) =
                                synth_ids_hash
                            {
                                table.get(&fn_name).and_then(|it| {
                                    if let Some(orig_arc) = super::extract_linked_interns_arc(it) {
                                        if let Some((_, synth_arc, ids_h)) = synth_ins_pool
                                            .iter()
                                            .find(|(a, _, _)| Arc::ptr_eq(a, &orig_arc))
                                        {
                                            (*ids_h == expected_ids).then(|| Arc::clone(synth_arc))
                                        } else {
                                            let mut next_ins = (*orig_arc).clone();
                                            let ids_h = ensure_synth_interns(&mut next_ins)
                                                .content_digest();
                                            let synth_arc = Arc::new(next_ins);
                                            synth_ins_pool.push((
                                                orig_arc,
                                                Arc::clone(&synth_arc),
                                                ids_h,
                                            ));
                                            (ids_h == expected_ids).then_some(synth_arc)
                                        }
                                    } else {
                                        let orig_ins = it.jir.interns()?;
                                        let mut next_ins = orig_ins.clone();
                                        let ids = ensure_synth_interns(&mut next_ins);
                                        (ids.content_digest() == expected_ids)
                                            .then(|| Arc::new(next_ins))
                                    }
                                })
                            } else {
                                None
                            };
                            if synth_ids_hash.is_some() && next_ins_opt.is_none() {
                                false
                            } else {
                                if let Some(next_ins_arc) = next_ins_opt {
                                    if let Some(item) = table.get_mut(&fn_name) {
                                        item.jir.use_shared_interns(next_ins_arc);
                                    }
                                }
                                if let Some(Ok(slot)) = funcs.get_mut(&fn_name) {
                                    *slot = (*cached_fn).clone();
                                    if scope_count > 0 {
                                        scopes_by_fn.insert(fn_name.clone(), scope_count);
                                    }
                                    touched.insert(fn_name.clone());
                                    ctx.digest_state
                                        .update_touched_one_local(&fn_name, table, funcs);
                                    true
                                } else {
                                    false
                                }
                            }
                        }
                    };
                    if applied {
                        continue;
                    }
                }
                Some(key)
            } else {
                None
            }
        } else {
            None
        };

        let Some(orig_interns) = table.get(&fn_name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        // Clear unreachable blocks left by `prune_invoke`, eliminate trivial single-incoming-arg
        // non-entry block parameters, and forward immutable local `Aggregate` field projections so
        // `ObjLit` props, `Box::new` closures, local cells, and scalar struct fields absorb cleanly
        // into their consuming scopes without false dead-unwind uses or redundant `{ x, y }`
        // allocations. Commit this semantics-preserving cleanup into `funcs` BEFORE planning so
        // interprocedural analyses (`is_read_only_gc_result`) see the exact compacted `ValueId`s.
        let mut work_anchor = anchor;
        let pre_cleanup_committed = {
            let Some(Ok(func_mut)) = funcs.get_mut(&fn_name) else {
                continue;
            };
            let cleanup_outcome = try_rewrite_func_with_interns(
                func_mut,
                orig_interns,
                |candidate| {
                    let c1 = cleanup_c0_cfg_and_params(candidate);
                    let c2 = forward_immutable_aggregate_fields(
                        candidate,
                        orig_interns,
                        heap,
                        &facts.committed_rcfree,
                    );
                    let c3 = cse_immutable_str_as_str(
                        candidate,
                        orig_interns,
                        heap,
                        &facts.committed_rcfree,
                    );
                    (c1 || c2 || c3).then_some((
                        (),
                        Evidence::StructuralOnly(
                            "React c(0) pre-planning CFG/param/aggregate/str-view cleanup; structural SSA transformation",
                        ),
                    ))
                },
            );
            if let TxOutcome::Committed { func: updated, .. } = cleanup_outcome {
                if let ScopeAnchor::C0(ref mut c0) = work_anchor {
                    let Some(new_idx) = updated.blocks[c0.block]
                        .plain_ops
                        .iter()
                        .position(|op| is_memo_cache_alloc(op, orig_interns).is_some())
                    else {
                        continue;
                    };
                    c0.op_idx = new_idx;
                    c0.result = updated.blocks[c0.block].plain_ops[new_idx].result;
                }
                *func_mut = updated;
                true
            } else {
                false
            }
        };
        if pre_cleanup_committed {
            touched.insert(fn_name.clone());
        }

        let mut committed_synth_ids: Option<Hash128> = None;
        let mut committed_scope_count: u32 = 0;
        let mut main_committed = false;

        if let Some(Ok(func)) = funcs.get(&fn_name) {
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

            // Gate synthetic hookless memoization on real derived computation (`ScopeKind::Derived`):
            // lightweight pure-JSX leaf components without hooks or explicit `c(0)` anchors mount
            // fresh in large lists with 0% mount hit rate, so allocating a `c(K)` cache array on them
            // adds overhead without saving derived work.
            let skip_hookless = matches!(work_anchor, ScopeAnchor::SyntheticHooklessEntry)
                && !scopes.iter().any(|s| s.kind == ScopeKind::Derived);
            if !skip_hookless {
                let mut next_interns = orig_interns.clone();
                let ids = ensure_synth_interns(&mut next_interns);
                let shared_plan = plan_shared_deps(
                    func,
                    &next_interns,
                    heap,
                    &facts.committed_rcfree,
                    &facts.element_ctors,
                    &scopes,
                );
                let total_slots = shared_plan.total_slots(&scopes);
                if total_slots <= MAX_TOTAL_SLOTS {
                    if let Some(Ok(func_mut)) = funcs.get_mut(&fn_name) {
                        let outcome = if total_slots == 0 {
                            match work_anchor {
                                ScopeAnchor::C0(c0) if strip_empty_c0 => {
                                    Some(try_run_plan_with_interns(
                                        func_mut,
                                        &next_interns,
                                        |_| Decision::Rewrite(c0),
                                        |candidate, anchor| {
                                            remove_c0_anchor(
                                                candidate,
                                                &next_interns.types,
                                                anchor,
                                            );
                                            (
                                                (),
                                                Evidence::StructuralOnly(
                                                    "strip empty React c(0) anchor; structural SSA transformation",
                                                ),
                                            )
                                        },
                                    ))
                                }
                                _ => None,
                            }
                        } else {
                            Some(try_rewrite_func_with_interns(
                                func_mut,
                                &next_interns,
                                |candidate| {
                                    apply_planned_scopes(
                                        candidate,
                                        ScopeApplyEnv {
                                            interns: &next_interns,
                                            heap,
                                            rcfree: &facts.committed_rcfree,
                                            ids: &ids,
                                        },
                                        work_anchor,
                                        &scopes,
                                        &shared_plan,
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
                                },
                            ))
                        };

                        if let Some(TxOutcome::Committed { func: updated, .. }) = outcome {
                            let ids_digest = ids.content_digest();
                            if let Some(item) = table.get_mut(&fn_name) {
                                item.jir.use_interns(next_interns);
                            }
                            *func_mut = updated;
                            let sc = scopes.len() as u32;
                            if sc > 0 {
                                scopes_by_fn.insert(fn_name.clone(), sc);
                            }
                            touched.insert(fn_name.clone());
                            committed_synth_ids = Some(ids_digest);
                            committed_scope_count = sc;
                            main_committed = true;
                        }
                    }
                }
            }
        }

        if let Some(ctx) = cache_ctx.as_mut() {
            if main_committed || pre_cleanup_committed {
                ctx.digest_state
                    .update_touched_one_local(&fn_name, table, funcs);
                if let (Some(key), Some(Ok(cur_fn))) = (cache_key, funcs.get(&fn_name)) {
                    ctx.cache.insert_react_scopes_fn(
                        key,
                        CachedReactScopeResult::Modified {
                            func: Arc::new(cur_fn.clone()),
                            synth_ids_hash: committed_synth_ids,
                            scope_count: committed_scope_count,
                        },
                    );
                }
            } else if let Some(key) = cache_key {
                ctx.cache
                    .insert_react_scopes_fn(key, CachedReactScopeResult::Unchanged);
            }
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

fn is_forwardable_agg_field_ty(
    interns: &Interns,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
    ty: TypeId,
) -> bool {
    let types = &interns.types;
    if ty_needs_effective_drop(types, heap, committed_rcfree, ty) {
        return false;
    }
    // Only forward direct value-copied scalars, handles, and thin immutable refs (`!is_indirect &&
    // !needs_clone`) so `Copy(src)` cannot create a shared mutable JS object alias.
    if types
        .get(types.peeled(ty))
        .is_some_and(|d| d.js.is_indirect || d.js.needs_clone)
    {
        return false;
    }
    is_host_handle_like(types, ty)
        || is_plain_primitive_scalar(types, ty)
        || is_thin_str_ref(types, heap, ty)
        || is_deeply_freeze_with_rcfree(interns, heap, ty, committed_rcfree, 16)
}

struct AggForwardFacts {
    doms: Dominators,
    du: DefsAndUses,
    mutated_vals: BTreeSet<ValueId>,
    moved_vals: BTreeSet<ValueId>,
    cell_alloc_count: BTreeMap<CellId, usize>,
    cell_stores: BTreeMap<CellId, Vec<(RBlockId, usize, ValueId)>>,
    cell_loads: BTreeMap<CellId, Vec<ValueId>>,
    cell_unsafe: BTreeSet<CellId>,
    cell_has_drop: BTreeSet<CellId>,
    agg_fields: BTreeMap<ValueId, Vec<ValueId>>,
}

impl AggForwardFacts {
    fn collect(
        func: &Func,
        interns: &Interns,
        heap: &HeapPlan,
        committed_rcfree: &BTreeSet<TypeId>,
    ) -> Self {
        let doms = Dominators::of(func);
        let du = build_defs_and_uses(func);
        let types = &interns.types;
        let mut mutated_vals: BTreeSet<ValueId> = BTreeSet::new();
        let mut moved_vals: BTreeSet<ValueId> = BTreeSet::new();
        let mut cell_alloc_count: BTreeMap<CellId, usize> = BTreeMap::new();
        let mut cell_stores: BTreeMap<CellId, Vec<(RBlockId, usize, ValueId)>> = BTreeMap::new();
        let mut cell_loads: BTreeMap<CellId, Vec<ValueId>> = BTreeMap::new();
        let mut cell_unsafe: BTreeSet<CellId> = BTreeSet::new();
        let mut cell_has_drop: BTreeSet<CellId> = BTreeSet::new();
        let mut agg_fields: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();

        for (bi, blk) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            for (oi, op) in blk.all_ops().enumerate() {
                match &op.kind {
                    OpKind::Move(src) => {
                        moved_vals.insert(*src);
                    }
                    OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                        mutated_vals.insert(*base);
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
                    } => {
                        let view_ty = op.result.map_or(func.values[*v].ty, |r| func.values[r].ty);
                        if *mutable
                            || !shared_view_is_freeze(interns, heap, view_ty, committed_rcfree)
                        {
                            mutated_vals.insert(*v);
                        }
                    }
                    OpKind::CellAlloc(cell) => {
                        *cell_alloc_count.entry(*cell).or_insert(0) += 1;
                    }
                    OpKind::CellStore { cell, v } => {
                        cell_stores.entry(*cell).or_default().push((bi, oi, *v));
                    }
                    OpKind::CellLoad(cell) => {
                        if let Some(res) = op.result {
                            cell_loads.entry(*cell).or_default().push(res);
                        }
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
                        let view_ty = op
                            .result
                            .map_or(func.cells[*cell].ty, |r| func.values[r].ty);
                        if *mutable
                            || !shared_view_is_freeze(interns, heap, view_ty, committed_rcfree)
                        {
                            cell_unsafe.insert(*cell);
                        }
                    }
                    OpKind::Drop {
                        root: Root::Cell(cell),
                        glue,
                        ..
                    } => {
                        cell_has_drop.insert(*cell);
                        if !matches!(glue, DropGlue::None) {
                            cell_unsafe.insert(*cell);
                        }
                    }
                    OpKind::Aggregate {
                        ty,
                        variant: 0,
                        active_field: None,
                        fields,
                    } => {
                        if let Some(res) = op.result {
                            let is_struct_or_tuple = matches!(
                                types.get(types.peeled(*ty)).map(|d| &d.kind),
                                Some(
                                    TypeKind::Tuple(_)
                                        | TypeKind::Adt {
                                            kind: AdtKind::Struct { .. },
                                            ..
                                        }
                                )
                            );
                            if is_struct_or_tuple {
                                agg_fields.insert(res, fields.clone());
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut facts = Self {
            doms,
            du,
            mutated_vals,
            moved_vals,
            cell_alloc_count,
            cell_stores,
            cell_loads,
            cell_unsafe,
            cell_has_drop,
            agg_fields,
        };
        let eligible: BTreeSet<ValueId> = facts
            .agg_fields
            .keys()
            .copied()
            .filter(|&v| facts.is_agg_strictly_readonly(func, interns, heap, committed_rcfree, v))
            .collect();
        facts.agg_fields.retain(|v, _| eligible.contains(v));
        facts
    }

    fn is_agg_strictly_readonly(
        &self,
        func: &Func,
        interns: &Interns,
        heap: &HeapPlan,
        committed_rcfree: &BTreeSet<TypeId>,
        root_agg: ValueId,
    ) -> bool {
        let mut work = vec![root_agg];
        let mut seen_vals = BTreeSet::from([root_agg]);
        let mut seen_cells = BTreeSet::new();
        while let Some(v) = work.pop() {
            if self.mutated_vals.contains(&v) || self.du.term_uses[v] {
                return false;
            }
            for &(ubi, uoi) in &self.du.uses[v] {
                if !self.doms.is_reachable(ubi) {
                    continue;
                }
                let Some(uop) = func.blocks[ubi].plain_ops.get(uoi) else {
                    return false;
                };
                match &uop.kind {
                    OpKind::Field {
                        base,
                        variant: None,
                        ..
                    } if *base == v => {}
                    OpKind::BorrowView {
                        root: Root::Value(base),
                        mutable: false,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(base),
                        mutable: false,
                        ..
                    } if *base == v => {
                        let view_ty = uop
                            .result
                            .map_or(func.values[*base].ty, |r| func.values[r].ty);
                        if !shared_view_is_freeze(interns, heap, view_ty, committed_rcfree) {
                            return false;
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(base),
                        glue: DropGlue::None,
                        ..
                    } if *base == v => {}
                    OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                        let Some(res) = uop.result else {
                            return false;
                        };
                        if seen_vals.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::CellStore { cell, v: sv } if *sv == v => {
                        if self.cell_unsafe.contains(cell)
                            || self.cell_alloc_count.get(cell).copied().unwrap_or(0) > 1
                            || self.cell_stores.get(cell).map_or(0, Vec::len) != 1
                        {
                            return false;
                        }
                        if seen_cells.insert(*cell) {
                            if let Some(loads) = self.cell_loads.get(cell) {
                                for &lv in loads {
                                    if seen_vals.insert(lv) {
                                        work.push(lv);
                                    }
                                }
                            }
                        }
                    }
                    _ => return false,
                }
            }
        }
        true
    }

    fn dominates_pos(&self, src: ValueId, use_bi: RBlockId, use_oi: usize) -> bool {
        match self.du.defs[src] {
            None => true,
            Some((db, do_)) => self.doms.dominates(db, use_bi) && (db != use_bi || do_ < use_oi),
        }
    }

    fn resolve_agg(
        &self,
        func: &Func,
        mut cur: ValueId,
        use_bi: RBlockId,
        use_oi: usize,
    ) -> Option<ValueId> {
        for _ in 0..8 {
            if self.mutated_vals.contains(&cur) {
                return None;
            }
            if self.agg_fields.contains_key(&cur) {
                return Some(cur);
            }
            let (db, do_) = self.du.defs[cur]?;
            let dop = func.blocks[db].op(do_)?;
            match &dop.kind {
                OpKind::Copy(s) | OpKind::Move(s) => cur = *s,
                OpKind::CellLoad(cell) => {
                    if self.cell_unsafe.contains(cell)
                        || self.cell_alloc_count.get(cell).copied().unwrap_or(0) > 1
                    {
                        return None;
                    }
                    let stores = self.cell_stores.get(cell)?;
                    if stores.len() != 1 {
                        return None;
                    }
                    let (sb, so, sv) = stores[0];
                    if !self.doms.dominates(sb, use_bi) || (sb == use_bi && so >= use_oi) {
                        return None;
                    }
                    cur = sv;
                }
                _ => return None,
            }
        }
        None
    }
}

enum AggRewrite {
    CopyField(RBlockId, usize, ValueId),
    PeelBorrow(RBlockId, usize, ValueId),
}

fn collect_agg_rewrites(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
    facts: &AggForwardFacts,
) -> Vec<AggRewrite> {
    let types = &interns.types;
    let mut rewrites = Vec::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !facts.doms.is_reachable(bi) {
            continue;
        }
        for (oi, op) in blk.plain_ops.iter().enumerate() {
            match &op.kind {
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    let Some(res) = op.result else { continue };
                    let Some(agg_v) = facts.resolve_agg(func, *base, bi, oi) else {
                        continue;
                    };
                    let Some(&src) = facts
                        .agg_fields
                        .get(&agg_v)
                        .and_then(|fs| fs.get(*field as usize))
                    else {
                        continue;
                    };
                    if facts.mutated_vals.contains(&src)
                        || facts.moved_vals.contains(&src)
                        || !facts.dominates_pos(src, bi, oi)
                    {
                        continue;
                    }
                    let src_def = func.values[src];
                    let res_def = func.values[res];
                    if src_def.ty == res_def.ty
                        && src_def.carrier == res_def.carrier
                        && is_forwardable_agg_field_ty(interns, heap, committed_rcfree, src_def.ty)
                    {
                        rewrites.push(AggRewrite::CopyField(bi, oi, src));
                    }
                }
                OpKind::BorrowView {
                    root,
                    path,
                    mutable: false,
                }
                | OpKind::RawView {
                    root,
                    path,
                    mutable: false,
                } => {
                    let Some(Proj::Field { field: fi, .. }) = path.first().copied() else {
                        continue;
                    };
                    let agg_v = match *root {
                        Root::Value(base) => facts.resolve_agg(func, base, bi, oi),
                        Root::Cell(cell) => {
                            if facts.cell_unsafe.contains(&cell)
                                || facts.cell_alloc_count.get(&cell).copied().unwrap_or(0) > 1
                            {
                                None
                            } else if let Some(stores) = facts.cell_stores.get(&cell) {
                                if stores.len() == 1 {
                                    let (sb, so, sv) = stores[0];
                                    if facts.doms.dominates(sb, bi) && (sb != bi || so < oi) {
                                        facts.resolve_agg(func, sv, bi, oi)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        }
                    };
                    let Some(agg_v) = agg_v else { continue };
                    let Some(&src) = facts
                        .agg_fields
                        .get(&agg_v)
                        .and_then(|fs| fs.get(fi as usize))
                    else {
                        continue;
                    };
                    if facts.mutated_vals.contains(&src)
                        || facts.moved_vals.contains(&src)
                        || !facts.dominates_pos(src, bi, oi)
                    {
                        continue;
                    }
                    let src_ty = func.values[src].ty;
                    // JIR-R verifier forbids `Root::Value(v)` with empty `path` on a direct
                    // (non-indirect) value; only peel when a remaining projection exists or `src`
                    // itself is indirect and strictly unmutated.
                    let place_valid =
                        path.len() > 1 || types.get(src_ty).is_some_and(|d| d.js.is_indirect);
                    if place_valid && shared_view_is_freeze(interns, heap, src_ty, committed_rcfree)
                    {
                        rewrites.push(AggRewrite::PeelBorrow(bi, oi, src));
                    }
                }
                _ => {}
            }
        }
    }
    rewrites
}

fn sweep_dead_agg_ops(
    func: &mut Func,
    types: &TypeTable,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
    facts: &AggForwardFacts,
) -> bool {
    let du_post = build_defs_and_uses(func);
    let mut live_cell_reads: BTreeSet<CellId> = BTreeSet::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !facts.doms.is_reachable(bi) {
            continue;
        }
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::CellLoad(c)
                | OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::Drop {
                    root: Root::Cell(c),
                    ..
                } => {
                    live_cell_reads.insert(*c);
                }
                _ => {}
            }
        }
    }
    let mut swept = false;
    for (bi, blk) in func.blocks.iter_enumerated_mut() {
        if !facts.doms.is_reachable(bi) {
            continue;
        }
        let before = blk.plain_ops.len();
        blk.plain_ops.retain(|op| match &op.kind {
            OpKind::CellStore { cell, .. }
                if !live_cell_reads.contains(cell)
                    && !facts.cell_has_drop.contains(cell)
                    && !facts.cell_unsafe.contains(cell) =>
            {
                false
            }
            OpKind::Aggregate { ty, .. } => {
                let Some(res) = op.result else { return true };
                let dead = du_post.uses[res].is_empty()
                    && !du_post.term_uses[res]
                    && !ty_needs_effective_drop(types, heap, committed_rcfree, *ty);
                !dead
            }
            _ => true,
        });
        if blk.plain_ops.len() != before {
            swept = true;
        }
    }
    swept
}

/// Forwards immutable local `OpKind::Aggregate` (struct/tuple) field projections and shared
/// freeze `BorrowView`/`RawView` field borrows directly to their source field operands, then
/// removes dead zero-use pure `OpKind::Aggregate` ops.
///
/// Fail-closed: an `Aggregate` is eligible only when every transitive use (through `Copy`, `Move`,
/// and single-store non-unsafe local cells) is a read-only `Field`, immutable freeze
/// `BorrowView`/`RawView`, or noop `Drop` — never escaping into calls, terminators, or mutations.
pub(super) fn forward_immutable_aggregate_fields(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
) -> bool {
    let mut changed_any = false;
    for _ in 0..4 {
        let facts = AggForwardFacts::collect(func, interns, heap, committed_rcfree);
        if facts.agg_fields.is_empty() {
            break;
        }
        let rewrites = collect_agg_rewrites(func, interns, heap, committed_rcfree, &facts);
        let mut pass_changed = !rewrites.is_empty();
        for rw in rewrites {
            match rw {
                AggRewrite::CopyField(bi, oi, src) => {
                    func.blocks[bi].plain_ops[oi].kind = OpKind::Copy(src);
                }
                AggRewrite::PeelBorrow(bi, oi, src) => {
                    match &mut func.blocks[bi].plain_ops[oi].kind {
                        OpKind::BorrowView { root, path, .. }
                        | OpKind::RawView { root, path, .. } => {
                            *root = Root::Value(src);
                            path.remove(0);
                        }
                        _ => {}
                    }
                }
            }
        }
        if sweep_dead_agg_ops(func, &interns.types, heap, committed_rcfree, &facts) {
            pass_changed = true;
        }
        if pass_changed {
            changed_any = true;
        } else {
            break;
        }
    }

    if changed_any {
        crate::opt::dce::cleanup::compact_values(func);
    }
    changed_any
}

/// Deduplicates dominated `NativeStrAsStr` / `StringAsStr` calls reading the same provably
/// unmutated `Freeze` string value or single-store cell into `OpKind::Copy` of the dominating
/// `&str` result so downstream memo scopes share one canonical `&str` dependency slot.
fn cse_immutable_str_as_str(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
) -> bool {
    let doms = Dominators::of(func);
    let du = build_defs_and_uses(func);
    let mut cell_alloc_count: BTreeMap<CellId, usize> = BTreeMap::new();
    let mut cell_stores: BTreeMap<CellId, Vec<(RBlockId, usize)>> = BTreeMap::new();
    let mut cell_unsafe: BTreeSet<CellId> = BTreeSet::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for (oi, op) in blk.all_ops().enumerate() {
            match &op.kind {
                OpKind::CellAlloc(cell) => {
                    *cell_alloc_count.entry(*cell).or_insert(0) += 1;
                }
                OpKind::CellStore { cell, .. } => {
                    cell_stores.entry(*cell).or_default().push((bi, oi));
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
                    let view_ty = op
                        .result
                        .map_or(func.cells[*cell].ty, |r| func.values[r].ty);
                    if *mutable || !shared_view_is_freeze(interns, heap, view_ty, committed_rcfree)
                    {
                        cell_unsafe.insert(*cell);
                    }
                }
                OpKind::Drop {
                    root: Root::Cell(cell),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    cell_unsafe.insert(*cell);
                }
                _ => {}
            }
        }
    }

    let is_unmutated_str_val = |root_v: ValueId| -> bool {
        if !is_deeply_freeze_with_rcfree(interns, heap, func.values[root_v].ty, committed_rcfree, 8)
        {
            return false;
        }
        let mut work = vec![root_v];
        let mut seen = BTreeSet::from([root_v]);
        while let Some(v) = work.pop() {
            if du.term_uses[v] {
                return false;
            }
            for &(ubi, uoi) in &du.uses[v] {
                if !doms.is_reachable(ubi) {
                    continue;
                }
                let Some(uop) = func.blocks[ubi].plain_ops.get(uoi) else {
                    return false;
                };
                match &uop.kind {
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::NativeStrAsStr | StandardOperation::StringAsStr,
                            ),
                        args,
                        ..
                    } if args.len() == 1 && args[0] == v => {}
                    OpKind::BorrowView {
                        root: Root::Value(base),
                        mutable: false,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(base),
                        mutable: false,
                        ..
                    } if *base == v => {
                        let view_ty = uop
                            .result
                            .map_or(func.values[*base].ty, |r| func.values[r].ty);
                        if !shared_view_is_freeze(interns, heap, view_ty, committed_rcfree) {
                            return false;
                        }
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        ..
                    } if *base == v => {}
                    OpKind::Drop {
                        root: Root::Value(base),
                        glue: DropGlue::None,
                        ..
                    } if *base == v => {}
                    OpKind::Copy(s) if *s == v => {
                        let Some(res) = uop.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    _ => return false,
                }
            }
        }
        true
    };

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum StrSource {
        Value(ValueId),
        Cell(CellId),
    }

    let resolve_str_source =
        |mut cur: ValueId, use_bi: RBlockId, use_oi: usize| -> Option<StrSource> {
            for _ in 0..8 {
                if let Some((db, do_)) = du.defs[cur] {
                    if let Some(dop) = func.blocks[db].plain_ops.get(do_) {
                        match &dop.kind {
                            OpKind::Copy(s) => {
                                cur = *s;
                                continue;
                            }
                            OpKind::BorrowView {
                                root: Root::Value(base),
                                path,
                                mutable: false,
                            } if path.is_empty() => {
                                cur = *base;
                                continue;
                            }
                            OpKind::BorrowView {
                                root: Root::Cell(cell),
                                path,
                                mutable: false,
                            } if path.is_empty() => {
                                if cell_unsafe.contains(cell)
                                    || cell_alloc_count.get(cell).copied().unwrap_or(0) > 1
                                {
                                    return None;
                                }
                                let stores = cell_stores.get(cell)?;
                                if stores.len() != 1 {
                                    return None;
                                }
                                let (sb, so) = stores[0];
                                if doms.dominates(sb, use_bi) && (sb != use_bi || so < use_oi) {
                                    return Some(StrSource::Cell(*cell));
                                }
                                return None;
                            }
                            _ => {}
                        }
                    }
                }
                return is_unmutated_str_val(cur).then_some(StrSource::Value(cur));
            }
            None
        };

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    struct StrAsStrKey {
        src: StrSource,
        ty: TypeId,
        carrier: Carrier,
    }
    #[derive(Clone, Copy)]
    struct StrAsStrSite {
        block: RBlockId,
        op_idx: usize,
        result: ValueId,
    }

    let mut sites: BTreeMap<StrAsStrKey, Vec<StrAsStrSite>> = BTreeMap::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for (oi, op) in blk.plain_ops.iter().enumerate() {
            let Some(res) = op.result else { continue };
            let OpKind::Call {
                args,
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::NativeStrAsStr | StandardOperation::StringAsStr,
                    ),
                ..
            } = &op.kind
            else {
                continue;
            };
            if args.len() != 1 {
                continue;
            }
            let Some(src) = resolve_str_source(args[0], bi, oi) else {
                continue;
            };
            let rdef = func.values[res];
            sites
                .entry(StrAsStrKey {
                    src,
                    ty: rdef.ty,
                    carrier: rdef.carrier,
                })
                .or_default()
                .push(StrAsStrSite {
                    block: bi,
                    op_idx: oi,
                    result: res,
                });
        }
    }

    let mut rewrites: Vec<(RBlockId, usize, ValueId)> = Vec::new();
    for group in sites.values() {
        if group.len() < 2 {
            continue;
        }
        for site in group {
            if let Some(dom) = group.iter().find(|dom| {
                dom.result != site.result
                    && doms.dominates(dom.block, site.block)
                    && (dom.block != site.block || dom.op_idx < site.op_idx)
            }) {
                rewrites.push((site.block, site.op_idx, dom.result));
            }
        }
    }
    if rewrites.is_empty() {
        return false;
    }
    for (bi, oi, dom_res) in rewrites {
        func.blocks[bi].plain_ops[oi].kind = OpKind::Copy(dom_res);
    }
    true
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
    anchor: ScopeAnchor,
}

struct LiveCallerEscapeFacts {
    direct_callers: BTreeMap<JsName, BTreeSet<JsName>>,
    escaped_fns: BTreeSet<JsName>,
    non_cb1_escaped_fns: BTreeSet<JsName>,
    cb1_ref_counts: BTreeMap<JsName, usize>,
}

fn collect_live_callers_and_escapes(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    active_live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> LiveCallerEscapeFacts {
    let callers: Vec<&JsName> = active_live.iter().collect();
    let scan_one = |&caller: &&JsName| -> (Vec<JsName>, Vec<JsName>, Vec<JsName>, Vec<JsName>) {
        let mut called = Vec::new();
        let mut escaped = Vec::new();
        let mut non_cb1 = Vec::new();
        let mut cb1 = Vec::new();
        let Some(caller_item) = table.get(caller) else {
            return (called, escaped, non_cb1, cb1);
        };
        let (Some(Ok(func)), Some(interns)) = (funcs.get(caller), caller_item.jir.interns()) else {
            for r in &caller_item.refs {
                escaped.push(r.clone());
                non_cb1.push(r.clone());
            }
            return (called, escaped, non_cb1, cb1);
        };
        if caller_item.kind != ItemKind::Fn {
            for r in &caller_item.refs {
                escaped.push(r.clone());
                non_cb1.push(r.clone());
            }
            return (called, escaped, non_cb1, cb1);
        }
        let doms = (func.blocks.len() > 1).then(|| Dominators::of(func));
        for (bi, blk) in func.blocks.iter_enumerated() {
            if let Some(ref d) = doms {
                if !d.is_reachable(bi) {
                    continue;
                }
            }
            for op in blk.all_ops() {
                match &op.kind {
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        semantic: CallSemantic::Ordinary,
                        ..
                    } => {
                        if let Some(cname) = interns.str(*link_name) {
                            called.push(JsName::new(cname.to_owned()));
                        }
                    }
                    OpKind::Call { args, .. } => {
                        if let Some(intr) = call_host_intrinsic(op, interns) {
                            let is_cb1 = matches!(intr, HostIntrinsic::Callback1);
                            if matches!(
                                intr,
                                HostIntrinsic::Once
                                    | HostIntrinsic::Init
                                    | HostIntrinsic::BoxRef
                                    | HostIntrinsic::Try
                                    | HostIntrinsic::Callback0
                                    | HostIntrinsic::Callback1
                                    | HostIntrinsic::Callback2
                                    | HostIntrinsic::Callback3
                                    | HostIntrinsic::Callback4
                                    | HostIntrinsic::CallbackMut
                                    | HostIntrinsic::CallbackOnce
                                    | HostIntrinsic::CallbackDisposable
                                    | HostIntrinsic::CallbackScoped
                                    | HostIntrinsic::CallbackScopedMut
                                    | HostIntrinsic::CallbackScopedOnce
                            ) {
                                for &a in args {
                                    if let Some(cfn) =
                                        resolve_closure_fn_name(func.values[a].ty, interns, items)
                                    {
                                        escaped.push(cfn.clone());
                                        if is_cb1 {
                                            cb1.push(cfn);
                                        } else {
                                            non_cb1.push(cfn);
                                        }
                                    }
                                    if let Some(TypeKind::FnDef {
                                        instance: Some(inst),
                                        ..
                                    }) = interns
                                        .types
                                        .get(interns.types.peeled(func.values[a].ty))
                                        .map(|d| &d.kind)
                                    {
                                        if let Some(s) = interns.str(inst.link_name) {
                                            let nm = JsName::new(s.to_owned());
                                            escaped.push(nm.clone());
                                            if is_cb1 {
                                                cb1.push(nm);
                                            } else {
                                                non_cb1.push(nm);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Cast { v, .. } => {
                        if let Some(TypeKind::FnDef {
                            instance: Some(inst),
                            ..
                        }) = interns
                            .types
                            .get(interns.types.peeled(func.values[*v].ty))
                            .map(|d| &d.kind)
                        {
                            if let Some(s) = interns.str(inst.link_name) {
                                let nm = JsName::new(s.to_owned());
                                escaped.push(nm.clone());
                                non_cb1.push(nm);
                            }
                        }
                    }
                    OpKind::Const(tree) => {
                        let mut stack = vec![tree];
                        while let Some(node) = stack.pop() {
                            match node {
                                ConstTree::Global {
                                    target: GlobalReference::Function(target),
                                    ..
                                } => {
                                    if let Some(s) = interns.str(target.link_name) {
                                        let nm = JsName::new(s.to_owned());
                                        escaped.push(nm.clone());
                                        non_cb1.push(nm);
                                    }
                                }
                                ConstTree::Aggregate(elems)
                                | ConstTree::Variant { fields: elems, .. }
                                | ConstTree::Slice(elems)
                                | ConstTree::ConstSlot {
                                    elements: elems, ..
                                } => {
                                    for e in elems {
                                        stack.push(e);
                                    }
                                }
                                ConstTree::Reference(inner)
                                | ConstTree::Dyn { data: inner, .. } => {
                                    stack.push(inner);
                                }
                                ConstTree::Unit
                                | ConstTree::Scalar { .. }
                                | ConstTree::Str(_)
                                | ConstTree::Global { .. }
                                | ConstTree::Address(_)
                                | ConstTree::SliceAddress { .. }
                                | ConstTree::StaticField { .. }
                                | ConstTree::StaticSlice { .. } => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        (called, escaped, non_cb1, cb1)
    };

    let partials = if callers.len() >= 16 && crate::par::num_threads() > 1 {
        crate::par::map(&callers, scan_one)
    } else {
        callers.iter().map(scan_one).collect()
    };

    let mut direct_callers: BTreeMap<JsName, BTreeSet<JsName>> = BTreeMap::new();
    let mut escaped_fns: BTreeSet<JsName> = BTreeSet::new();
    let mut non_cb1_escaped_fns: BTreeSet<JsName> = BTreeSet::new();
    let mut cb1_ref_counts: BTreeMap<JsName, usize> = BTreeMap::new();
    for (caller, (called, escaped, non_cb1, cb1)) in callers.into_iter().zip(partials) {
        for cname in called {
            direct_callers
                .entry(cname)
                .or_default()
                .insert(caller.clone());
        }
        escaped_fns.extend(escaped);
        non_cb1_escaped_fns.extend(non_cb1);
        for nm in cb1 {
            *cb1_ref_counts.entry(nm).or_insert(0) += 1;
        }
    }
    LiveCallerEscapeFacts {
        direct_callers,
        escaped_fns,
        non_cb1_escaped_fns,
        cb1_ref_counts,
    }
}

fn calls_callee_once_unconditionally(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    caller: &JsName,
    target: &JsName,
) -> bool {
    let (Some(Ok(func)), Some(interns)) = (
        funcs.get(caller),
        table.get(caller).and_then(|it| it.jir.interns()),
    ) else {
        return false;
    };
    let in_loop = super::common::blocks_in_loops(func);
    let doms = Dominators::of(func);
    let mut call_blocks: Vec<RBlockId> = Vec::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in blk.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                semantic: CallSemantic::Ordinary,
                ..
            } = &op.kind
            {
                if interns.str(*link_name) == Some(target.as_str()) {
                    if in_loop[bi.0 as usize] {
                        return false;
                    }
                    call_blocks.push(bi);
                }
            }
        }
    }
    if call_blocks.len() != 1 {
        return false;
    }
    let cbb = call_blocks[0];
    let mut any_ret = false;
    for (bi, blk) in func.blocks.iter_enumerated() {
        if doms.is_reachable(bi) && matches!(blk.term, RTerm::Return(_)) {
            any_ret = true;
            if !doms.dominates(cbb, bi) {
                return false;
            }
        }
    }
    any_ret
}

/// Discovers hookless registered React components (and their sole unconditional non-escaping
/// forwarding bodies) safe to receive a `ScopeAnchor::SyntheticEntry` `react/compiler-runtime::c(K)`
/// cache when `c` is already live.
///
/// Soundness (Rules of Hooks):
/// - A component callback registered via `register_component_raw` (`Callback1`) is invoked only by
///   React's reconciler as a component function.
/// - A forwarded body `B` reached via `sole_returning_direct_callee` from a registered callback is
///   eligible only when `B` is non-exported, non-recursive, never address-taken/escaped, and every
///   reachable direct caller of `B` is strictly a registered-component forwarding wrapper calling
///   `B` unconditionally (outside loops/branches).
fn collect_registered_hookless_component_targets(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
    already_targeted: &BTreeSet<JsName>,
) -> Vec<JsName> {
    let active_live = super::island::compute_post_inline_live(table, funcs, live, items, facts);
    let reg_sites =
        super::island::discover_standalone_registered_components(table, funcs, &active_live, items);
    if reg_sites.is_empty() {
        return Vec::new();
    }

    let LiveCallerEscapeFacts {
        direct_callers,
        escaped_fns,
        non_cb1_escaped_fns,
        cb1_ref_counts,
    } = collect_live_callers_and_escapes(table, funcs, &active_live, items);

    let mut reg_cb_counts: BTreeMap<JsName, usize> = BTreeMap::new();
    for (cb, _) in &reg_sites {
        *reg_cb_counts.entry(cb.clone()).or_insert(0) += 1;
    }
    let reg_cbs: BTreeSet<JsName> = reg_cb_counts.keys().cloned().collect();
    // Build forwarding chains from each registered component callback.
    let mut chain_by_cb: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();
    let mut chain_members: BTreeSet<JsName> = BTreeSet::new();
    for cb in &reg_cbs {
        if !active_live.contains(cb) {
            continue;
        }
        let mut chain = vec![cb.clone()];
        let mut cur = cb.clone();
        for _ in 0..4 {
            if already_targeted.contains(&cur)
                || facts.c0_anchors.contains_key(&cur)
                || facts.unconditional_custom_hooks.contains(&cur)
            {
                break;
            }
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(&cur),
                table.get(&cur).and_then(|it| it.jir.interns()),
            ) else {
                break;
            };
            if super::common::func_has_memo_cache(func, interns) {
                break;
            }
            let Some(next) = super::sole_returning_direct_callee(func, interns) else {
                break;
            };
            if !active_live.contains(&next)
                || chain.contains(&next)
                || reg_cbs.contains(&next)
                || table.get(&next).is_some_and(|it| it.linkage.is_exported())
            {
                break;
            }
            chain.push(next.clone());
            cur = next;
        }
        for f in &chain {
            chain_members.insert(f.clone());
        }
        chain_by_cb.insert(cb.clone(), chain);
    }

    let mut result = Vec::new();
    let mut picked: BTreeSet<JsName> = BTreeSet::new();
    for chain in chain_by_cb.into_values() {
        let Some(target) = chain.last() else {
            continue;
        };
        if chain.iter().any(|m| facts.no_memo_fns.contains(m))
            || picked.contains(target)
            || already_targeted.contains(target)
            || facts.c0_anchors.contains_key(target)
            || facts.unconditional_custom_hooks.contains(target)
            || facts.graph.recursive(target)
            || !facts.produces_jsx.contains(target)
        {
            continue;
        }
        let Some(item) = table.get(target) else {
            continue;
        };
        if item.kind != ItemKind::Fn
            || item.linkage.is_root()
            || item.linkage.is_exported()
            || item.dts.is_some()
        {
            continue;
        }
        let (Some(Ok(tfunc)), Some(tinterns)) = (funcs.get(target), item.jir.interns()) else {
            continue;
        };
        if super::common::func_has_memo_cache(tfunc, tinterns) {
            continue;
        }

        // Every step in the forwarding chain must be non-recursive, non-exported, and only
        // reachable via React component invocation (never escaped to non-React code or called
        // conditionally / inside loops).
        let chain_safe = chain.iter().enumerate().all(|(idx, member)| {
            if facts.graph.recursive(member) {
                return false;
            }
            let Some(m_item) = table.get(member) else {
                return false;
            };
            if m_item.kind != ItemKind::Fn
                || m_item.linkage.is_root()
                || m_item.linkage.is_exported()
                || m_item.dts.is_some()
            {
                return false;
            }
            let callers = direct_callers.get(member);
            if idx == 0 {
                let reg_cnt = reg_cb_counts.get(member).copied().unwrap_or(0);
                let cb1_cnt = cb1_ref_counts.get(member).copied().unwrap_or(0);
                !non_cb1_escaped_fns.contains(member)
                    && cb1_cnt <= reg_cnt
                    && callers.is_none_or(|cs| {
                        cs.iter().all(|c| {
                            (chain_members.contains(c)
                                || facts.c0_anchors.contains_key(c)
                                || facts.unconditional_custom_hooks.contains(c))
                                && calls_callee_once_unconditionally(table, funcs, c, member)
                        })
                    })
            } else {
                !escaped_fns.contains(member)
                    && callers.is_some_and(|cs| {
                        !cs.is_empty()
                            && cs.iter().all(|c| {
                                chain_members.contains(c)
                                    && calls_callee_once_unconditionally(table, funcs, c, member)
                            })
                    })
            }
        });
        if chain_safe && picked.insert(target.clone()) {
            result.push(target.clone());
        }
    }
    result
}

/// Returns `true` when taking a shared (`mutable: false`) `BorrowView`/`RawView` of a value or
/// cell of type `ty` (including `&raw const (*slice)` inside `slice::iter()` and shared `&Rc<T>`
/// over a deeply-`Freeze` payload `T`) cannot mutate `ty` or its pointee via Rust interior
/// mutability (`UnsafeCell` / `Cell` / `RefCell` / `Mutex` / `RwLock` / atomics).
fn shared_view_is_freeze(
    interns: &Interns,
    heap: &HeapPlan,
    ty: TypeId,
    committed_rcfree: &BTreeSet<TypeId>,
) -> bool {
    shared_view_is_freeze_rec(interns, heap, ty, committed_rcfree, 16)
}

fn shared_view_is_freeze_rec(
    interns: &Interns,
    heap: &HeapPlan,
    ty: TypeId,
    committed_rcfree: &BTreeSet<TypeId>,
    depth: u8,
) -> bool {
    if super::common::is_deeply_freeze_with_rcfree(interns, heap, ty, committed_rcfree, depth) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let table = &interns.types;
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if crate::analysis::heap::is_unsafe_cell_descriptor(desc, interns)
        || matches!(
            desc.candidate(),
            RepresentationCandidate::RefCell
                | RepresentationCandidate::RefCellRef
                | RepresentationCandidate::RefCellRefMut
                | RepresentationCandidate::Mutex
                | RepresentationCandidate::MutexGuard
                | RepresentationCandidate::RwLock
                | RepresentationCandidate::RwLockReadGuard
                | RepresentationCandidate::RwLockWriteGuard
        )
        || desc.js.crosses_transparent_union
    {
        return false;
    }
    if matches!(
        desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) {
        // Shared borrows of `Rc<T>` / `Arc<T>` cannot mutate payload `T` unless `T` itself
        // contains interior mutability (internal refcount cells are non-payload bookkeeping).
        if let TypeKind::Adt { args, .. } = &desc.kind {
            if let Some(&payload_ty) = args.first() {
                return table.is_zst(payload_ty)
                    || match table.get(table.peeled(payload_ty)).map(|d| &d.kind) {
                        Some(TypeKind::Str) => true,
                        Some(TypeKind::Slice(elem)) => {
                            table.is_zst(*elem)
                                || shared_view_is_freeze_rec(
                                    interns,
                                    heap,
                                    *elem,
                                    committed_rcfree,
                                    depth - 1,
                                )
                        }
                        _ => shared_view_is_freeze_rec(
                            interns,
                            heap,
                            payload_ty,
                            committed_rcfree,
                            depth - 1,
                        ),
                    };
            }
        }
        return false;
    }
    match &desc.kind {
        TypeKind::Reference {
            mutable: false,
            pointee,
        }
        | TypeKind::RawPointer {
            mutable: false,
            pointee,
        } => match table.get(table.peeled(*pointee)).map(|d| &d.kind) {
            Some(TypeKind::Str) => true,
            Some(TypeKind::Slice(elem)) => {
                table.is_zst(*elem)
                    || shared_view_is_freeze_rec(interns, heap, *elem, committed_rcfree, depth - 1)
            }
            _ => shared_view_is_freeze_rec(interns, heap, *pointee, committed_rcfree, depth - 1),
        },
        TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
            table.is_zst(*element)
                || shared_view_is_freeze_rec(interns, heap, *element, committed_rcfree, depth - 1)
        }
        TypeKind::Tuple(elems) => elems.iter().all(|&e| {
            table.is_zst(e)
                || shared_view_is_freeze_rec(interns, heap, e, committed_rcfree, depth - 1)
        }),
        TypeKind::Adt { args, kind, .. } => {
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Vec | RepresentationCandidate::Box
            ) && !args.is_empty()
            {
                return args.iter().all(|&a| {
                    table.is_zst(a)
                        || shared_view_is_freeze_rec(interns, heap, a, committed_rcfree, depth - 1)
                });
            }
            if let Some(tf) = desc.js.transparent {
                if desc.js.needs_clone && !table.get(tf.ty).is_some_and(|d| d.js.needs_clone) {
                    return false;
                }
            }
            match kind {
                AdtKind::Struct { fields, .. } => fields.iter().all(|f| {
                    table.is_zst(f.ty)
                        || shared_view_is_freeze_rec(
                            interns,
                            heap,
                            f.ty,
                            committed_rcfree,
                            depth - 1,
                        )
                }),
                AdtKind::Enum { variants, .. } => variants.iter().all(|v| {
                    v.fields.iter().all(|f| {
                        table.is_zst(f.ty)
                            || shared_view_is_freeze_rec(
                                interns,
                                heap,
                                f.ty,
                                committed_rcfree,
                                depth - 1,
                            )
                    })
                }),
                AdtKind::Union { .. } | AdtKind::Opaque => false,
            }
        }
        TypeKind::Pattern(inner) => {
            shared_view_is_freeze_rec(interns, heap, *inner, committed_rcfree, depth - 1)
        }
        _ => false,
    }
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
                facts.record_op(
                    (bi, oi),
                    op,
                    func,
                    interns,
                    funcs,
                    heap,
                    &program_facts.committed_rcfree,
                );
            }
            if let Some(inv) = block.invoke_op() {
                facts.record_op(
                    (bi, block.plain_ops.len()),
                    inv,
                    func,
                    interns,
                    funcs,
                    heap,
                    &program_facts.committed_rcfree,
                );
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

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper recording per-op cell/value mutation facts"
    )]
    fn record_op(
        &mut self,
        (bi, oi): (RBlockId, usize),
        op: &Op,
        func: &Func,
        interns: &Interns,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        heap: &HeapPlan,
        committed_rcfree: &BTreeSet<TypeId>,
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
                let view_ty = op
                    .result
                    .map_or(func.cells[*cell].ty, |r| func.values[r].ty);
                if *mutable || !shared_view_is_freeze(interns, heap, view_ty, committed_rcfree) {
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
            } => {
                let view_ty = op.result.map_or(func.values[*v].ty, |r| func.values[r].ty);
                if *mutable || !shared_view_is_freeze(interns, heap, view_ty, committed_rcfree) {
                    self.val_mut_locs[*v].push((bi, oi));
                }
            }
            OpKind::Drop {
                root: Root::Cell(cell),
                path,
                glue,
            } if !is_effectively_noop_drop_with_rcfree(
                func,
                interns,
                funcs,
                Some(heap),
                committed_rcfree,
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

struct FormatBridgeTarget {
    parent_idx: usize,
    bridge_ops: Vec<(RBlockId, usize)>,
    noop_drops: Vec<(RBlockId, usize)>,
    consumed_val: ValueId,
}

struct AbsorbedFormatScope {
    child_idx: usize,
    parent_idx: usize,
    bridge_ops: Vec<(RBlockId, usize)>,
    noop_drops: Vec<(RBlockId, usize)>,
    consumed_val: ValueId,
}

/// Plans non-overlapping memo scopes across every non-loop block dominated by `anchor.block`.
struct ScopePlanner<'a> {
    ctx: ScopePlanCtx<'a>,
    cell_facts: FunctionCellFacts,
    func_formats_primitive_only: bool,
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
        let func_formats_primitive_only = super::purity::func_only_formats_primitive_display(
            ctx.func,
            ctx.interns,
            Some(ctx.table),
            ctx.items,
        );
        Self {
            ctx,
            cell_facts,
            func_formats_primitive_only,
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
        self.prune_unused_retain_if_equal(&mut planned);
        self.absorb_single_use_primitive_format_scopes(&mut planned);
        planned
    }

    fn plan_block(&mut self, bi: RBlockId) {
        let ctx = &self.ctx;
        if ctx.an.in_loop[bi.0 as usize] || !ctx.an.doms.dominates(ctx.anchor.block(), bi) {
            return;
        }
        let block = &ctx.func.blocks[bi];
        let start_min = ctx.anchor.block_start_min(bi);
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
        let (kind, frozen_seed) = if let Some(kind) = self.classify_scope_root(op, bi, oi) {
            (kind, None)
        } else if !is_invoke {
            let Some(seed) = self.match_frozen_mutated_derived_root(op, bi, oi) else {
                return;
            };
            (ScopeKind::Derived, Some(seed))
        } else {
            return;
        };

        let types = &self.ctx.interns.types;
        let out_ty = self.ctx.func.values[out_val].ty;
        let (use_raw_js, cacheable) = if is_cacheable_result_ty(types, out_ty) {
            (false, true)
        } else if is_raw_js_slot_storable_with_rcfree(
            self.ctx.interns,
            self.ctx.heap,
            &self.ctx.facts.committed_rcfree,
            out_ty,
        ) && is_read_only_gc_result(
            ReadOnlyAuditEnv {
                table: self.ctx.table,
                funcs: self.ctx.funcs,
                live: self.ctx.live,
                items: self.ctx.items,
                render_pure: &self.ctx.facts.render_pure,
                heap: Some(self.ctx.heap),
                committed_rcfree: &self.ctx.facts.committed_rcfree,
            },
            self.ctx.fn_name,
            out_val,
        ) {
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
            kind,
            frozen_seed,
        )
        .build() else {
            return;
        };

        if deps.len() > MAX_SCOPE_DEPS {
            return;
        }
        // Reject scopes that depend by reference identity on an unmemoized freshly allocated JS
        // host object (e.g. a fresh React element or `ObjLit` created on every render outside any
        // prior memo scope): `cache[i] === fresh_obj` has a provable 0% hit rate.
        if deps.iter().any(|d| match *d {
            ScopeDep::Value(v) => self.dep_is_unmemoized_fresh_host_obj(v),
            _ => false,
        }) {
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
        let out_eq = eq_class_of_with_rcfree(
            self.ctx.interns,
            self.ctx.heap,
            &self.ctx.facts.committed_rcfree,
            out_ty,
        );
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
            kind,
            anchor_block: bi,
            anchor_oi: oi,
            anchor_is_invoke: is_invoke,
            slice_ops,
            noop_drops_to_erase: Vec::new(),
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
                HostIntrinsic::Callback0
                | HostIntrinsic::Callback1
                | HostIntrinsic::Callback2
                | HostIntrinsic::Callback3
                | HostIntrinsic::Callback4
                    if args.len() == 1 =>
                {
                    let res = op.result?;
                    let is_component_cb = resolve_closure_fn_name(
                        ctx.func.values[args[0]].ty,
                        ctx.interns,
                        ctx.items,
                    )
                    .is_some_and(|cf| ctx.facts.produces_jsx.contains(&cf));
                    (!ctx.an.mutable_box.vals[res]
                        && !is_component_cb
                        && !is_unsafe_mutable_callback(
                            op,
                            &ctx.an.mutable_box,
                            &self.box_read_check_ctx(),
                            &ctx.facts.element_ctors,
                        )
                        && callback_identity_is_observed(ctx.func, ctx.interns, &ctx.an.du, res))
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
        if self.func_formats_primitive_only
            && (matches!(
                semantic,
                CallSemantic::Standard(StandardOperation::FormatArgsToString)
            ) || super::purity::is_inlined_format_inner_call(
                op,
                ctx.func,
                ctx.interns,
                Some(ctx.table),
            ))
        {
            return Some(ScopeKind::Derived);
        }
        if !matches!(semantic, CallSemantic::Ordinary) {
            return None;
        }
        let RCallee::Direct { link_name, .. } = callee else {
            return None;
        };
        let cname = JsName::new(ctx.interns.str(*link_name)?.to_owned());
        if ctx.facts.trivial_once_wrappers.contains(&cname) {
            return None;
        }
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
            || is_react_element_ctor_call(op, ctx.interns, &ctx.facts.element_ctors)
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
        if self.func_formats_primitive_only
            && (matches!(
                &op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::FormatArgsToString),
                    ..
                }
            ) || super::purity::is_inlined_format_inner_call(
                op,
                ctx.func,
                ctx.interns,
                Some(ctx.table),
            ))
        {
            return true;
        }
        if let OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            semantic: CallSemantic::Ordinary,
            ..
        } = &op.kind
        {
            if let Some(cname) = ctx.interns.str(*link_name) {
                let jn = JsName::new(cname.to_owned());
                if ctx.facts.trivial_once_wrappers.contains(&jn) {
                    return false;
                }
                return ctx.facts.nontrivial_fn.contains(&jn)
                    || ctx.facts.produces_jsx.contains(&jn);
            }
        }
        matches!(
            &op.kind,
            OpKind::Call {
                semantic: CallSemantic::Standard(
                    StandardOperation::SliceSort
                        | StandardOperation::SliceToVec
                        | StandardOperation::VecClone
                ),
                ..
            }
        ) || matches!(
            &op.kind,
            OpKind::NativeVec(nv)
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::SliceToVec { .. }
                        | mires_jir_ssa::repr::NativeVecAction::Clone { .. }
                )
        )
    }

    /// Recognizes an in-place build -> pure local mutators -> freeze (`out = Move(src)`) derived
    /// computation (such as an inlined `filter + sort_by + truncate` helper) whose intermediate
    /// container `src` is built inside the slice window, mutated solely through non-escaping local
    /// pure mutators (`Standard(_)` / `arg_mut_pure` / `SetField` / `StoreThrough`), and frozen at
    /// `(bi, oi)`.
    #[expect(
        clippy::too_many_lines,
        reason = "audits build-mutate-freeze local container patterns across Call and NativeVec ops"
    )]
    fn match_frozen_mutated_derived_root(
        &self,
        op: &Op,
        bi: RBlockId,
        oi: usize,
    ) -> Option<FrozenMutatedDerivedSeed> {
        let OpKind::Move(src) = op.kind else {
            return None;
        };
        let src_mutated = !self.cell_facts.val_mut_locs[src].is_empty()
            || self.cell_facts.val_mut_fields.contains_key(&src);
        if !src_mutated {
            return None;
        }
        let ctx = &self.ctx;
        let func = ctx.func;
        let types = &ctx.interns.types;
        if ctx.an.du.term_uses[src] {
            return None;
        }
        let is_in_win = |b: RBlockId, o: usize| -> bool {
            if ctx.an.in_loop[b.0 as usize]
                || !ctx.an.doms.dominates(ctx.anchor.block(), b)
                || !ctx.an.doms.dominates(b, bi)
            {
                return false;
            }
            if ctx.anchor.is_at_or_before(b, o) {
                return false;
            }
            if b == bi {
                o < oi
            } else {
                let blk = &func.blocks[b];
                o < blk.plain_ops.len()
                    || (o == blk.plain_ops.len()
                        && blk.invoke_op().is_some()
                        && matches!(
                            &blk.term,
                            RTerm::Invoke { normal, unwind, .. }
                                if normal.args.is_empty() && unwind.args.is_empty()
                        ))
            }
        };

        let (def_bi, def_oi) = ctx.an.du.defs[src]?;
        if !is_in_win(def_bi, def_oi) || self.claimed.contains(&(def_bi, def_oi)) {
            return None;
        }
        let def_op = func.blocks[def_bi].op(def_oi)?;
        let box_read_ctx = self.box_read_check_ctx();
        let def_is_pure_builder = !ctx
            .an
            .mutable_box
            .op_reads_mutable_host_box(def_op, &box_read_ctx)
            && match &def_op.kind {
                OpKind::Aggregate { .. } => true,
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if is_memo_cache_alloc(def_op, ctx.interns).is_some()
                        || super::common::is_direct_react_hook_call(def_op, ctx.interns)
                        || call_host_intrinsic(def_op, ctx.interns).is_some()
                    {
                        false
                    } else {
                        match semantic {
                            CallSemantic::GlobalAllocator => true,
                            CallSemantic::Standard(_) => !args
                                .iter()
                                .any(|&a| is_mut_ref_or_mut_ptr(types, func.values[a].ty)),
                            CallSemantic::Ordinary => {
                                if let RCallee::Direct { link_name, .. } = callee {
                                    ctx.interns
                                        .str(*link_name)
                                        .is_some_and(|c| ctx.facts.render_pure.contains(c))
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        }
                    }
                }
                _ => false,
            };
        if !def_is_pure_builder {
            return None;
        }

        let mut internal_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::from([(def_bi, def_oi)]);
        let mut internal_vals: BTreeSet<ValueId> = BTreeSet::from([src]);
        let mut has_worthwhile_op = self.op_is_worth_memoizing(def_op, def_bi, def_oi);

        for &(ub, uo) in &ctx.an.du.uses[src] {
            if (ub, uo) == (bi, oi) {
                continue;
            }
            if !is_in_win(ub, uo)
                || self.claimed.contains(&(ub, uo))
                || !ctx.an.doms.dominates(def_bi, ub)
                || (def_bi == ub && def_oi >= uo)
            {
                return None;
            }
            let uop = func.blocks[ub].op(uo)?;
            match &uop.kind {
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. }
                    if *base == src =>
                {
                    internal_ops.insert((ub, uo));
                }
                OpKind::BorrowView {
                    root: Root::Value(base),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(base),
                    ..
                } if *base == src => {
                    let p0 = uop.result?;
                    internal_ops.insert((ub, uo));
                    internal_vals.insert(p0);
                    let mut pwork = vec![p0];
                    let mut pvis = BTreeSet::from([p0]);
                    while let Some(pv) = pwork.pop() {
                        if pvis.len() > 32 || ctx.an.du.term_uses[pv] {
                            return None;
                        }
                        for &(pub_, puo) in &ctx.an.du.uses[pv] {
                            if !is_in_win(pub_, puo) || self.claimed.contains(&(pub_, puo)) {
                                return None;
                            }
                            let pop = func.blocks[pub_].op(puo)?;
                            let is_bridge = match &pop.kind {
                                OpKind::Copy(s) | OpKind::Move(s) if *s == pv => true,
                                OpKind::Cast {
                                    kind:
                                        crate::jir::semantic::CastKind::PtrToPtr
                                        | crate::jir::semantic::CastKind::Subtype
                                        | crate::jir::semantic::CastKind::PointerCoercion,
                                    v: s,
                                    ..
                                } if *s == pv => true,
                                OpKind::BorrowView {
                                    root: Root::Value(s),
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Value(s),
                                    ..
                                } if *s == pv => true,
                                OpKind::Call {
                                    args,
                                    semantic: CallSemantic::Standard(std_op),
                                    ..
                                } if args.as_slice() == [pv]
                                    && matches!(
                                        std_op,
                                        crate::jir::semantic::StandardOperation::VecAsSlice
                                            | crate::jir::semantic::StandardOperation::VecAsMutSlice
                                            | crate::jir::semantic::StandardOperation::NativeVecAsSlice
                                            | crate::jir::semantic::StandardOperation::NativeVecAsMutSlice
                                            | crate::jir::semantic::StandardOperation::NativeVecAsMutPtr
                                            | crate::jir::semantic::StandardOperation::StringAsStr
                                            | crate::jir::semantic::StandardOperation::NativeStrAsStr
                                    ) =>
                                {
                                    true
                                }
                                OpKind::NativeVec(nv)
                                    if matches!(
                                        nv.action,
                                        mires_jir_ssa::repr::NativeVecAction::AsSlice { vec }
                                            | mires_jir_ssa::repr::NativeVecAction::AsMutSlice {
                                                vec
                                            }
                                            | mires_jir_ssa::repr::NativeVecAction::AsMutPtr {
                                                vec
                                            } if vec == pv
                                    ) =>
                                {
                                    true
                                }
                                OpKind::SoaVec(soa)
                                    if matches!(
                                        soa.action,
                                        mires_jir_ssa::repr::SoaVecAction::AsSlice { vec }
                                            | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { vec }
                                            | mires_jir_ssa::repr::SoaVecAction::AsMutPtr { vec }
                                            if vec == pv
                                    ) =>
                                {
                                    true
                                }
                                _ => false,
                            };
                            if is_bridge {
                                let pres = pop.result?;
                                internal_ops.insert((pub_, puo));
                                internal_vals.insert(pres);
                                if pvis.insert(pres) {
                                    pwork.push(pres);
                                }
                                continue;
                            }
                            let is_terminal_mut = match &pop.kind {
                                OpKind::StoreThrough { ptr, v: stored } => {
                                    *ptr == pv && *stored != pv
                                }
                                OpKind::NativeVec(nv) => {
                                    let pure_mut_op = !nv.effects().calls_unknown()
                                        && !ctx
                                            .an
                                            .mutable_box
                                            .op_reads_mutable_host_box(pop, &box_read_ctx);
                                    let res_unused = pop.result.is_none_or(|cres| {
                                        !ctx.an.du.term_uses[cres]
                                            && ctx.an.du.uses[cres].is_empty()
                                    });
                                    pure_mut_op && res_unused
                                }
                                OpKind::SoaVec(soa) => {
                                    let pure_mut_op = !soa.effects().calls_unknown()
                                        && !ctx
                                            .an
                                            .mutable_box
                                            .op_reads_mutable_host_box(pop, &box_read_ctx);
                                    let res_unused = pop.result.is_none_or(|cres| {
                                        !ctx.an.du.term_uses[cres]
                                            && ctx.an.du.uses[cres].is_empty()
                                    });
                                    pure_mut_op && res_unused
                                }
                                OpKind::Call {
                                    callee, semantic, ..
                                } => {
                                    let pure_mut_call = !ctx
                                        .an
                                        .mutable_box
                                        .op_reads_mutable_host_box(pop, &box_read_ctx)
                                        && match semantic {
                                            CallSemantic::Standard(_) => true,
                                            CallSemantic::Ordinary => {
                                                if let RCallee::Direct { link_name, .. } = callee {
                                                    ctx.interns.str(*link_name).is_some_and(|c| {
                                                        ctx.facts.arg_mut_pure.contains(c)
                                                            || ctx.facts.render_pure.contains(c)
                                                    })
                                                } else {
                                                    false
                                                }
                                            }
                                            _ => false,
                                        };
                                    let res_unused = pop.result.is_none_or(|cres| {
                                        !ctx.an.du.term_uses[cres]
                                            && ctx.an.du.uses[cres].is_empty()
                                    });
                                    pure_mut_call && res_unused
                                }
                                _ => false,
                            };
                            if !is_terminal_mut {
                                return None;
                            }
                            internal_ops.insert((pub_, puo));
                            if let Some(cres) = pop.result {
                                internal_vals.insert(cres);
                            }
                            if self.op_is_worth_memoizing(pop, pub_, puo) {
                                has_worthwhile_op = true;
                            }
                        }
                    }
                }
                _ => return None,
            }
        }

        if !has_worthwhile_op {
            return None;
        }
        Some(FrozenMutatedDerivedSeed {
            internal_ops,
            internal_vals,
        })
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
            let mut candidate_children: Vec<ValueId> = parent_deps
                .iter()
                .filter_map(|dep| match *dep {
                    ScopeDep::Value(v) => Some(v),
                    _ => None,
                })
                .collect();
            // A 0-dep child scope whose output is marked `stable_values` (e.g. a 0-dep
            // `Callback0..4` capturing only `useRef`) is omitted from `parent_deps`; include it
            // here so a 0-dep parent JSX scope absorbs it into a single `c(1)` slot.
            for &(sb, so) in parent_slice_ops.iter() {
                if let Some(sop) = ctx.func.blocks[sb].op(so) {
                    sop.kind.for_each_use(|u| {
                        if self.out_val_to_scope_idx.contains_key(&u)
                            && !candidate_children.contains(&u)
                        {
                            candidate_children.push(u);
                        }
                    });
                }
            }
            for child_val in candidate_children {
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
                    .dominates(ctx.anchor.block(), child_ref.anchor_block)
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
                // Keep reactive callable `BoxNew` (`Callback<T>`) in its own slot so
                // `callbacks::stabilize` can upgrade it in place to `BoxReplace`, preserving
                // reference identity for the parent JSX even when captured deps change.
                let child_is_reactive_callable_box_new = !child_deps.is_empty()
                    && ctx.func.blocks[child_ref.anchor_block]
                        .op(child_ref.anchor_oi)
                        .is_some_and(|cop| {
                            call_host_intrinsic(cop, ctx.interns) == Some(HostIntrinsic::BoxNew)
                                && matches!(
                                    &cop.kind,
                                    OpKind::Call { args, .. }
                                        if args.len() == 1
                                            && super::callbacks::is_callable_box_payload(
                                                &ctx.interns.types,
                                                ctx.func.values[args[0]].ty,
                                            )
                                )
                        });
                if child_is_reactive_callable_box_new {
                    continue;
                }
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
                let child_is_js_callback = ctx.func.blocks[child_ref.anchor_block]
                    .op(child_ref.anchor_oi)
                    .and_then(|cop| call_host_intrinsic(cop, ctx.interns))
                    .is_some_and(|intr| {
                        matches!(
                            intr,
                            HostIntrinsic::Callback0
                                | HostIntrinsic::Callback1
                                | HostIntrinsic::Callback2
                                | HostIntrinsic::Callback3
                                | HostIntrinsic::Callback4
                        )
                    });
                let parent_other_subset_of_child = child_is_js_callback
                    && !child_deps.is_empty()
                    && parent_deps
                        .iter()
                        .all(|d| *d == ScopeDep::Value(child_val) || child_deps.contains(d));
                if !parent_only_child
                    && !all_deps_zero_dep_children
                    && !parent_other_subset_of_child
                {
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
                        eq_class_of_with_rcfree(
                            ctx.interns,
                            ctx.heap,
                            &ctx.facts.committed_rcfree,
                            ctx.func.values[v].ty,
                        ),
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

    /// Clears `retain_if_equal` on scopes whose output object identity is neither consumed by any
    /// downstream indirect/retained memo dependency nor escapes to `Return`, a React hook, or a
    /// host/JSX object boundary (avoiding dead `Symbol.for` + multi-field structural equality on
    /// values that are only unpacked or projected to bare primitives).
    fn prune_unused_retain_if_equal(&self, planned: &mut [PlannedScope]) {
        if self.retained_scope_outputs.is_empty() {
            return;
        }
        let ctx = &self.ctx;
        let mut used_producers: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
        for scope in planned.iter() {
            for dep in &scope.deps {
                match *dep {
                    ScopeDep::RetainedValue(v) => {
                        if let Some(loc) = self.resolve_retained_producer(v) {
                            used_producers.insert(loc);
                        }
                    }
                    ScopeDep::Value(v) => {
                        if matches!(
                            eq_class_of_with_rcfree(
                                ctx.interns,
                                ctx.heap,
                                &ctx.facts.committed_rcfree,
                                ctx.func.values[v].ty,
                            ),
                            EqClass::NativeVec(_) | EqClass::Structural | EqClass::NativeString
                        ) {
                            if let Some(loc) = self.resolve_retained_producer(v) {
                                used_producers.insert(loc);
                            }
                        }
                    }
                    ScopeDep::CellLoad(cell) => {
                        if matches!(
                            eq_class_of_with_rcfree(
                                ctx.interns,
                                ctx.heap,
                                &ctx.facts.committed_rcfree,
                                ctx.func.cells[cell].ty,
                            ),
                            EqClass::NativeVec(_) | EqClass::Structural | EqClass::NativeString
                        ) {
                            for &(_, _, sv) in &self.cell_facts.cell_stores[cell] {
                                if let Some(loc) = self.resolve_retained_producer(sv) {
                                    used_producers.insert(loc);
                                }
                            }
                        }
                    }
                    ScopeDep::BoxRefFields { .. } => {}
                }
            }
        }
        for scope in planned.iter_mut() {
            if !scope.retain_if_equal {
                continue;
            }
            let loc = (scope.anchor_block, scope.anchor_oi);
            if used_producers.contains(&loc) || self.out_val_escapes_identity(scope.out_val) {
                continue;
            }
            scope.retain_if_equal = false;
        }
    }

    /// Absorbs single-use pure primitive-`format!` `Derived` scopes (no user helper calls,
    /// `<= 2` deps, `!retain_if_equal`) into their sole consuming `Jsx` parent scope (including a
    /// short single-use `.as_str()` / `.s` bridge chain and trailing effectively-noop `Drop`s on
    /// the temporary `String`).
    fn absorb_single_use_primitive_format_scopes(&mut self, planned: &mut Vec<PlannedScope>) {
        if !self.func_formats_primitive_only || planned.len() < 2 {
            return;
        }
        while let Some(absorbed) = self.find_absorbable_primitive_format_scope(planned) {
            let child = planned.remove(absorbed.child_idx);
            let adj_parent_idx = if absorbed.parent_idx > absorbed.child_idx {
                absorbed.parent_idx - 1
            } else {
                absorbed.parent_idx
            };
            for &loc in &absorbed.bridge_ops {
                self.claimed.insert(loc);
            }
            let parent = &mut planned[adj_parent_idx];
            parent.slice_ops.extend(child.slice_ops);
            parent.slice_ops.extend(absorbed.bridge_ops);
            parent
                .slice_ops
                .sort_by_key(|&(b, o)| (self.rpo_rank[b], o));
            parent.slice_ops.dedup();
            parent.noop_drops_to_erase.extend(child.noop_drops_to_erase);
            parent.noop_drops_to_erase.extend(absorbed.noop_drops);
            parent.noop_drops_to_erase.sort();
            parent.noop_drops_to_erase.dedup();
            parent
                .deps
                .retain(|d| *d != ScopeDep::Value(absorbed.consumed_val));
            for cd in child.deps {
                if !parent.deps.contains(&cd) {
                    parent.deps.push(cd);
                }
            }
            parent.deps.sort();
        }
    }

    fn trace_format_bridge_to_jsx_parent(
        &self,
        planned: &[PlannedScope],
        child_idx: usize,
        start_val: ValueId,
    ) -> Option<FormatBridgeTarget> {
        let ctx = &self.ctx;
        let func = ctx.func;
        let types = &ctx.interns.types;
        let du = &ctx.an.du;
        let mut cur_val = start_val;
        let mut bridge_ops = Vec::new();
        let mut noop_drops = Vec::new();

        for _ in 0..4 {
            if du.term_uses[cur_val] {
                return None;
            }
            let mut live_uses = Vec::new();
            for &(ub, uo) in &du.uses[cur_val] {
                if let Some(uop) = func.blocks[ub].op(uo) {
                    if let OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue,
                    } = &uop.kind
                    {
                        if *r == cur_val {
                            if uo < func.blocks[ub].plain_ops.len()
                                && is_effectively_noop_drop_with_rcfree(
                                    func,
                                    ctx.interns,
                                    ctx.funcs,
                                    Some(ctx.heap),
                                    &ctx.facts.committed_rcfree,
                                    Root::Value(*r),
                                    path,
                                    glue,
                                )
                            {
                                noop_drops.push((ub, uo));
                                continue;
                            }
                            return None;
                        }
                    }
                }
                live_uses.push((ub, uo));
            }
            if live_uses.is_empty() {
                return None;
            }

            let mut sole_parent: Option<usize> = None;
            let mut all_in_one_parent = true;
            for &loc in &live_uses {
                let owner = planned.iter().enumerate().find_map(|(pi, ps)| {
                    (pi != child_idx && ps.slice_ops.contains(&loc)).then_some(pi)
                });
                match (sole_parent, owner) {
                    (None, Some(pi)) => sole_parent = Some(pi),
                    (Some(prev), Some(pi)) if prev == pi => {}
                    _ => {
                        all_in_one_parent = false;
                        break;
                    }
                }
            }
            if all_in_one_parent {
                let pi = sole_parent?;
                return (planned[pi].kind == ScopeKind::Jsx).then_some(FormatBridgeTarget {
                    parent_idx: pi,
                    bridge_ops,
                    noop_drops,
                    consumed_val: cur_val,
                });
            }

            if live_uses.len() != 1 {
                return None;
            }
            let (bb, bo) = live_uses[0];
            let bare_invoke_or_plain = bo < func.blocks[bb].plain_ops.len()
                || matches!(
                    &func.blocks[bb].term,
                    RTerm::Invoke { normal, unwind, .. }
                        if normal.args.is_empty() && unwind.args.is_empty()
                );
            if self.claimed.contains(&(bb, bo))
                || bridge_ops.contains(&(bb, bo))
                || ctx.an.in_loop[bb.0 as usize]
                || !bare_invoke_or_plain
            {
                return None;
            }
            let bop = func.blocks[bb].op(bo)?;
            let bres = bop.result?;
            let is_pure_bridge = match &bop.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == cur_val => true,
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    mutable: false,
                }
                | OpKind::RawView {
                    root: Root::Value(s),
                    path,
                    mutable: false,
                } if *s == cur_val && path.is_empty() => true,
                OpKind::Field {
                    base,
                    variant: None,
                    ..
                } if *base == cur_val
                    && single_non_zst_field(types, func.values[*base].ty).is_some() =>
                {
                    true
                }
                OpKind::Call {
                    args,
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::NativeStrAsStr | StandardOperation::StringAsStr,
                        ),
                    ..
                } if args.as_slice() == [cur_val] => true,
                _ => false,
            };
            if !is_pure_bridge {
                return None;
            }
            bridge_ops.push((bb, bo));
            cur_val = bres;
        }
        None
    }

    fn find_absorbable_primitive_format_scope(
        &self,
        planned: &[PlannedScope],
    ) -> Option<AbsorbedFormatScope> {
        let ctx = &self.ctx;
        let func = ctx.func;
        let is_primitive_format_op = |op: &Op| -> bool {
            matches!(
                &op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::FormatArgsToString),
                    ..
                }
            ) || super::purity::is_inlined_format_inner_call(op, func, ctx.interns, Some(ctx.table))
        };

        for (child_idx, child) in planned.iter().enumerate() {
            let bare_anchor = !child.anchor_is_invoke
                || matches!(
                    &func.blocks[child.anchor_block].term,
                    RTerm::Invoke { normal, unwind, .. }
                        if normal.args.is_empty() && unwind.args.is_empty()
                );
            if child.kind != ScopeKind::Derived
                || child.retain_if_equal
                || child.deps.is_empty()
                || child.deps.len() > 2
                || !bare_anchor
                || !child.deps.iter().all(|d| matches!(d, ScopeDep::Value(_)))
            {
                continue;
            }
            let mut saw_fmt = false;
            let mut only_fmt_work = true;
            for &(sb, so) in &child.slice_ops {
                let Some(sop) = func.blocks[sb].op(so) else {
                    only_fmt_work = false;
                    break;
                };
                if is_primitive_format_op(sop) {
                    saw_fmt = true;
                } else if self.op_is_worth_memoizing(sop, sb, so) {
                    only_fmt_work = false;
                    break;
                }
            }
            if !saw_fmt || !only_fmt_work {
                continue;
            }

            let Some(bridge) =
                self.trace_format_bridge_to_jsx_parent(planned, child_idx, child.out_val)
            else {
                continue;
            };
            let parent = &planned[bridge.parent_idx];
            if !ctx
                .an
                .doms
                .dominates(ctx.anchor.block(), child.anchor_block)
                || !ctx
                    .an
                    .doms
                    .dominates(child.anchor_block, parent.anchor_block)
                || (child.anchor_block == parent.anchor_block
                    && child.anchor_oi >= parent.anchor_oi)
                || !bridge.bridge_ops.iter().all(|&(bb, bo)| {
                    ctx.an.doms.dominates(ctx.anchor.block(), bb)
                        && !ctx.anchor.is_at_or_before(bb, bo)
                        && ctx.an.doms.dominates(bb, parent.anchor_block)
                        && (bb != parent.anchor_block || bo < parent.anchor_oi)
                })
            {
                continue;
            }
            let consumed_dep = ScopeDep::Value(bridge.consumed_val);
            if !parent.deps.contains(&consumed_dep) {
                continue;
            }
            let mut merged_deps = parent.deps.clone();
            merged_deps.retain(|d| *d != consumed_dep);
            for cd in &child.deps {
                if !merged_deps.contains(cd) {
                    merged_deps.push(cd.clone());
                }
            }
            if merged_deps.len() > MAX_SCOPE_DEPS {
                continue;
            }
            let combined_ops: BTreeSet<(RBlockId, usize)> = parent
                .slice_ops
                .iter()
                .chain(child.slice_ops.iter())
                .chain(bridge.bridge_ops.iter())
                .copied()
                .collect();
            let empty_local_cells = BTreeSet::new();
            let mut sunk_past_move = false;
            for &(sb, so) in child.slice_ops.iter().chain(bridge.bridge_ops.iter()) {
                if super::common::op_sinks_past_move_or_mut(
                    func,
                    &ctx.an.du,
                    &combined_ops,
                    &empty_local_cells,
                    (sb, so),
                    (parent.anchor_block, parent.anchor_oi),
                    &self.cell_facts.move_locs,
                    &self.cell_facts.val_mut_locs,
                    &self.cell_facts.cell_stores,
                    &self.cell_facts.cell_mut_locs,
                ) {
                    sunk_past_move = true;
                    break;
                }
            }
            if sunk_past_move {
                continue;
            }
            return Some(AbsorbedFormatScope {
                child_idx,
                parent_idx: bridge.parent_idx,
                bridge_ops: bridge.bridge_ops,
                noop_drops: bridge.noop_drops,
                consumed_val: bridge.consumed_val,
            });
        }
        None
    }

    /// Returns `true` if `start`'s JS object identity (or that of an indirect field/aggregate
    /// derived from it) can be observed outside local unpacked Rust calls — namely by returning
    /// from the function, crossing into a React hook, or being stored/passed across a JSX or host
    /// object boundary.
    fn out_val_escapes_identity(&self, start: ValueId) -> bool {
        let ctx = &self.ctx;
        let func = ctx.func;
        let du = &ctx.an.du;
        let is_identity_observable_ty = |ty: TypeId| -> bool {
            !matches!(
                eq_class_of_with_rcfree(ctx.interns, ctx.heap, &ctx.facts.committed_rcfree, ty),
                EqClass::Zst | EqClass::ScalarEq | EqClass::FloatEq | EqClass::StrStrictEq
            )
        };
        let mut seen: BTreeSet<ValueId> = BTreeSet::from([start]);
        let mut seen_cells: BTreeSet<CellId> = BTreeSet::new();
        let mut work: Vec<ValueId> = vec![start];
        while let Some(cur) = work.pop() {
            if seen.len() > 256 {
                return true;
            }
            if du.term_uses[cur] {
                for (bi, blk) in func.blocks.iter_enumerated() {
                    if !ctx.an.doms.is_reachable(bi) {
                        continue;
                    }
                    match &blk.term {
                        RTerm::Return(Some(v)) if *v == cur => return true,
                        term => {
                            term.for_each_target(|t| {
                                for (idx, &arg) in t.args.iter().enumerate() {
                                    if arg == cur {
                                        if let Some(&param) = func.blocks[t.block].params.get(idx) {
                                            if is_identity_observable_ty(func.values[param].ty)
                                                && seen.insert(param)
                                            {
                                                work.push(param);
                                            }
                                        }
                                    }
                                }
                            });
                        }
                    }
                }
            }
            for &(ubi, uoi) in &du.uses[cur] {
                if !ctx.an.doms.is_reachable(ubi) {
                    continue;
                }
                let Some(uop) = func.blocks[ubi].op(uoi) else {
                    return true;
                };
                match &uop.kind {
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast { .. }
                    | OpKind::Aggregate { .. }
                    | OpKind::Field { .. } => {
                        if let Some(res) = uop.result {
                            if is_identity_observable_ty(func.values[res].ty) && seen.insert(res) {
                                work.push(res);
                            }
                        }
                    }
                    OpKind::CellStore { cell, v } if *v == cur => {
                        if seen_cells.insert(*cell) {
                            for &(cbi, coi) in &self.cell_facts.cell_uses[*cell] {
                                if let Some(cop) = func.blocks[cbi].op(coi) {
                                    if matches!(cop.kind, OpKind::CellLoad(c) if c == *cell) {
                                        if let Some(res) = cop.result {
                                            if is_identity_observable_ty(func.values[res].ty)
                                                && seen.insert(res)
                                            {
                                                work.push(res);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. } => {}
                    OpKind::Call {
                        semantic, callee, ..
                    } => {
                        if super::common::is_direct_react_hook_call(uop, ctx.interns)
                            || ctx.an.jsx_ops.contains(&(ubi, uoi))
                            || is_jsx_element_creation_call(uop, ctx.interns)
                            || match_react_element_objlit(uop, func, ctx.interns, &du.defs)
                                .is_some()
                            || is_react_element_ctor_call(
                                uop,
                                ctx.interns,
                                &ctx.facts.element_ctors,
                            )
                        {
                            return true;
                        }
                        if let Some(intr) = call_host_intrinsic(uop, ctx.interns) {
                            if matches!(
                                intr,
                                HostIntrinsic::ObjLit
                                    | HostIntrinsic::ArrLit
                                    | HostIntrinsic::PropSet
                                    | HostIntrinsic::SlotSet
                                    | HostIntrinsic::BoxNew
                                    | HostIntrinsic::Callback0
                                    | HostIntrinsic::Callback1
                                    | HostIntrinsic::Callback2
                                    | HostIntrinsic::Callback3
                                    | HostIntrinsic::Callback4
                                    | HostIntrinsic::Erase
                                    | HostIntrinsic::OpaqueToJs
                            ) {
                                return true;
                            }
                        }
                        if matches!(semantic, CallSemantic::Host(_)) {
                            return true;
                        }
                        if matches!(callee, RCallee::Indirect { .. } | RCallee::Virtual { .. }) {
                            return true;
                        }
                        // Fail closed for ordinary/standard calls taking `cur` by value unless
                        // they are pure primitive-returning length/empty queries, since an
                        // unmemoized helper could pass `cur` into a `React.memo` child prop.
                        let is_pure_prim_query = matches!(
                            semantic,
                            CallSemantic::Standard(
                                crate::jir::semantic::StandardOperation::VecLen
                                    | crate::jir::semantic::StandardOperation::VecIsEmpty
                                    | crate::jir::semantic::StandardOperation::StringLen
                                    | crate::jir::semantic::StandardOperation::NativeStrLen
                                    | crate::jir::semantic::StandardOperation::StringAsStr
                                    | crate::jir::semantic::StandardOperation::NativeStrAsStr
                            )
                        ) && uop
                            .result
                            .is_none_or(|r| !is_identity_observable_ty(func.values[r].ty));
                        if !is_pure_prim_query {
                            return true;
                        }
                    }
                    OpKind::NativeVec(nv) => {
                        let is_pure_prim_query = matches!(
                            nv.action,
                            mires_jir_ssa::repr::NativeVecAction::Len { .. }
                                | mires_jir_ssa::repr::NativeVecAction::IsEmpty { .. }
                        ) && uop
                            .result
                            .is_none_or(|r| !is_identity_observable_ty(func.values[r].ty));
                        if !is_pure_prim_query {
                            return true;
                        }
                    }
                    OpKind::SoaVec(_) => return true,
                    _ => {}
                }
            }
        }
        false
    }

    /// Returns `true` iff `v` is compared by JS reference identity (`HandleStrictEq` / host
    /// handle) and resolves inside `func` to an unmemoized fresh host-object allocation (`ObjLit`,
    /// `ArrLit`, `BoxNew`, `Callback*`, JSX element creation, or a direct call in
    /// `facts.returns_fresh_host_obj`), guaranteeing a 0% memo hit rate across renders.
    fn dep_is_unmemoized_fresh_host_obj(&self, v: ValueId) -> bool {
        let ctx = &self.ctx;
        let types = &ctx.interns.types;
        if ctx.an.stable_values[v] {
            return false;
        }
        let v_ty = ctx.func.values[v].ty;
        let is_ref_eq_handle = is_host_handle_like(types, v_ty)
            || eq_class_of_with_rcfree(ctx.interns, ctx.heap, &ctx.facts.committed_rcfree, v_ty)
                == EqClass::HandleStrictEq;
        if !is_ref_eq_handle {
            return false;
        }
        let mut cur = v;
        for _ in 0..8 {
            if self.scope_output_vals.contains(&cur) {
                return false;
            }
            let Some((dbi, doi)) = ctx.an.du.defs[cur] else {
                return false;
            };
            if self.claimed.contains(&(dbi, doi)) {
                return false;
            }
            let Some(dop) = ctx.func.blocks[dbi].op(doi) else {
                return false;
            };
            if is_jsx_element_creation_call(dop, ctx.interns)
                || match_react_element_objlit(dop, ctx.func, ctx.interns, &ctx.an.du.defs).is_some()
                || is_react_element_ctor_call(dop, ctx.interns, &ctx.facts.element_ctors)
            {
                return true;
            }
            if let Some(intr) = call_host_intrinsic(dop, ctx.interns) {
                match intr {
                    HostIntrinsic::ObjLit
                    | HostIntrinsic::ArrLit
                    | HostIntrinsic::BoxNew
                    | HostIntrinsic::Callback0
                    | HostIntrinsic::Callback1
                    | HostIntrinsic::Callback2
                    | HostIntrinsic::Callback3
                    | HostIntrinsic::Callback4 => return true,
                    HostIntrinsic::Erase
                    | HostIntrinsic::Read
                    | HostIntrinsic::OpaqueToJs
                    | HostIntrinsic::OpaqueFromJs => {
                        if let OpKind::Call { args, .. } = &dop.kind {
                            if args.len() == 1 {
                                cur = args[0];
                                continue;
                            }
                        }
                        return false;
                    }
                    _ => return false,
                }
            }
            match &dop.kind {
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => {
                    cur = *s;
                }
                OpKind::Field {
                    base,
                    variant: None,
                    ..
                } if super::common::single_non_zst_field(types, ctx.func.values[*base].ty)
                    .is_some() =>
                {
                    cur = *base;
                }
                OpKind::Aggregate { fields, .. } => {
                    let mut non_zst = fields
                        .iter()
                        .copied()
                        .filter(|&f| !types.is_zst(ctx.func.values[f].ty));
                    if let (Some(only), None) = (non_zst.next(), non_zst.next()) {
                        cur = only;
                    } else {
                        return false;
                    }
                }
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic: CallSemantic::Ordinary,
                    ..
                } => {
                    return ctx
                        .interns
                        .str(*link_name)
                        .is_some_and(|s| ctx.facts.returns_fresh_host_obj.contains(s));
                }
                _ => return false,
            }
        }
        false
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
                | HostIntrinsic::RawFromJs
                | HostIntrinsic::OpaqueToJs
                | HostIntrinsic::OpaqueFromJs => {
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

/// Returns `true` iff the JS function reference identity of a `Callback0..4` result `res` can
/// actually be observed by React or a consumer (JSX props, `ObjLit`/`PropSet`/`ArrLit`/`BoxNew`,
/// `useSyncExternalStore`, ordinary calls, or return). Returns `false` when every use is strictly
/// `args[0]` of a React hook that ignores function identity across re-renders (`useEffect`,
/// `useLayoutEffect`, `useInsertionEffect`, `useMemo`, `useState`).
fn callback_identity_is_observed(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    start: ValueId,
) -> bool {
    let mut visited = BTreeSet::from([start]);
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if du.term_uses[v] {
            return true;
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                return true;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                    if let Some(r) = op.result {
                        if visited.insert(r) {
                            work.push(r);
                        }
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::Call { args, .. } => {
                    if matches!(
                        call_host_intrinsic(op, interns),
                        Some(
                            HostIntrinsic::Erase
                                | HostIntrinsic::Read
                                | HostIntrinsic::OpaqueToJs
                                | HostIntrinsic::OpaqueFromJs
                        )
                    ) && args == &[v]
                    {
                        if let Some(r) = op.result {
                            if visited.insert(r) {
                                work.push(r);
                            }
                        }
                        continue;
                    }
                    let is_identity_ignoring_hook_arg0 = args.first() == Some(&v)
                        && !args[1..].contains(&v)
                        && super::common::decode_extern_desc(op, interns).is_some_and(|d| {
                            d.module() == Some("react")
                                && matches!(
                                    d.name.as_str(),
                                    "useEffect"
                                        | "useLayoutEffect"
                                        | "useInsertionEffect"
                                        | "useMemo"
                                        | "useState"
                                )
                        });
                    if !is_identity_ignoring_hook_arg0 {
                        return true;
                    }
                }
                _ => {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns `true` iff every non-drop use of a `Callback0..4` result `start` places it strictly
/// under a React DOM `on*` event prop key on an intrinsic HTML/SVG DOM tag element.
///
/// React never invokes DOM event handlers during render, so memoizing an intrinsic DOM event
/// handler whose closure reads a mutable `HostBox` is sound. Conversely, passing a closure that
/// reads mutable or non-`Freeze` state as a render-invoked prop (such as a getter `JsFn` on a
/// component like `<Readout get_text={text} />`) must NOT be memoized by captured handle identity,
/// or React will bail out and display stale reads.
pub(super) fn callback_used_only_as_dom_event_prop(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    element_ctors: &BTreeMap<JsName, super::analysis::ElementCtorHelper>,
    start: ValueId,
) -> bool {
    use super::callbacks::{
        is_intrinsic_react_element_objlit, objlit_stores_val_only_in_dom_event_props,
        static_tag_str_of,
    };

    let types = &interns.types;
    let mut visited: BTreeSet<(ValueId, bool)> = BTreeSet::from([(start, false)]);
    let mut work: Vec<(ValueId, bool)> = vec![(start, false)];
    let mut saw_dom_sink = false;

    while let Some((v, in_event_props)) = work.pop() {
        if du.term_uses[v] {
            return false;
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } if *s == v => {
                    let Some(r) = op.result else {
                        return false;
                    };
                    if visited.insert((r, in_event_props)) {
                        work.push((r, in_event_props));
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::Aggregate { fields, .. } if !in_event_props => {
                    let Some(r) = op.result else {
                        return false;
                    };
                    if single_non_zst_field(types, func.values[r].ty)
                        .and_then(|(fi, _)| fields.get(fi as usize))
                        == Some(&v)
                    {
                        if visited.insert((r, false)) {
                            work.push((r, false));
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if !in_event_props && *base == v => {
                    let Some(r) = op.result else {
                        return false;
                    };
                    if single_non_zst_field(types, func.values[v].ty).map(|(fi, _)| fi)
                        == Some(*field)
                    {
                        if visited.insert((r, false)) {
                            work.push((r, false));
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        if matches!(
                            intr,
                            HostIntrinsic::Erase
                                | HostIntrinsic::Read
                                | HostIntrinsic::RawToJs
                                | HostIntrinsic::RawFromJs
                                | HostIntrinsic::OpaqueToJs
                                | HostIntrinsic::OpaqueFromJs
                        ) && args == &[v]
                        {
                            let Some(r) = op.result else {
                                return false;
                            };
                            if visited.insert((r, in_event_props)) {
                                work.push((r, in_event_props));
                            }
                            continue;
                        }
                        if !in_event_props
                            && intr == HostIntrinsic::ObjLit
                            && objlit_stores_val_only_in_dom_event_props(
                                func, interns, &du.defs, args, v,
                            )
                        {
                            let Some(r) = op.result else {
                                return false;
                            };
                            if visited.insert((r, true)) {
                                work.push((r, true));
                            }
                            continue;
                        }
                        if in_event_props
                            && is_intrinsic_react_element_objlit(op, func, interns, &du.defs, v)
                        {
                            saw_dom_sink = true;
                            continue;
                        }
                        return false;
                    }
                    if in_event_props {
                        if is_jsx_element_creation_call(op, interns)
                            && args.len() >= 2
                            && args[0] != v
                            && args[1] == v
                            && !args[2..].contains(&v)
                            && static_tag_str_of(func, interns, &du.defs, args[0]).is_some()
                        {
                            saw_dom_sink = true;
                            continue;
                        }
                        if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                            (semantic, callee)
                        {
                            if let Some(ctor) =
                                interns.str(*link_name).and_then(|s| element_ctors.get(s))
                            {
                                if ctor.props_param.is_some_and(|pi| args.get(pi) == Some(&v))
                                    && args
                                        .iter()
                                        .enumerate()
                                        .all(|(i, &a)| Some(i) == ctor.props_param || a != v)
                                    && args.get(ctor.type_param).is_some_and(|&tv| {
                                        static_tag_str_of(func, interns, &du.defs, tv).is_some()
                                    })
                                {
                                    saw_dom_sink = true;
                                    continue;
                                }
                            }
                        }
                    }
                    return false;
                }
                _ => return false,
            }
        }
    }
    saw_dom_sink
}

/// Returns `true` iff `op` is a `Callback0..4` creation whose closure captures or reads mutable /
/// non-`Freeze` `HostBox` state and is NOT strictly consumed as an intrinsic DOM `on*` event prop.
pub(super) fn is_unsafe_mutable_callback(
    op: &Op,
    mutable_box: &super::mutable_box::MutableBoxAnalysis,
    ctx: &BoxReadCheckCtx<'_>,
    element_ctors: &BTreeMap<JsName, super::analysis::ElementCtorHelper>,
) -> bool {
    if !matches!(
        call_host_intrinsic(op, ctx.interns),
        Some(
            HostIntrinsic::Callback0
                | HostIntrinsic::Callback1
                | HostIntrinsic::Callback2
                | HostIntrinsic::Callback3
                | HostIntrinsic::Callback4
        )
    ) {
        return false;
    }
    if !mutable_box.callback_reads_mutable_host_box(op, ctx) {
        return false;
    }
    !op.result.is_some_and(|res| {
        callback_used_only_as_dom_event_prop(ctx.func, ctx.interns, ctx.du, element_ctors, res)
    })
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
                        | HostIntrinsic::OpaqueToJs
                        | HostIntrinsic::OpaqueFromJs
                        | HostIntrinsic::Init
                        | HostIntrinsic::Once
                        | HostIntrinsic::Callback0
                        | HostIntrinsic::Callback1
                        | HostIntrinsic::Callback2
                        | HostIntrinsic::Callback3
                        | HostIntrinsic::Callback4
                );
            }
            if is_jsx_element_creation_call(op, interns)
                || is_react_element_ctor_call(op, interns, &facts.element_ctors)
            {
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

/// Pre-validated local build + in-place mutator chain feeding a `Move(src)` derived scope root.
struct FrozenMutatedDerivedSeed {
    internal_ops: BTreeSet<(RBlockId, usize)>,
    internal_vals: BTreeSet<ValueId>,
}

/// Returns `true` when `op_origin` and `anchor_origin` both come from the exact same inlined
/// helper call site in the enclosing component body.
///
/// When an [`mires_object::jir::origin::OriginTable`] is available, compares the outermost frame
/// (`inline_stack.last()`, since `inline_stack` is innermost-first) so statements from the same
/// inlined call site (including nested inlines within that helper) match even when each statement
/// retains its own distinct `OriginId`, while non-inlined component-body ops (`inline_stack == []`)
/// never match. When no origin table is attached (e.g. `OriginPolicy::None`, where `opt/inline`
/// stamps the call-site coordinate directly onto inlined ops), falls back to exact `OriginId`
/// equality (excluding the `NO_ORIGIN` sentinel).
fn same_inlined_call_site(
    origins: Option<&mires_object::jir::origin::OriginTable>,
    op_origin: OriginId,
    anchor_origin: OriginId,
) -> bool {
    if op_origin == crate::lower::plan::NO_ORIGIN || anchor_origin == crate::lower::plan::NO_ORIGIN
    {
        return false;
    }
    if let Some(table) = origins {
        if let Some(anchor_entry) = crate::lower::plan::resolve_origin(table, anchor_origin) {
            let Some(&anchor_site) = anchor_entry.inline_stack.last() else {
                return false;
            };
            let Some(op_entry) = crate::lower::plan::resolve_origin(table, op_origin) else {
                return false;
            };
            return op_entry.inline_stack.last() == Some(&anchor_site);
        }
    }
    op_origin == anchor_origin
}

/// Checks if a void (or unused-ZST) call is a render-pure, host-handle-free, `&mut`-free call
/// (e.g., an inlined instrumentation/diagnostic helper inside a pure derived function).
fn is_void_render_pure_call(
    op: &Op,
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    facts: &ProgramReactFacts,
) -> bool {
    let types = &interns.types;
    let void_res = op.result.is_none_or(|r| {
        types.is_zst(func.values[r].ty) && !du.term_uses[r] && du.uses[r].is_empty()
    });
    if !void_res {
        return false;
    }
    let OpKind::Call {
        callee,
        args,
        semantic,
        ..
    } = &op.kind
    else {
        return false;
    };
    if is_memo_cache_alloc(op, interns).is_some()
        || super::common::is_direct_react_hook_call(op, interns)
        || call_host_intrinsic(op, interns).is_some()
    {
        return false;
    }
    let pure_args = args.iter().all(|&a| {
        let ty = func.values[a].ty;
        !super::common::type_may_contain_host_handle(types, ty, 6)
            && !super::common::contains_mut_ref_or_mut_ptr(types, ty, 3)
    });
    if !pure_args {
        return false;
    }
    if let Some(HostPayload::Extern(_)) = semantic.host_payload() {
        return super::common::decode_extern_desc(op, interns).is_some_and(|desc| {
            !matches!(
                desc.op,
                mires_marker_abi::descriptor::JsOp::Set { .. }
                    | mires_marker_abi::descriptor::JsOp::IndexSet { .. }
            )
        });
    }
    if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) = (semantic, callee) {
        return interns
            .str(*link_name)
            .is_some_and(|c| facts.render_pure.contains(c));
    }
    false
}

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
    scope_kind: ScopeKind,
    frozen_seed: Option<FrozenMutatedDerivedSeed>,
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
        scope_kind: ScopeKind,
        frozen_seed: Option<FrozenMutatedDerivedSeed>,
    ) -> Self {
        Self {
            ctx,
            cell_facts,
            claimed,
            scope_output_vals,
            bi,
            anchor_oi,
            anchor_is_invoke,
            scope_kind,
            frozen_seed,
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
        let anchor_origin = anchor_op.origin;
        self.seed_anchor(anchor_op);
        self.drain_worklist()?;

        if self.scope_kind == ScopeKind::Derived
            && anchor_origin != OriginId(u32::MAX)
            && self.absorb_same_origin_void_pure_calls(anchor_origin)
        {
            self.drain_worklist()?;
        }

        self.verify_safety()?;
        let slice_ops: Vec<(RBlockId, usize)> = self.slice_set.into_iter().collect();
        Ok((slice_ops, self.dep_set.into_iter().collect()))
    }

    fn drain_worklist(&mut self) -> Result<(), &'static str> {
        loop {
            while let Some(v) = self.worklist.pop() {
                self.process_value(v)?;
            }
            if !self.drain_deferred_multi_use() {
                return Ok(());
            }
        }
    }

    /// Absorbs unclaimed void render-pure calls along the unique-predecessor chain of blocks
    /// touched by a `ScopeKind::Derived` slice when they originate from the exact same inlined
    /// call site as the anchor (with no intervening side-effecting op), so inlined derived
    /// helpers retain the same memoization behavior as out-of-line derived helpers.
    fn absorb_same_origin_void_pure_calls(&mut self, anchor_origin: OriginId) -> bool {
        let ctx = self.ctx;
        let origins = ctx.table.get(ctx.fn_name).and_then(|it| it.jir.origins());
        let mut max_origin_oi_by_block: BTreeMap<RBlockId, usize> = BTreeMap::new();
        for &(sb, so) in &self.slice_set {
            let Some(op) = ctx.func.blocks[sb].op(so) else {
                continue;
            };
            if same_inlined_call_site(origins, op.origin, anchor_origin) {
                max_origin_oi_by_block
                    .entry(sb)
                    .and_modify(|m| *m = (*m).max(so))
                    .or_insert(so);
            }
        }
        if max_origin_oi_by_block.is_empty() {
            return false;
        }
        let mut preds: IndexVec<RBlockId, Vec<RBlockId>> =
            IndexVec::from_elem(Vec::new(), ctx.func.blocks.len());
        for (pbi, pblk) in ctx.func.blocks.iter_enumerated() {
            pblk.term.for_each_target(|t| {
                preds[t.block].push(pbi);
            });
        }
        let mut absorbed = false;
        let mut scanned_blocks: BTreeSet<RBlockId> = BTreeSet::new();
        for (start_b, start_max_oi) in max_origin_oi_by_block {
            let mut cur_b = start_b;
            let mut oi = start_max_oi.min(ctx.func.blocks[cur_b].plain_ops.len());
            for _ in 0..8 {
                if !scanned_blocks.insert(cur_b) {
                    break;
                }
                let mut hit_barrier = false;
                while oi > 0 {
                    oi -= 1;
                    if !self.is_in_slice_window(cur_b, oi) {
                        hit_barrier = true;
                        break;
                    }
                    if self.slice_set.contains(&(cur_b, oi)) {
                        continue;
                    }
                    if self.claimed.contains(&(cur_b, oi)) {
                        hit_barrier = true;
                        break;
                    }
                    let op = &ctx.func.blocks[cur_b].plain_ops[oi];
                    if same_inlined_call_site(origins, op.origin, anchor_origin)
                        && is_void_render_pure_call(
                            op,
                            ctx.func,
                            ctx.interns,
                            &ctx.an.du,
                            ctx.facts,
                        )
                    {
                        self.slice_set.insert((cur_b, oi));
                        op.kind.for_each_use(|u| self.worklist.push(u));
                        absorbed = true;
                        continue;
                    }
                    let is_noop_drop = matches!(
                        &op.kind,
                        OpKind::Drop { root, path, glue }
                            if is_effectively_noop_drop_with_rcfree(
                                ctx.func,
                                ctx.interns,
                                ctx.funcs,
                                Some(ctx.heap),
                                &ctx.facts.committed_rcfree,
                                *root,
                                path,
                                glue,
                            )
                    );
                    let box_read_ctx = BoxReadCheckCtx {
                        func: ctx.func,
                        interns: ctx.interns,
                        items: ctx.items,
                        mb_facts: &ctx.facts.mutable_box,
                        du: &ctx.an.du,
                        stable_values: Some(&ctx.an.stable_values),
                    };
                    if (!ctx
                        .an
                        .mutable_box
                        .op_reads_mutable_host_box(op, &box_read_ctx)
                        && !is_unsafe_mutable_callback(
                            op,
                            &ctx.an.mutable_box,
                            &box_read_ctx,
                            &ctx.facts.element_ctors,
                        )
                        && op_is_absorbable_pure(op, ctx.func, ctx.interns, ctx.facts))
                        || matches!(op.kind, OpKind::CellAlloc(_))
                        || is_noop_drop
                    {
                        continue;
                    }
                    hit_barrier = true;
                    break;
                }
                if hit_barrier || preds[cur_b].len() != 1 {
                    break;
                }
                let pred = preds[cur_b][0];
                if pred == cur_b || !ctx.an.doms.dominates(ctx.anchor.block(), pred) {
                    break;
                }
                let pred_plain_len = ctx.func.blocks[pred].plain_ops.len();
                match &ctx.func.blocks[pred].term {
                    RTerm::Goto(t) if t.block == cur_b && t.args.is_empty() => {
                        cur_b = pred;
                        oi = pred_plain_len;
                    }
                    RTerm::Invoke {
                        op: inv_op,
                        normal,
                        unwind,
                    } if normal.block == cur_b
                        && normal.args.is_empty()
                        && unwind.args.is_empty() =>
                    {
                        if self.slice_set.contains(&(pred, pred_plain_len)) {
                            cur_b = pred;
                            oi = pred_plain_len;
                            continue;
                        }
                        if !self.is_in_slice_window(pred, pred_plain_len)
                            || self.claimed.contains(&(pred, pred_plain_len))
                        {
                            break;
                        }
                        if same_inlined_call_site(origins, inv_op.origin, anchor_origin)
                            && is_void_render_pure_call(
                                inv_op,
                                ctx.func,
                                ctx.interns,
                                &ctx.an.du,
                                ctx.facts,
                            )
                        {
                            self.slice_set.insert((pred, pred_plain_len));
                            inv_op.kind.for_each_use(|u| self.worklist.push(u));
                            absorbed = true;
                            cur_b = pred;
                            oi = pred_plain_len;
                            continue;
                        }
                        break;
                    }
                    _ => break,
                }
            }
        }
        absorbed
    }

    fn is_in_slice_window(&self, b: RBlockId, o: usize) -> bool {
        let ctx = self.ctx;
        if ctx.an.in_loop[b.0 as usize]
            || !ctx.an.doms.dominates(ctx.anchor.block(), b)
            || !ctx.an.doms.dominates(b, self.bi)
        {
            return false;
        }
        if ctx.anchor.is_at_or_before(b, o) {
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
        if let Some(seed) = self.frozen_seed.take() {
            for &loc in &seed.internal_ops {
                self.slice_set.insert(loc);
            }
            for &iv in &seed.internal_vals {
                self.visited_vals.insert(iv);
            }
            for &(sb, so) in &seed.internal_ops {
                if let Some(sop) = ctx.func.blocks[sb].op(so) {
                    sop.kind.for_each_use(|u| {
                        if !self.visited_vals.contains(&u) {
                            self.worklist.push(u);
                        }
                    });
                }
            }
            return;
        }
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
        if let Some((def_bi, def_oi)) = self.ctx.an.du.defs[v] {
            if let Some(def_op) = self.ctx.func.blocks[def_bi].op(def_oi) {
                let box_read_ctx = BoxReadCheckCtx {
                    func: self.ctx.func,
                    interns: self.ctx.interns,
                    items: self.ctx.items,
                    mb_facts: &self.ctx.facts.mutable_box,
                    du: &self.ctx.an.du,
                    stable_values: Some(&self.ctx.an.stable_values),
                };
                if is_unsafe_mutable_callback(
                    def_op,
                    &self.ctx.an.mutable_box,
                    &box_read_ctx,
                    &self.ctx.facts.element_ctors,
                ) {
                    return false;
                }
            }
        }
        let eq = eq_class_of_with_rcfree(
            self.ctx.interns,
            self.ctx.heap,
            &self.ctx.facts.committed_rcfree,
            self.ctx.func.values[v].ty,
        );
        if !eq.is_comparable() {
            return false;
        }
        !(matches!(eq, EqClass::HandleStrictEq | EqClass::RcFreeStrictEq)
            && !self.cell_facts.val_mut_locs[v].is_empty())
    }

    fn is_sound_cell_dep(&self, cell: CellId) -> bool {
        let eq = eq_class_of_with_rcfree(
            self.ctx.interns,
            self.ctx.heap,
            &self.ctx.facts.committed_rcfree,
            self.ctx.func.cells[cell].ty,
        );
        if !eq.is_comparable() {
            return false;
        }
        !(matches!(eq, EqClass::HandleStrictEq | EqClass::RcFreeStrictEq)
            && !self.cell_facts.cell_mut_locs[cell].is_empty())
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
            return Ok(self.try_absorb_fresh_host_builder(v));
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

    /// Absorbs a fresh local `HostIntrinsic::ObjLit` builder (e.g. `Style::new()
    /// .position("absolute").width("100%")...` or `{ zIndex: u }`) together with every
    /// `HostIntrinsic::PropSet` and single-non-ZST-field wrapper op in the slice window when:
    /// - all uses of the fresh object (and every wrapper alias) are contained inside
    ///   `builder_ops ∪ slice_set`,
    /// - every `PropSet` uses a render-invariant key and either a render-invariant value or a
    ///   non-handle primitive scalar (`DirectStrictEq`, e.g. `f64`/`i32`/`u32`/`bool`) so mutable
    ///   host-handle stores remain fail-closed,
    /// - every mutation dominates every consumer in `slice_set`, and no mutable `HostBox` is read.
    fn try_absorb_fresh_host_builder(&mut self, root_v: ValueId) -> bool {
        let ctx = self.ctx;
        let func = ctx.func;
        let types = &ctx.interns.types;
        let invoke_edges_bare = |b: RBlockId, o: usize| -> bool {
            o < func.blocks[b].plain_ops.len()
                || matches!(
                    &func.blocks[b].term,
                    RTerm::Invoke { normal, unwind, .. }
                        if normal.args.is_empty() && unwind.args.is_empty()
                )
        };
        // 1. Trace backward from `root_v` through pure single-field wrappers to a fresh
        //    `HostIntrinsic::ObjLit` inside the slice window.
        let mut origin_v = root_v;
        let mut origin_loc = None;
        for _ in 0..16 {
            let Some((dbi, doi)) = ctx.an.du.defs[origin_v] else {
                return false;
            };
            if !self.is_in_slice_window(dbi, doi)
                || self.claimed.contains(&(dbi, doi))
                || !invoke_edges_bare(dbi, doi)
            {
                return false;
            }
            let Some(dop) = func.blocks[dbi].op(doi) else {
                return false;
            };
            if call_host_intrinsic(dop, ctx.interns) == Some(HostIntrinsic::ObjLit) {
                origin_loc = Some((dbi, doi));
                break;
            }
            if let Some(prev) = host_builder_wrapper_step(func, ctx.interns, dop, None) {
                origin_v = prev;
            } else {
                return false;
            }
        }
        let Some((origin_bi, origin_oi)) = origin_loc else {
            return false;
        };
        let Some(origin_op) = func.blocks[origin_bi].op(origin_oi) else {
            return false;
        };
        let box_read_ctx = BoxReadCheckCtx {
            func,
            interns: ctx.interns,
            items: ctx.items,
            mb_facts: &ctx.facts.mutable_box,
            du: &ctx.an.du,
            stable_values: Some(&ctx.an.stable_values),
        };
        if ctx
            .an
            .mutable_box
            .op_reads_mutable_host_box(origin_op, &box_read_ctx)
        {
            return false;
        }

        // 2. Forward closure from `origin_v`: every transitive use of `origin_v` and its wrapper
        //    aliases must be either an existing op in `slice_set`, a pure single-field wrapper, a
        //    no-op `Drop`, or an in-window `HostIntrinsic::PropSet` storing a stable value or
        //    non-handle primitive scalar onto the fresh object.
        const MAX_BUILDER_NODES: usize = 128;
        let mut builder_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::from([(origin_bi, origin_oi)]);
        let mut builder_vals: BTreeSet<ValueId> = BTreeSet::from([origin_v]);
        let mut prop_set_locs: Vec<(RBlockId, usize)> = Vec::new();
        let mut consumer_locs: Vec<(RBlockId, usize)> = Vec::new();
        let mut work: Vec<ValueId> = vec![origin_v];
        let is_safe_prop_val = |val: ValueId| -> bool {
            is_safe_host_builder_prop_val(
                ctx,
                self.cell_facts,
                &box_read_ctx,
                val,
                8,
                &mut BTreeSet::new(),
            )
        };

        while let Some(u) = work.pop() {
            if builder_vals.len() > MAX_BUILDER_NODES || builder_ops.len() > MAX_BUILDER_NODES {
                return false;
            }
            if ctx.an.du.term_uses[u] || self.cell_facts.val_mut_fields.contains_key(&u) {
                return false;
            }
            for &(ub, uo) in &ctx.an.du.uses[u] {
                if self.slice_set.contains(&(ub, uo)) {
                    consumer_locs.push((ub, uo));
                    continue;
                }
                if builder_ops.contains(&(ub, uo)) {
                    continue;
                }
                if !self.is_in_slice_window(ub, uo)
                    || self.claimed.contains(&(ub, uo))
                    || !invoke_edges_bare(ub, uo)
                    || !ctx.an.doms.dominates(origin_bi, ub)
                    || (origin_bi == ub && uo <= origin_oi)
                {
                    return false;
                }
                let Some(uop) = func.blocks[ub].op(uo) else {
                    return false;
                };
                if host_builder_wrapper_step(func, ctx.interns, uop, Some(u)).is_some() {
                    let Some(res) = uop.result else {
                        return false;
                    };
                    builder_ops.insert((ub, uo));
                    if builder_vals.insert(res) {
                        work.push(res);
                    }
                    continue;
                }
                if matches!(
                    &uop.kind,
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    } if *r == u
                ) {
                    builder_ops.insert((ub, uo));
                    continue;
                }
                let is_builder_set = call_host_intrinsic(uop, ctx.interns)
                    == Some(HostIntrinsic::PropSet)
                    && matches!(
                        &uop.kind,
                        OpKind::Call { args, .. }
                            if args.len() == 3
                                && args[0] == u
                                && args[1] != u
                                && args[2] != u
                                && ctx.an.stable_values[args[1]]
                                && is_safe_prop_val(args[2])
                    )
                    && uop.result.is_none_or(|r| {
                        types.is_zst(func.values[r].ty)
                            && !ctx.an.du.term_uses[r]
                            && ctx.an.du.uses[r].is_empty()
                    })
                    && !ctx
                        .an
                        .mutable_box
                        .op_reads_mutable_host_box(uop, &box_read_ctx);
                if is_builder_set {
                    builder_ops.insert((ub, uo));
                    prop_set_locs.push((ub, uo));
                    continue;
                }
                return false;
            }
        }

        if prop_set_locs.is_empty() || !builder_vals.contains(&root_v) || consumer_locs.is_empty() {
            return false;
        }
        for &(mb, mo) in &prop_set_locs {
            if let Some(Op {
                kind: OpKind::Call { args, .. },
                ..
            }) = func.blocks[mb].op(mo)
            {
                if args[1..].iter().any(|a| builder_vals.contains(a)) {
                    return false;
                }
            }
        }
        for &bv in &builder_vals {
            if !self.cell_facts.val_mut_locs[bv]
                .iter()
                .all(|loc| builder_ops.contains(loc) || self.slice_set.contains(loc))
            {
                return false;
            }
        }
        for &(mb, mo) in &prop_set_locs {
            for &(cb, co) in &consumer_locs {
                if !ctx.an.doms.dominates(mb, cb) || (mb == cb && mo >= co) {
                    return false;
                }
            }
        }

        // 3. Commit the fresh object, wrappers, and `PropSet` ops into `slice_set` and push all
        //    non-builder operand values onto `self.worklist` so reactive property values are
        //    tracked as exact dependencies.
        for &loc in &builder_ops {
            self.slice_set.insert(loc);
        }
        for &bv in &builder_vals {
            self.visited_vals.insert(bv);
            self.deferred_multi_use.remove(&bv);
        }
        for &(sb, so) in &builder_ops {
            if let Some(sop) = func.blocks[sb].op(so) {
                sop.kind.for_each_use(|arg| {
                    if !builder_vals.contains(&arg) {
                        self.worklist.push(arg);
                    }
                });
            }
        }
        true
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
        let cannot_be_ext_dep =
            !eq_class_of_with_rcfree(ctx.interns, ctx.heap, &ctx.facts.committed_rcfree, v_ty)
                .is_comparable()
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

        // Never absorb:
        // - a reactive `StandardOperation` converting an incomparable slice/str ref into a
        //   comparable value, OR an O(1) trivial accessor (`NativeStrAsStr`/`StringAsStr`/`VecLen`)
        //   projecting an O(1) leaf (`&str` `StrStrictEq` / `usize`) off a wider/sentinel-needing
        //   container (`NativeString` / `NativeVec`),
        // - an `OpKind::Deref` reading a comparable value through an external/incomparable
        //   reference (e.g. `internals.z` or `&node.data`), or
        // - an `OpKind::Field` projecting a narrower comparable field (whether O(1) leaf or a
        //   sub-struct such as `props.position: EdgePosition` off a wider `BezierEdgeProps`) out
        //   of a multi-field struct/tuple/enum (avoiding deep equality and false invalidations on
        //   unrelated sibling fields) — unless that container/pointer originates from a locally
        //   constructed exclusive `Aggregate`/cell in the slice window.
        let field_from_local_agg = self.field_from_local_agg(def_op, def_loc);
        let v_eq_class =
            eq_class_of_with_rcfree(ctx.interns, ctx.heap, &ctx.facts.committed_rcfree, v_ty);
        let is_o1_leaf_eq_ty = |ty: TypeId, eq_c: EqClass| -> bool {
            is_host_handle_like(types, ty)
                || matches!(
                    eq_c,
                    EqClass::ScalarEq
                        | EqClass::FloatEq
                        | EqClass::HandleStrictEq
                        | EqClass::RcFreeStrictEq
                        | EqClass::StrStrictEq
                )
        };
        let is_o1_leaf_eq = is_o1_leaf_eq_ty(v_ty, v_eq_class);
        let safe_non_o1_ext_dep = || -> bool {
            self.cell_facts.move_locs[v].is_empty()
                || is_read_only_gc_result(
                    ReadOnlyAuditEnv {
                        table: ctx.table,
                        funcs: ctx.funcs,
                        live: ctx.live,
                        items: ctx.items,
                        render_pure: &ctx.facts.render_pure,
                        heap: Some(ctx.heap),
                        committed_rcfree: &ctx.facts.committed_rcfree,
                    },
                    ctx.fn_name,
                    v,
                )
        };
        let keep_as_comparable_dep = !is_stable
            && v_eq_class.is_comparable()
            && (matches!(
                &def_op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(std_op),
                    args,
                    ..
                } if args.iter().any(|&a| {
                    if ctx.an.stable_values[a] {
                        return false;
                    }
                    let a_ty = ctx.func.values[a].ty;
                    let a_eq = eq_class_of_with_rcfree(
                        ctx.interns,
                        ctx.heap,
                        &ctx.facts.committed_rcfree,
                        a_ty,
                    );
                    !a_eq.is_comparable()
                        || (is_o1_leaf_eq
                            && super::purity::is_trivial_std_accessor(*std_op)
                            && !is_o1_leaf_eq_ty(a_ty, a_eq))
                })
            ) || (self.is_sound_val_dep(v)
                && matches!(
                    &def_op.kind,
                    OpKind::Deref(ptr) if !self.deref_from_local_slice_source(*ptr)
                )
                && (is_o1_leaf_eq || safe_non_o1_ext_dep()))
                || (!field_from_local_agg
                    && self.is_sound_val_dep(v)
                    && matches!(
                        &def_op.kind,
                        OpKind::Field {
                            base,
                            variant,
                            ..
                        } if match variant {
                            None => super::common::single_non_zst_field(types, ctx.func.values[*base].ty)
                                .is_none(),
                            Some(_) => matches!(
                                eq_class_of_with_rcfree(
                                    ctx.interns,
                                    ctx.heap,
                                    &ctx.facts.committed_rcfree,
                                    ctx.func.values[*base].ty,
                                ),
                                EqClass::Structural | EqClass::Opaque
                            ),
                        }
                    )
                    && (is_o1_leaf_eq || safe_non_o1_ext_dep())));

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
            .op_reads_mutable_host_box(def_op, &box_read_ctx)
            || is_unsafe_mutable_callback(
                def_op,
                &ctx.an.mutable_box,
                &box_read_ctx,
                &ctx.facts.element_ctors,
            );

        !is_reactive_nontrivial_call
            && !keep_as_comparable_dep
            && !unsafe_host_read
            && op_is_absorbable_pure(def_op, ctx.func, ctx.interns, ctx.facts)
    }

    fn deref_from_local_slice_source(&self, ptr: ValueId) -> bool {
        let ctx = self.ctx;
        let mut cur = ptr;
        for _ in 0..8 {
            let Some((pbi, poi)) = ctx.an.du.defs[cur] else {
                return false;
            };
            if !self.is_in_slice_window(pbi, poi) || self.claimed.contains(&(pbi, poi)) {
                return false;
            }
            let Some(pop) = ctx.func.blocks[pbi].op(poi) else {
                return false;
            };
            match &pop.kind {
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => cur = *s,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    return self.cell_facts.cell_stores[*cell].len() == 1
                        && self.cell_facts.cell_stores[*cell]
                            .iter()
                            .all(|&(sbi, soi, _)| {
                                self.is_in_slice_window(sbi, soi)
                                    && !self.claimed.contains(&(sbi, soi))
                            });
                }
                OpKind::BorrowView {
                    root: Root::Value(base),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(base),
                    ..
                } => {
                    return ctx.an.du.defs[*base].is_some_and(|(bbi, boi)| {
                        self.is_in_slice_window(bbi, boi)
                            && !self.claimed.contains(&(bbi, boi))
                            && ctx.func.blocks[bbi]
                                .op(boi)
                                .is_some_and(|bop| matches!(bop.kind, OpKind::Aggregate { .. }))
                    });
                }
                _ => return false,
            }
        }
        false
    }

    fn field_from_local_agg(&self, def_op: &Op, def_loc: (RBlockId, usize)) -> bool {
        let OpKind::Field { base, .. } = &def_op.kind else {
            return false;
        };
        let ctx = self.ctx;
        let mut cur = *base;
        let mut use_loc = def_loc;
        for _ in 0..8 {
            let all_uses_in_slice = ctx.an.du.uses[cur].iter().all(|loc| {
                if *loc == use_loc || self.slice_set.contains(loc) {
                    return true;
                }
                // A sibling `Field` projection off the same local `Aggregate` (e.g. a multi-use
                // props builder `{ a, b }` whose fields both feed an already-sliced `ObjLit`) is
                // absorbed by the deferred fixpoint once its uses are already in `self.slice_set`.
                if self.is_in_slice_window(loc.0, loc.1) && !self.claimed.contains(loc) {
                    if let Some(sib_op) = ctx.func.blocks[loc.0].op(loc.1) {
                        if matches!(sib_op.kind, OpKind::Field { .. }) {
                            if let Some(sib_res) = sib_op.result {
                                return !ctx.an.du.term_uses[sib_res]
                                    && ctx.an.du.uses[sib_res]
                                        .iter()
                                        .all(|u| self.slice_set.contains(u));
                            }
                        }
                    }
                }
                false
            });
            if ctx.an.du.term_uses[cur] || !all_uses_in_slice {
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
        if !mutable && self.local_cells_in_slice.contains(&cell) {
            self.slice_set.insert(def_loc);
            return Ok(());
        }
        let stores = &self.cell_facts.cell_stores[cell];
        // Exclusive single-store in-window local cell read via shared `BorrowView`/`RawView`
        // (e.g., `format!` `[Argument<'_>; N]` array cell or local `XyPosition` struct cell read
        // via `&o.x` / `&o.y`): absorb `CellStore` and `def_loc` into `miss_bb` and slice through
        // `stored_v`, with `verify_safety` enforcing that every use of `cell` stays inside the
        // slice.
        if !mutable && stores.len() == 1 {
            let (sbi, soi, stored_v) = stores[0];
            let store_in_win =
                self.is_in_slice_window(sbi, soi) && !self.claimed.contains(&(sbi, soi));
            if store_in_win && !self.cell_facts.cell_has_real_drop[cell] {
                let already_exclusive = self.cell_facts.cell_uses[cell].iter().all(|loc| {
                    *loc == def_loc || *loc == (sbi, soi) || self.slice_set.contains(loc)
                });
                let all_uses_in_win_readonly = self.cell_facts.cell_uses[cell].iter().all(|&loc| {
                    if loc == def_loc || loc == (sbi, soi) || self.slice_set.contains(&loc) {
                        return true;
                    }
                    if !self.is_in_slice_window(loc.0, loc.1) || self.claimed.contains(&loc) {
                        return false;
                    }
                    ctx.func.blocks[loc.0].op(loc.1).is_some_and(|uop| {
                        matches!(
                            uop.kind,
                            OpKind::CellLoad(_)
                                | OpKind::BorrowView { mutable: false, .. }
                                | OpKind::RawView { mutable: false, .. }
                        )
                    })
                });
                let no_mut_borrow_on_cell =
                    self.cell_facts.cell_mut_locs[cell].iter().all(|&loc| {
                        ctx.func.blocks[loc.0].op(loc.1).is_some_and(|mop| {
                            matches!(
                                mop.kind,
                                OpKind::BorrowView { mutable: false, .. }
                                    | OpKind::RawView { mutable: false, .. }
                            )
                        })
                    });
                let external_path_would_fail = !path.is_empty()
                    || !self.cell_facts.cell_mut_locs[cell].is_empty()
                    || !self.is_sound_val_dep(stored_v);
                if no_mut_borrow_on_cell
                    && (already_exclusive || (all_uses_in_win_readonly && external_path_would_fail))
                {
                    self.slice_set.insert(def_loc);
                    self.slice_set.insert((sbi, soi));
                    self.local_cells_in_slice.insert(cell);
                    self.worklist.push(stored_v);
                    return Ok(());
                }
            }
        }
        if !path.is_empty() {
            return if is_stable {
                Ok(())
            } else {
                Err("borrow-cell-nonempty-path")
            };
        }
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
                StandardOperation::VecAsSlice
                    | StandardOperation::NativeVecAsSlice
                    | StandardOperation::StringAsStr
                    | StandardOperation::NativeStrAsStr
                    | StandardOperation::RcDeref
            ) && args.len() == 1 =>
            {
                self.worklist.push(args[0]);
                Ok(())
            }
            OpKind::NativeVec(nv)
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                ) =>
            {
                if let mires_jir_ssa::repr::NativeVecAction::AsSlice { vec } = nv.action {
                    self.worklist.push(vec);
                    Ok(())
                } else {
                    Err("ext-dep-incomparable-op")
                }
            }
            OpKind::SoaVec(soa)
                if matches!(
                    soa.action,
                    mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                ) =>
            {
                if let mires_jir_ssa::repr::SoaVecAction::AsSlice { vec } = soa.action {
                    self.worklist.push(vec);
                    Ok(())
                } else {
                    Err("ext-dep-incomparable-op")
                }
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
            if super::common::op_sinks_past_move_or_mut(
                ctx.func,
                &ctx.an.du,
                &self.slice_set,
                &self.local_cells_in_slice,
                (sb, so),
                (self.bi, self.anchor_oi),
                &self.cell_facts.move_locs,
                &self.cell_facts.val_mut_locs,
                &self.cell_facts.cell_stores,
                &self.cell_facts.cell_mut_locs,
            ) {
                return Err("safety-sunk-past-move");
            }
        }
        for cell in &self.local_cells_in_slice {
            if self.cell_facts.cell_uses[*cell]
                .iter()
                .any(|loc| !self.slice_set.contains(loc))
            {
                return Err("safety-local-cell-external-use");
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

/// Recognizes a single-non-ZST-field wrapper or opaque JS value coercion step on a fresh host
/// object builder (e.g. `Style(JsValue)` -> `Erase` -> `OpaqueFromJs` -> `OpaqueToJs` -> `PropSet`).
fn host_builder_wrapper_step(
    func: &Func,
    interns: &Interns,
    op: &Op,
    expected_in: Option<ValueId>,
) -> Option<ValueId> {
    let types = &interns.types;
    match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) => {
            if expected_in.is_none_or(|e| e == *s) {
                Some(*s)
            } else {
                None
            }
        }
        OpKind::Cast {
            kind:
                crate::jir::semantic::CastKind::Subtype
                | crate::jir::semantic::CastKind::PointerCoercion
                | crate::jir::semantic::CastKind::Transmute,
            v: s,
            ..
        } => {
            if expected_in.is_none_or(|e| e == *s) {
                Some(*s)
            } else {
                None
            }
        }
        OpKind::Field {
            base,
            variant: None,
            ..
        } => {
            if super::common::single_non_zst_field(types, func.values[*base].ty).is_some()
                && expected_in.is_none_or(|e| e == *base)
            {
                Some(*base)
            } else {
                None
            }
        }
        OpKind::Aggregate { fields, .. } => {
            let mut non_zst = fields
                .iter()
                .copied()
                .filter(|&f| !types.is_zst(func.values[f].ty));
            match (non_zst.next(), non_zst.next()) {
                (Some(only), None) if expected_in.is_none_or(|e| e == only) => Some(only),
                _ => None,
            }
        }
        OpKind::Call { args, .. }
            if args.len() == 1
                && matches!(
                    call_host_intrinsic(op, interns),
                    Some(
                        HostIntrinsic::Erase
                            | HostIntrinsic::Read
                            | HostIntrinsic::OpaqueToJs
                            | HostIntrinsic::OpaqueFromJs
                    )
                ) =>
        {
            if expected_in.is_none_or(|e| e == args[0]) {
                Some(args[0])
            } else {
                None
            }
        }
        _ => None,
    }
}

/// True iff `val` is a render-invariant or primitive JS property value safe to store onto a fresh
/// local `ObjLit` builder (e.g. `Style::new().z_index(f64).width(opt_f64).transform(str)`).
///
/// Peels `Copy`/`Move`/`Cast`/`Erase`/`Read`, accepts `Undefined`/`Null`, pure primitive-returning
/// `IntoPropValue`-style helpers, unmutated multi-store `CellLoad`s, and non-entry, non-loop block
/// parameters (such as `Option<f64> -> JsValue` phi merges) while failing closed on arbitrary or
/// mutable JS host handles (`HostBox`, `JsObject`, function params).
fn is_safe_host_builder_prop_val(
    ctx: &ScopePlanCtx<'_>,
    cell_facts: &FunctionCellFacts,
    box_read_ctx: &BoxReadCheckCtx<'_>,
    val: ValueId,
    depth: u8,
    visiting: &mut BTreeSet<ValueId>,
) -> bool {
    if depth == 0 {
        return false;
    }
    if ctx.an.stable_values[val] {
        return true;
    }
    let func = ctx.func;
    let types = &ctx.interns.types;
    let vty = func.values[val].ty;
    if !is_host_handle_like(types, vty)
        && matches!(
            eq_class_of_with_rcfree(ctx.interns, ctx.heap, &ctx.facts.committed_rcfree, vty),
            EqClass::Zst
                | EqClass::ScalarEq
                | EqClass::FloatEq
                | EqClass::StrStrictEq
                | EqClass::NativeString
        )
    {
        return true;
    }
    if !visiting.insert(val) {
        return false;
    }
    let ok = if let Some((dbi, doi)) = ctx.an.du.defs[val] {
        if let Some(dop) = func.blocks[dbi].op(doi) {
            if ctx
                .an
                .mutable_box
                .op_reads_mutable_host_box(dop, box_read_ctx)
            {
                false
            } else {
                match &dop.kind {
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast {
                        kind:
                            crate::jir::semantic::CastKind::Subtype
                            | crate::jir::semantic::CastKind::PointerCoercion
                            | crate::jir::semantic::CastKind::Transmute,
                        v: s,
                        ..
                    } => is_safe_host_builder_prop_val(
                        ctx,
                        cell_facts,
                        box_read_ctx,
                        *s,
                        depth - 1,
                        visiting,
                    ),
                    OpKind::CellLoad(cell)
                        if cell_facts.cell_mut_locs[*cell].is_empty()
                            && !cell_facts.cell_stores[*cell].is_empty() =>
                    {
                        cell_facts.cell_stores[*cell].iter().all(|&(_, _, sv)| {
                            is_safe_host_builder_prop_val(
                                ctx,
                                cell_facts,
                                box_read_ctx,
                                sv,
                                depth - 1,
                                visiting,
                            )
                        })
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => match call_host_intrinsic(dop, ctx.interns) {
                        Some(HostIntrinsic::Undefined | HostIntrinsic::Null) => true,
                        Some(HostIntrinsic::Erase) if args.len() == 1 => {
                            let arg_ty = types.peeled(func.values[args[0]].ty);
                            let is_shared_str_ref = matches!(
                                types.get(arg_ty).map(|d| &d.kind),
                                Some(TypeKind::Reference {
                                    mutable: false,
                                    pointee,
                                }) if matches!(
                                    types.get(types.peeled(*pointee)).map(|d| &d.kind),
                                    Some(TypeKind::Str)
                                )
                            );
                            is_shared_str_ref
                                || is_safe_host_builder_prop_val(
                                    ctx,
                                    cell_facts,
                                    box_read_ctx,
                                    args[0],
                                    depth - 1,
                                    visiting,
                                )
                        }
                        Some(HostIntrinsic::Read) if args.len() == 1 => {
                            is_safe_host_builder_prop_val(
                                ctx,
                                cell_facts,
                                box_read_ctx,
                                args[0],
                                depth - 1,
                                visiting,
                            )
                        }
                        None if matches!(semantic, CallSemantic::Ordinary) => {
                            if let RCallee::Direct { link_name, .. } = callee {
                                ctx.interns.str(*link_name).is_some_and(|cname| {
                                    let jn = JsName::new(cname.to_owned());
                                    if !ctx.facts.render_pure.contains(&jn)
                                        || ctx.facts.returns_fresh_host_obj.contains(&jn)
                                    {
                                        return false;
                                    }
                                    let args_non_handle = args.iter().all(|&a| {
                                        let aty = func.values[a].ty;
                                        !super::common::type_may_contain_host_handle(types, aty, 6)
                                    });
                                    if !args_non_handle {
                                        return false;
                                    }
                                    let (Some(Ok(cfunc)), Some(cinterns)) = (
                                        ctx.funcs.get(&jn),
                                        ctx.table.get(&jn).and_then(|it| it.jir.interns()),
                                    ) else {
                                        return false;
                                    };
                                    callee_returns_only_safe_prop_primitive(
                                        cfunc,
                                        cinterns,
                                        ctx.heap,
                                        &ctx.facts.committed_rcfree,
                                    )
                                })
                            } else {
                                false
                            }
                        }
                        _ => false,
                    },
                    _ => false,
                }
            }
        } else {
            false
        }
    } else {
        // Non-entry, non-loop block parameter (e.g. `Option<f64>` -> `f64 | undefined`): accept iff
        // every reachable incoming edge passes a safe primitive property value.
        let param_loc = func.blocks.iter_enumerated().find_map(|(bi, blk)| {
            blk.params
                .iter()
                .position(|&p| p == val)
                .map(|pos| (bi, pos))
        });
        match param_loc {
            Some((pbi, pos)) if pbi != RBlockId(0) && !ctx.an.in_loop[pbi.0 as usize] => {
                let mut incoming = Vec::new();
                for (pred_bi, pred_blk) in func.blocks.iter_enumerated() {
                    if !ctx.an.doms.is_reachable(pred_bi) {
                        continue;
                    }
                    pred_blk.term.for_each_target(|t| {
                        if t.block == pbi {
                            if let Some(&arg) = t.args.get(pos) {
                                if arg != val {
                                    incoming.push(arg);
                                }
                            }
                        }
                    });
                }
                !incoming.is_empty()
                    && incoming.into_iter().all(|arg| {
                        is_safe_host_builder_prop_val(
                            ctx,
                            cell_facts,
                            box_read_ctx,
                            arg,
                            depth - 1,
                            visiting,
                        )
                    })
            }
            _ => false,
        }
    };
    visiting.remove(&val);
    ok
}

/// Verifies that every reachable `Return(Some(rv))` of a `render_pure` helper with host-handle-free
/// arguments (e.g. `<Option<f64> as IntoPropValue>::into_prop_value` or
/// `<String as IntoPropValue>::into_prop_value`) produces only a JS primitive/string/`undefined`/
/// `null` value (never a mutable JS object or handle).
fn callee_returns_only_safe_prop_primitive(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
) -> bool {
    struct PrimPropCtx<'a> {
        func: &'a Func,
        interns: &'a Interns,
        heap: &'a HeapPlan,
        committed_rcfree: &'a BTreeSet<TypeId>,
        du: DefsAndUses,
        doms: Dominators,
        in_loop: Vec<bool>,
    }

    impl PrimPropCtx<'_> {
        fn check(&self, val: ValueId, depth: u8, visiting: &mut BTreeSet<ValueId>) -> bool {
            if depth == 0 {
                return false;
            }
            let types = &self.interns.types;
            let vty = self.func.values[val].ty;
            if !is_host_handle_like(types, vty)
                && matches!(
                    eq_class_of_with_rcfree(self.interns, self.heap, self.committed_rcfree, vty),
                    EqClass::Zst
                        | EqClass::ScalarEq
                        | EqClass::FloatEq
                        | EqClass::StrStrictEq
                        | EqClass::NativeString
                )
            {
                return true;
            }
            if !visiting.insert(val) {
                return false;
            }
            let ok = if let Some((dbi, doi)) = self.du.defs[val] {
                self.func.blocks[dbi]
                    .op(doi)
                    .is_some_and(|dop| match &dop.kind {
                        OpKind::Const(_) => true,
                        OpKind::Copy(s)
                        | OpKind::Move(s)
                        | OpKind::Cast {
                            kind:
                                crate::jir::semantic::CastKind::Subtype
                                | crate::jir::semantic::CastKind::PointerCoercion
                                | crate::jir::semantic::CastKind::Transmute,
                            v: s,
                            ..
                        } => self.check(*s, depth - 1, visiting),
                        OpKind::Call { args, .. } => match call_host_intrinsic(dop, self.interns) {
                            Some(HostIntrinsic::Undefined | HostIntrinsic::Null) => true,
                            Some(HostIntrinsic::Erase) if args.len() == 1 => {
                                let arg_ty = types.peeled(self.func.values[args[0]].ty);
                                let is_shared_str_ref = matches!(
                                    types.get(arg_ty).map(|d| &d.kind),
                                    Some(TypeKind::Reference {
                                        mutable: false,
                                        pointee,
                                    }) if matches!(
                                        types.get(types.peeled(*pointee)).map(|d| &d.kind),
                                        Some(TypeKind::Str)
                                    )
                                );
                                is_shared_str_ref || self.check(args[0], depth - 1, visiting)
                            }
                            _ => false,
                        },
                        _ => false,
                    })
            } else {
                let param_loc = self.func.blocks.iter_enumerated().find_map(|(bi, blk)| {
                    blk.params
                        .iter()
                        .position(|&p| p == val)
                        .map(|pos| (bi, pos))
                });
                match param_loc {
                    Some((pbi, pos)) if pbi != RBlockId(0) && !self.in_loop[pbi.0 as usize] => {
                        let mut incoming = Vec::new();
                        for (pred_bi, pred_blk) in self.func.blocks.iter_enumerated() {
                            if !self.doms.is_reachable(pred_bi) {
                                continue;
                            }
                            pred_blk.term.for_each_target(|t| {
                                if t.block == pbi {
                                    if let Some(&arg) = t.args.get(pos) {
                                        if arg != val {
                                            incoming.push(arg);
                                        }
                                    }
                                }
                            });
                        }
                        !incoming.is_empty()
                            && incoming
                                .into_iter()
                                .all(|arg| self.check(arg, depth - 1, visiting))
                    }
                    _ => false,
                }
            };
            visiting.remove(&val);
            ok
        }
    }

    let pctx = PrimPropCtx {
        func,
        interns,
        heap,
        committed_rcfree,
        du: build_defs_and_uses(func),
        doms: Dominators::of(func),
        in_loop: super::common::blocks_in_loops(func),
    };
    let types = &interns.types;
    let mut saw_ret = false;
    let mut visiting = BTreeSet::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !pctx.doms.is_reachable(bi) {
            continue;
        }
        if let RTerm::Return(Some(rv)) = blk.term {
            saw_ret = true;
            if types.is_zst(func.values[rv].ty) {
                return false;
            }
            if !pctx.check(rv, 8, &mut visiting) {
                return false;
            }
        }
    }
    saw_ret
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
        if !eq_class_of_with_rcfree(interns, heap, &facts.committed_rcfree, leaf_ty).is_comparable()
        {
            return None;
        }
    }
    Some((box_handle, struct_ty, field_vec))
}

struct SharedDepEntry {
    dep_val: ValueId,
    dep_ty: TypeId,
    slot: u32,
    needs_invalidation: bool,
}

#[derive(Default)]
struct SharedDepPlan {
    entries: Vec<SharedDepEntry>,
    scope_dep_to_shared: BTreeMap<(usize, ValueId), usize>,
    before_scope: BTreeMap<usize, Vec<usize>>,
    after_scope: BTreeMap<usize, Vec<usize>>,
    any_needs_invalidation: bool,
}

impl SharedDepPlan {
    fn shared_id_for(&self, scope_idx: usize, dep: &ScopeDep) -> Option<usize> {
        let ScopeDep::Value(v) = dep else {
            return None;
        };
        self.scope_dep_to_shared.get(&(scope_idx, *v)).copied()
    }

    fn private_dep_count(&self, scope_idx: usize, scope: &PlannedScope) -> usize {
        scope
            .deps
            .iter()
            .filter(|d| self.shared_id_for(scope_idx, d).is_none())
            .count()
    }

    fn total_slots(&self, scopes: &[PlannedScope]) -> usize {
        let scope_slots: usize = scopes
            .iter()
            .enumerate()
            .map(|(si, s)| self.private_dep_count(si, s) + 1)
            .sum();
        self.entries.len() + scope_slots
    }
}

/// Returns `true` if any operation in scopes `chain[1..]` (or on any block between
/// `scopes[chain[0]].anchor_block` and `scopes[*chain.last()].anchor_block`) may throw or unwind,
/// requiring the shared slot to be invalidated with `sentinel` on miss before `chain[0]` stores.
fn shared_span_may_throw(
    func: &Func,
    interns: &Interns,
    element_ctors: &BTreeMap<JsName, ElementCtorHelper>,
    scopes: &[PlannedScope],
    chain: &[usize],
) -> bool {
    let op_may_throw = |op: &Op| -> bool {
        match &op.kind {
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Cast { .. }
            | OpKind::Unary { .. }
            | OpKind::Binary { .. }
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => false,
            OpKind::Call { semantic, .. } => {
                if let Some(intr) = call_host_intrinsic(op, interns) {
                    return !matches!(
                        intr,
                        HostIntrinsic::Undefined
                            | HostIntrinsic::Null
                            | HostIntrinsic::IsUndefined
                            | HostIntrinsic::IsNull
                            | HostIntrinsic::Truthy
                            | HostIntrinsic::StrictEq
                            | HostIntrinsic::Erase
                            | HostIntrinsic::Read
                            | HostIntrinsic::ObjLit
                            | HostIntrinsic::ArrLit
                            | HostIntrinsic::PropGet
                            | HostIntrinsic::PropSet
                            | HostIntrinsic::SlotGet
                            | HostIntrinsic::SlotSet
                            | HostIntrinsic::RawToJs
                            | HostIntrinsic::RawFromJs
                            | HostIntrinsic::OpaqueToJs
                            | HostIntrinsic::OpaqueFromJs
                            | HostIntrinsic::Init
                            | HostIntrinsic::Once
                            | HostIntrinsic::BoxNew
                            | HostIntrinsic::Callback0
                            | HostIntrinsic::Callback1
                            | HostIntrinsic::Callback2
                            | HostIntrinsic::Callback3
                            | HostIntrinsic::Callback4
                    );
                }
                if is_jsx_element_creation_call(op, interns)
                    || is_react_element_ctor_call(op, interns, element_ctors)
                {
                    return false;
                }
                if let CallSemantic::Standard(std_op) = semantic {
                    return !super::purity::is_trivial_std_accessor(*std_op);
                }
                true
            }
            _ => true,
        }
    };

    for &si in chain.iter().skip(1) {
        let s = &scopes[si];
        if s.anchor_is_invoke {
            return true;
        }
        for &(sb, so) in &s.slice_ops {
            if so == func.blocks[sb].plain_ops.len() {
                return true;
            }
            if func.blocks[sb].op(so).is_none_or(op_may_throw) {
                return true;
            }
        }
    }

    let first = &scopes[chain[0]];
    let last = &scopes[*chain.last().expect("chain non-empty")];
    if first.anchor_block == last.anchor_block {
        let start = (first.anchor_oi + 1).min(func.blocks[first.anchor_block].plain_ops.len());
        let end = last
            .anchor_oi
            .min(func.blocks[first.anchor_block].plain_ops.len());
        if start < end
            && func.blocks[first.anchor_block].plain_ops[start..end]
                .iter()
                .any(op_may_throw)
        {
            return true;
        }
        return false;
    }

    // Cross-block span: walk all blocks reachable from `first.anchor_block` up to
    // `last.anchor_block` and fail closed on any throwing terminator or op.
    let mut visited = BTreeSet::from([first.anchor_block]);
    let mut stack = vec![first.anchor_block];
    while let Some(bi) = stack.pop() {
        let blk = &func.blocks[bi];
        if bi != last.anchor_block {
            if matches!(
                blk.term,
                RTerm::Invoke { .. } | RTerm::Throw(_) | RTerm::Unreachable
            ) {
                return true;
            }
            let start = if bi == first.anchor_block {
                (first.anchor_oi + 1).min(blk.plain_ops.len())
            } else {
                0
            };
            for op in &blk.plain_ops[start..] {
                if op_may_throw(op) {
                    return true;
                }
            }
            blk.term.for_each_target(|t| {
                if visited.insert(t.block) {
                    stack.push(t.block);
                }
            });
        } else {
            let end = last.anchor_oi.min(blk.plain_ops.len());
            for op in &blk.plain_ops[..end] {
                if op_may_throw(op) {
                    return true;
                }
            }
        }
    }
    false
}

/// Plans deduplicated shared cache slots for O(1) sentinel-free `ScopeDep::Value(v)` dependencies
/// reused across `>= 2` unconditional scopes on a dominating/post-dominating execution chain.
fn plan_shared_deps(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    rcfree: &BTreeSet<TypeId>,
    element_ctors: &BTreeMap<JsName, ElementCtorHelper>,
    scopes: &[PlannedScope],
) -> SharedDepPlan {
    if scopes.len() < 2 {
        return SharedDepPlan::default();
    }
    let doms = Dominators::of(func);
    let rpo = rpo_blocks(func);
    let mut rpo_rank: IndexVec<RBlockId, usize> =
        IndexVec::from_elem(usize::MAX, func.blocks.len());
    for (rank, &bi) in rpo.iter().enumerate() {
        rpo_rank[bi] = rank;
    }
    let mut moved_vals: BTreeSet<ValueId> = BTreeSet::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in blk.all_ops() {
            if let OpKind::Move(src) = op.kind {
                moved_vals.insert(src);
            }
        }
    }

    let mut exec_order: Vec<usize> = (0..scopes.len()).collect();
    exec_order.sort_by_key(|&si| {
        let s = &scopes[si];
        (rpo_rank[s.anchor_block], s.anchor_is_invoke, s.anchor_oi)
    });

    let mut users_by_val: BTreeMap<ValueId, Vec<usize>> = BTreeMap::new();
    for &si in &exec_order {
        for dep in &scopes[si].deps {
            if let ScopeDep::Value(v) = *dep {
                let ty = func.values[v].ty;
                if !moved_vals.contains(&v)
                    && !interns.types.is_zst(ty)
                    && super::eq_synth::dep_ty_skips_sentinel(interns, heap, rcfree, ty)
                {
                    users_by_val.entry(v).or_default().push(si);
                }
            }
        }
    }

    let mut plan = SharedDepPlan::default();
    for (v, users) in users_by_val {
        if users.len() < 2 {
            continue;
        }
        // Select the earliest unconditional dominating + post-dominating chain of >= 2 users.
        let mut chosen: Option<Vec<usize>> = None;
        for start_pos in 0..users.len() {
            let s0 = users[start_pos];
            let b0 = scopes[s0].anchor_block;
            let mut chain = vec![s0];
            let mut prev_b = b0;
            for &su in &users[start_pos + 1..] {
                let bu = scopes[su].anchor_block;
                if doms.dominates(prev_b, bu) && post_dominates_returns(func, b0, bu) {
                    chain.push(su);
                    prev_b = bu;
                }
            }
            if chain.len() >= 2 {
                chosen = Some(chain);
                break;
            }
        }
        let Some(chain) = chosen else { continue };
        let Ok(slot) = u32::try_from(plan.entries.len()) else {
            break;
        };
        let needs_invalidation =
            shared_span_may_throw(func, interns, element_ctors, scopes, &chain);
        let eid = plan.entries.len();
        let first_scope = chain[0];
        let last_scope = *chain.last().expect("chain len >= 2");
        plan.entries.push(SharedDepEntry {
            dep_val: v,
            dep_ty: func.values[v].ty,
            slot,
            needs_invalidation,
        });
        if needs_invalidation {
            plan.any_needs_invalidation = true;
        }
        plan.before_scope.entry(first_scope).or_default().push(eid);
        plan.after_scope.entry(last_scope).or_default().push(eid);
        for si in chain {
            plan.scope_dep_to_shared.insert((si, v), eid);
        }
    }
    plan
}

struct UpgradedAnchor {
    cache_arr: ValueId,
    sentinel_val: Option<ValueId>,
    anchor_shift_after: usize,
}

fn upgrade_c0_anchor_and_sentinel(
    candidate: &mut Func,
    env: ScopeApplyEnv<'_>,
    anchor: ScopeAnchor,
    scopes: &[PlannedScope],
    shared_plan: &SharedDepPlan,
    total_u32: u32,
) -> Option<UpgradedAnchor> {
    let ScopeApplyEnv {
        interns,
        heap,
        rcfree,
        ids,
    } = env;
    let types = &interns.types;
    let needs_sentinel = shared_plan.any_needs_invalidation
        || scopes.iter().any(|s| {
            s.deps.is_empty()
                || s.retain_if_equal
                || s.deps.iter().any(|d| match d {
                    ScopeDep::BoxRefFields { .. } => true,
                    ScopeDep::RetainedValue(_) => false,
                    ScopeDep::Value(v) => !super::eq_synth::dep_ty_skips_sentinel(
                        interns,
                        heap,
                        rcfree,
                        candidate.values[*v].ty,
                    ),
                    ScopeDep::CellLoad(c) => !super::eq_synth::dep_ty_skips_sentinel(
                        interns,
                        heap,
                        rcfree,
                        candidate.cells[*c].ty,
                    ),
                })
        });

    match anchor {
        ScopeAnchor::SyntheticHookEntry | ScopeAnchor::SyntheticHooklessEntry => {
            let anchor_origin = candidate.blocks[RBlockId(0)]
                .plain_ops
                .first()
                .map_or(OriginId(0), |op| op.origin);
            let n_val = candidate.push_value(ids.base.u32_ty, Carrier::Baseline, anchor_origin);
            let cache_arr =
                candidate.push_value(ids.base.js_val_ty, Carrier::Baseline, anchor_origin);
            let mut prepend = Vec::with_capacity(if needs_sentinel { 4 } else { 2 });
            prepend.push(Op {
                result: Some(n_val),
                origin: anchor_origin,
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(total_u32),
                    width: mires_object::jir::types::IntWidth::W32,
                }),
            });
            prepend.push(Op {
                result: Some(cache_arr),
                origin: anchor_origin,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: crate::jir::semantic::ItemId {
                            definition: super::common::synthetic_def(1),
                            instantiation: 0,
                        },
                        link_name: ids.base.s_memo_synth,
                    },
                    args: vec![n_val],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Host(crate::jir::semantic::HostPayload::Extern(
                        ids.base.c_extern_bytes,
                    )),
                },
            });
            let mut sentinel_val: Option<ValueId> = None;
            if needs_sentinel {
                let (s, [k_op, sym_op]) = make_sentinel_ops(candidate, ids, anchor_origin);
                prepend.push(k_op);
                prepend.push(sym_op);
                sentinel_val = Some(s);
            }
            let anchor_shift_after = prepend.len();
            let old_entry = std::mem::take(&mut candidate.blocks[RBlockId(0)].plain_ops);
            candidate.blocks[RBlockId(0)].plain_ops =
                prepend.into_iter().chain(old_entry).collect();
            Some(UpgradedAnchor {
                cache_arr,
                sentinel_val,
                anchor_shift_after,
            })
        }
        ScopeAnchor::C0(anchor) => {
            let anchor_origin = candidate.blocks[anchor.block].plain_ops[anchor.op_idx].origin;
            let n_val = candidate.push_value(ids.base.u32_ty, Carrier::Baseline, anchor_origin);
            let cache_arr = match candidate.blocks[anchor.block].plain_ops[anchor.op_idx].result {
                Some(r) if is_host_handle_like(types, candidate.values[r].ty) => r,
                _ => {
                    let fresh =
                        candidate.push_value(ids.base.js_val_ty, Carrier::Baseline, anchor_origin);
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
                        let (s, [k_op, sym_op]) = make_sentinel_ops(candidate, ids, anchor_origin);
                        new_anchor_ops.push(k_op);
                        new_anchor_ops.push(sym_op);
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
    }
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
    anchor: ScopeAnchor,
    anchor_shift_after: usize,
    scopes: &[PlannedScope],
    shared_plan: &SharedDepPlan,
) -> Option<ExtractedScopes> {
    let mut base_slots: Vec<u32> = Vec::with_capacity(scopes.len());
    let mut next_slot = u32::try_from(shared_plan.entries.len()).ok()?;
    for (si, scope) in scopes.iter().enumerate() {
        base_slots.push(next_slot);
        let priv_cnt = shared_plan.private_dep_count(si, scope);
        next_slot = next_slot.checked_add((priv_cnt + 1) as u32)?;
    }

    let anchor_block = anchor.block();
    let shift_of = |bi: RBlockId, raw_oi: usize| -> usize {
        if bi != anchor_block {
            return 0;
        }
        match anchor {
            ScopeAnchor::C0(a) if raw_oi < a.op_idx => 0,
            _ => anchor_shift_after,
        }
    };

    // Map every moved plain op `(orig_block, shifted_plain_oi)` -> `(scope_idx, position_in_scope)`,
    // every moved non-anchor invoke `orig_block` -> `(scope_idx, position_in_scope)`, and every
    // erased effectively-noop `Drop` on absorbed format temporaries.
    let mut op_to_scope: BTreeMap<(RBlockId, usize), (usize, usize)> = BTreeMap::new();
    let mut erased_plain_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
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
                let shifted_oi = raw_oi + shift_of(b, raw_oi);
                op_to_scope.insert((b, shifted_oi), (si, pos));
                blocks_with_removed_ops.insert(b);
            }
        }
        for &(db, raw_doi) in &scope.noop_drops_to_erase {
            if raw_doi < orig_plain_len[db] {
                let shifted_doi = raw_doi + shift_of(db, raw_doi);
                erased_plain_ops.insert((db, shifted_doi));
                blocks_with_removed_ops.insert(db);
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
            } else if !erased_plain_ops.contains(&(orig_bi, oi)) {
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

#[derive(Clone, Copy)]
struct ScopeApplyEnv<'a> {
    interns: &'a Interns,
    heap: &'a HeapPlan,
    rcfree: &'a BTreeSet<TypeId>,
    ids: &'a SynthIds,
}

/// Applies all planned scopes transactionally to `candidate`, upgrading `c(0)` -> `c(total_slots)`
/// and hoisting a module-cached `Symbol.for("react.memo_cache_sentinel")` lookup right after
/// `c(total_slots)` when needed.
fn apply_planned_scopes(
    candidate: &mut Func,
    env: ScopeApplyEnv<'_>,
    anchor: ScopeAnchor,
    scopes: &[PlannedScope],
    shared_plan: &SharedDepPlan,
    total_slots: usize,
) -> Option<()> {
    let ScopeApplyEnv {
        interns,
        heap,
        rcfree,
        ids,
    } = env;
    let total_u32 = u32::try_from(total_slots).ok()?;
    let orig_plain_len: IndexVec<RBlockId, usize> =
        candidate.blocks.iter().map(|b| b.plain_ops.len()).collect();
    let rpo = rpo_blocks(candidate);
    let mut rpo_rank: IndexVec<RBlockId, usize> =
        IndexVec::from_elem(usize::MAX, candidate.blocks.len());
    for (rank, &bi) in rpo.iter().enumerate() {
        rpo_rank[bi] = rank;
    }

    let upgraded =
        upgrade_c0_anchor_and_sentinel(candidate, env, anchor, scopes, shared_plan, total_u32)?;
    let anchor_block = anchor.block();
    let mut extracted = extract_scope_ops(
        candidate,
        &orig_plain_len,
        anchor,
        upgraded.anchor_shift_after,
        scopes,
        shared_plan,
    )?;

    let mut emitter = ScopeCfgEmitter {
        func: candidate,
        interns,
        heap,
        rcfree,
        ids,
        cache_arr: upgraded.cache_arr,
        sentinel_opt: upgraded.sentinel_val,
    };
    let mut val_subst: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut shared_eq_vals: Vec<Option<ValueId>> = vec![None; shared_plan.entries.len()];

    // Iterate blocks in RPO order so shared-dep check blocks (`first_scope`) are always emitted
    // strictly before all later scopes reusing their `dep_eq: bool` result.
    let mut ordered_blocks: Vec<RBlockId> =
        extracted.blocks_with_removed_ops.iter().copied().collect();
    ordered_blocks.sort_by_key(|&bi| (rpo_rank[bi], bi));

    for orig_bi in ordered_blocks {
        let kept = extracted
            .kept_block_ops
            .remove(&orig_bi)
            .unwrap_or_default();
        let Some(mut anchor_list) = extracted.block_anchor_scopes.remove(&orig_bi) else {
            // Only had plain/invoke ops moved out to a downstream block — restore remaining ops.
            emitter.func.blocks[orig_bi].plain_ops = kept.into_iter().map(|(_, op)| op).collect();
            continue;
        };

        let shift = if orig_bi == anchor_block {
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
            if let Some(eids) = shared_plan.before_scope.get(&si) {
                for &eid in eids {
                    let (eq_val, next_bb) =
                        emitter.emit_shared_dep_check(cur_bb, &shared_plan.entries[eid], origin)?;
                    shared_eq_vals[eid] = Some(eq_val);
                    cur_bb = next_bb;
                }
            }
            let next_bb = emitter.emit_scope_cfg(
                ScopeEmitTarget {
                    cur_bb,
                    base_slot: extracted.base_slots[si],
                    scope_idx: si,
                    join_goto: None,
                    origin,
                },
                scope,
                shared_plan,
                &shared_eq_vals,
                memo_ops,
            )?;
            let join_param = emitter.func.blocks[next_bb].params[0];
            val_subst.insert(scope.out_val, join_param);
            cur_bb = next_bb;
            if let Some(eids) = shared_plan.after_scope.get(&si) {
                for &eid in eids {
                    let eq_val = shared_eq_vals[eid]?;
                    cur_bb = emitter.emit_shared_dep_store(
                        cur_bb,
                        &shared_plan.entries[eid],
                        eq_val,
                        origin,
                    );
                }
            }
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
            if let Some(eids) = shared_plan.before_scope.get(&si) {
                for &eid in eids {
                    let (eq_val, next_bb) =
                        emitter.emit_shared_dep_check(cur_bb, &shared_plan.entries[eid], origin)?;
                    shared_eq_vals[eid] = Some(eq_val);
                    cur_bb = next_bb;
                }
            }
            let join_bb = emitter.emit_scope_cfg(
                ScopeEmitTarget {
                    cur_bb,
                    base_slot: extracted.base_slots[si],
                    scope_idx: si,
                    join_goto: None,
                    origin,
                },
                scope,
                shared_plan,
                &shared_eq_vals,
                memo_ops,
            )?;
            let join_param = emitter.func.blocks[join_bb].params[0];
            val_subst.insert(scope.out_val, join_param);
            cur_bb = join_bb;
            if let Some(eids) = shared_plan.after_scope.get(&si) {
                for &eid in eids {
                    let eq_val = shared_eq_vals[eid]?;
                    cur_bb = emitter.emit_shared_dep_store(
                        cur_bb,
                        &shared_plan.entries[eid],
                        eq_val,
                        origin,
                    );
                }
            }
            emitter.func.blocks[cur_bb].term = RTerm::Goto(orig_normal);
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
    SharedBool(ValueId),
}

struct ScopeEmitTarget {
    cur_bb: RBlockId,
    base_slot: u32,
    scope_idx: usize,
    join_goto: Option<BlockTarget>,
    origin: OriginId,
}

struct ScopeCfgEmitter<'a> {
    func: &'a mut Func,
    interns: &'a Interns,
    heap: &'a HeapPlan,
    rcfree: &'a BTreeSet<TypeId>,
    ids: &'a SynthIds,
    cache_arr: ValueId,
    sentinel_opt: Option<ValueId>,
}

impl ScopeCfgEmitter<'_> {
    fn emit_shared_dep_check(
        &mut self,
        cur_bb: RBlockId,
        entry: &SharedDepEntry,
        origin: OriginId,
    ) -> Option<(ValueId, RBlockId)> {
        let eq_bb = push_empty_block(self.func);
        let ne_bb = push_empty_block(self.func);
        let cont_bb = push_empty_block(self.func);
        let dep_eq = self
            .func
            .push_value(self.ids.base.bool_ty, Carrier::Baseline, origin);
        self.func.blocks[cont_bb].params.push(dep_eq);

        let mut eq_ctx = EqSynthCtx {
            func: self.func,
            interns: self.interns,
            heap: self.heap,
            rcfree: self.rcfree,
            ids: self.ids,
            origin,
        };
        if !emit_dep_check_from_slot(
            &mut eq_ctx,
            cur_bb,
            CacheSlot {
                arr: self.cache_arr,
                slot: entry.slot,
            },
            self.sentinel_opt,
            (entry.dep_val, entry.dep_ty),
            EqTargets {
                on_eq: eq_bb,
                on_ne: ne_bb,
            },
        ) {
            return None;
        }

        let t_val = emit_const_bool(self.func, eq_bb, self.ids, true, origin);
        self.func.blocks[eq_bb].term = RTerm::Goto(BlockTarget {
            block: cont_bb,
            args: vec![t_val],
        });

        if entry.needs_invalidation {
            let sentinel = self.sentinel_opt?;
            emit_slot_set(
                self.func,
                ne_bb,
                self.ids,
                self.cache_arr,
                entry.slot,
                sentinel,
                origin,
            );
        }
        let f_val = emit_const_bool(self.func, ne_bb, self.ids, false, origin);
        self.func.blocks[ne_bb].term = RTerm::Goto(BlockTarget {
            block: cont_bb,
            args: vec![f_val],
        });

        Some((dep_eq, cont_bb))
    }

    fn emit_shared_dep_store(
        &mut self,
        cur_bb: RBlockId,
        entry: &SharedDepEntry,
        dep_eq: ValueId,
        origin: OriginId,
    ) -> RBlockId {
        let store_bb = push_empty_block(self.func);
        let after_bb = push_empty_block(self.func);
        emit_branch_bool(self.func, cur_bb, self.ids, dep_eq, after_bb, store_bb);
        let stored_val =
            if super::eq_synth::is_direct_strict_eq_slot_ty(&self.interns.types, entry.dep_ty) {
                entry.dep_val
            } else {
                emit_raw_to_js(self.func, store_bb, self.ids, entry.dep_val, origin)
            };
        emit_slot_set(
            self.func,
            store_bb,
            self.ids,
            self.cache_arr,
            entry.slot,
            stored_val,
            origin,
        );
        self.func.blocks[store_bb].term = RTerm::Goto(BlockTarget::bare(after_bb));
        after_bb
    }

    fn emit_scope_cfg(
        &mut self,
        target: ScopeEmitTarget,
        scope: &PlannedScope,
        shared_plan: &SharedDepPlan,
        shared_eq_vals: &[Option<ValueId>],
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
            target.scope_idx,
            scope,
            shared_plan,
            shared_eq_vals,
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

    #[expect(
        clippy::too_many_arguments,
        reason = "internal scope CFG emission helper forwarding shared-dep context"
    )]
    fn materialize_deps_and_checks(
        &mut self,
        cur_bb: RBlockId,
        base_slot: u32,
        scope_idx: usize,
        scope: &PlannedScope,
        shared_plan: &SharedDepPlan,
        shared_eq_vals: &[Option<ValueId>],
        (hit_bb, miss_bb): (RBlockId, RBlockId),
        origin: OriginId,
    ) -> Option<(Vec<ResolvedDep>, u32)> {
        let mut resolved_deps = Vec::with_capacity(scope.deps.len());
        let mut private_dep_count = 0u32;
        for dep in &scope.deps {
            if let Some(eid) = shared_plan.shared_id_for(scope_idx, dep) {
                resolved_deps.push(ResolvedDep::SharedBool(shared_eq_vals[eid]?));
                continue;
            }
            private_dep_count += 1;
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

        let val_slot = base_slot + private_dep_count;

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
            let mut priv_idx = 0u32;
            for (j, rdep) in resolved_deps.iter().enumerate() {
                let next_ok = if j + 1 < resolved_deps.len() {
                    push_empty_block(self.func)
                } else {
                    hit_bb
                };
                if let ResolvedDep::SharedBool(dep_eq) = rdep {
                    emit_branch_bool(self.func, chk_bb, self.ids, *dep_eq, next_ok, miss_bb);
                    chk_bb = next_ok;
                    continue;
                }
                let cache_slot = CacheSlot {
                    arr: self.cache_arr,
                    slot: base_slot + priv_idx,
                };
                priv_idx += 1;
                let targets = EqTargets {
                    on_eq: next_ok,
                    on_ne: miss_bb,
                };
                let mut eq_ctx = EqSynthCtx {
                    func: self.func,
                    interns: self.interns,
                    heap: self.heap,
                    rcfree: self.rcfree,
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
                    ResolvedDep::SharedBool(_) => unreachable!(),
                };
                if !ok {
                    return None;
                }
                chk_bb = next_ok;
            }
        }

        Some((resolved_deps, val_slot))
    }

    /// Saves/packs every private dependency value at the TOP of `miss_bb` BEFORE `memo_ops` runs,
    /// so if `memo_ops` executes `OpKind::Move(dv)` on any dep, `store_bb` still writes the saved
    /// copy / `RawToJs` handle without triggering `UseAfterMove`.
    fn save_deps_in_miss_bb(
        &mut self,
        miss_bb: RBlockId,
        resolved_deps: &[ResolvedDep],
        origin: OriginId,
    ) -> Vec<ValueId> {
        let mut saved_deps: Vec<ValueId> = Vec::with_capacity(resolved_deps.len());
        for rdep in resolved_deps {
            let stored_dep = match rdep {
                ResolvedDep::SharedBool(_) => continue,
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
                rcfree: self.rcfree,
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
