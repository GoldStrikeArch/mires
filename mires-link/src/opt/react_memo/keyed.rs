//! Whole-program SSA keyed-list discovery and per-key `Map` cache lowering.
//!
//! Runs after `scopes::memoize_c0_components_keeping_empty` and
//! `callbacks::stabilize_event_only_callbacks` on `PreAbi` JIR-R:
//! 1. Discovers keyed React element wrappers (`PropSet(el, "key", k)` or keyed `ObjLit`) and
//!    keyed element creation sites across all loop forms (`for`, imperative `push`,
//!    `Vec::from_iter`, `map().collect()`, `filter().map()`, `enumerate().map()`, inline host
//!    elements, plain helper functions, children-carrying components, and extern components).
//! 2. Uses a single module-scoped active-frame cell (`HostIntrinsic::Init(Array)` ->
//!    `const $mires_init_<hash> = Array();`, slot 0 = `[prev_map, next_map]`, slot 1 = child
//!    persistent slot box for nested keyed lists) so `c(N)` components push/pop per-list `Map`
//!    caches cleanly across `HostIntrinsic::BoxRef`, stdlib iterators, and helper functions
//!    without changing any Rust ABI signature or touching `lower/`.
//! 3. At each keyed element site, slices pure per-item allocations/clones/children into `miss_bb`,
//!    peels `&T` references and pure `Switch` diamonds (`if selected { "sel" } else { "" }`) to
//!    exact comparable dependencies (zero clones on hit, zero leakage of loop-invariant state like
//!    `selected` IDs), and synthesizes `Map.get` + structural dep equality + `Map.set` in JIR-R.
//! 4. Supports nested keyed lists (`ListNested` -> `Group`): outer per-key entries carry a
//!    persistent child slot box handed via `$kc[1]`, and child list components retain their
//!    previous `Vec<Element>` + outer `Element` whenever all inner rows hit in identical order.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, ConstTree, DropGlue, HostPayload, TypeId,
};
use mires_object::jir::types::{AdtKind, TypeKind};

use crate::analysis::heap::HeapPlan;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::OriginId;
use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Dominators, Func, Op, OpKind, PreAbi, RBlockId, RCallee, RTerm,
    Root, ValueId, VerifiedFunc,
};
use crate::lower::js::host::ItemIndex;
use crate::opt::cfg::Cfg;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};
use crate::opt::tx::{try_rewrite_func, TxOutcome};
use crate::opt::witness;

use super::analysis::{eq_class_of, match_react_element_objlit, EqClass, ProgramReactFacts};
use super::callbacks::static_str_of;
use super::common::{
    blocks_in_loops, build_defs_and_uses, const_u32_val, is_direct_react_hook_call,
    is_host_handle_like, is_jsx_element_creation_call, is_mut_ref_or_mut_ptr,
    resolve_closure_fn_name, single_non_zst_field, DefsAndUses,
};
use super::eq_synth::{
    emit_arr_lit, emit_branch_bool, emit_is_undefined, emit_js_array_strict_eq,
    emit_keyed_stack_cell, emit_map_get, emit_map_new, emit_map_set, emit_raw_from_js,
    emit_raw_to_js, emit_read_typed, emit_slot_get, emit_slot_set, emit_strict_eq,
    emit_structural_eq, emit_undefined, ensure_synth_interns, is_direct_strict_eq_slot_ty,
    make_sentinel_ops, push_empty_block, SynthIds,
};
use super::read_only::is_effectively_noop_drop;

const MAX_KEYED_DEPS: usize = 28;
const MAX_TOTAL_SLOTS: usize = 4096;

#[derive(Clone, Debug)]
struct KeyedWrapperInfo {
    key_param_idx: usize,
    calls_nested_list: bool,
}

#[derive(Clone, Debug)]
enum KeyedSiteKind {
    DirectObjLit,
    JsxRuntime,
    WrapperCall(JsName),
    InlinePropSet { el_val: ValueId },
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum KeyedDep {
    /// Direct SSA value dependency.
    Val(ValueId, TypeId),
    /// Load of a dominating stack cell with a comparable type.
    CellLoad(CellId, TypeId),
    /// Dereference of a dominating `&T` / `*const T` pointer to a comparable `T` (for
    /// `NativeString`, projects `.s` directly so cache hits never clone and stored keys are
    /// immutable JS strings).
    RefDeref(ValueId, TypeId),
}

struct RawKeyedSite {
    block: RBlockId,
    op_idx: usize,
    is_invoke: bool,
    kind: KeyedSiteKind,
    out_val: ValueId,
    out_ty: TypeId,
    key_val: ValueId,
}

struct PlannedKeyedSite {
    anchor_block: RBlockId,
    anchor_oi: usize,
    anchor_is_invoke: bool,
    kind: KeyedSiteKind,
    out_val: ValueId,
    out_ty: TypeId,
    key_val: ValueId,
    slice_ops: Vec<(RBlockId, usize)>,
    noop_drops_to_erase: Vec<(RBlockId, usize)>,
    deps: Vec<KeyedDep>,
    has_nested_list: bool,
}

enum ExtractedOp {
    Plain(Op),
    Invoke {
        op: Box<crate::jir::repr::InvokeOp>,
        unwind: BlockTarget,
    },
}

enum ListOwnerSite {
    /// A single call (`BoxRef` or direct `Ordinary` call like `Vec::from_iter`) reaching a keyed
    /// site.
    CalleeCall {
        block: RBlockId,
        op_idx: usize,
        is_invoke: bool,
    },
    /// A natural loop directly inside a `c(N)` component (`for` in `rsx!`, imperative `Vec::push`).
    InlineLoop {
        header: RBlockId,
        loop_blocks: BTreeSet<RBlockId>,
        accum: Option<(ValueId, TypeId, AccumKind)>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AccumKind {
    JsArray,
    NativeVecElement,
}

#[derive(Clone, Copy, Debug)]
enum NestedVecSrc {
    Value(ValueId),
    Cell(CellId),
    RefDeref(ValueId),
}

struct NestedListPlan {
    list_call_block: RBlockId,
    list_call_oi: usize,
    list_call_is_invoke: bool,
    vec_src: NestedVecSrc,
    vec_ty: TypeId,
    extra_deps: Vec<(ValueId, TypeId)>,
}

struct CacheAllocLoc {
    block: RBlockId,
    op_idx: usize,
    cache_arr: ValueId,
    current_n: u32,
}

/// Runs whole-program SSA keyed-list discovery and per-key `Map` cache lowering across all
/// `facts.c0_anchors` components and their reachable pure list callees.
#[expect(
    clippy::too_many_lines,
    reason = "coordinates whole-program keyed wrapper discovery, nested list planning, site instrumentation, and owner wrapping"
)]
pub(super) fn memoize_keyed_lists(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
) -> BTreeSet<JsName> {
    if facts.c0_anchors.is_empty() {
        return BTreeSet::new();
    }

    let mut touched = BTreeSet::new();

    // 1. Discover keyed element wrapper functions (`__mires_render_keyed`, `direct_element`, etc.).
    let mut keyed_wrappers = discover_keyed_wrappers(table, funcs, live, heap, facts);

    // 2. Discover candidate functions containing raw keyed sites (excluding wrappers themselves).
    //    First clean dead unreachable unwind blocks & trivial params on non-c0 callees that
    //    have potential keyed sites so slicing sees exact `ValueId`s without dead unwind uses.
    let mut raw_site_fns: BTreeSet<JsName> = BTreeSet::new();
    for fn_name in live {
        if keyed_wrappers.contains_key(fn_name) {
            continue;
        }
        let is_c0 = facts.c0_anchors.contains_key(fn_name);
        if !is_c0 && facts.calls_react_hook.contains(fn_name) {
            continue;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(fn_name),
            table.get(fn_name).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let sites = discover_raw_keyed_sites(func, interns, &keyed_wrappers, is_c0);
        if !sites.is_empty() {
            raw_site_fns.insert(fn_name.clone());
        }
    }

    if raw_site_fns.is_empty() {
        return touched;
    }

    // Commit dead-unwind & trivial-param cleanup on non-c0 keyed site callees before planning.
    for fn_name in &raw_site_fns {
        if facts.c0_anchors.contains_key(fn_name) {
            continue;
        }
        let Some(interns) = table.get(fn_name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let Some(Ok(func_mut)) = funcs.get_mut(fn_name) else {
            continue;
        };
        let outcome = try_rewrite_func(
            func_mut,
            &interns.types,
            |candidate| super::scopes::cleanup_c0_cfg_and_params(candidate).then_some(()),
            |verified, _| witness::check_all(&[], verified, &interns.types).is_ok(),
        );
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            *func_mut = updated;
            touched.insert(fn_name.clone());
        }
    }

    // 3. Propagate `reaches_keyed_site` bottom-up through non-c0 pure callees (direct calls &
    //    `BoxRef` closures).
    let reaches_keyed_site =
        propagate_reaches_keyed_site(table, funcs, live, items, facts, &raw_site_fns);

    // 4. Discover nested list components (flattened pure components like `Group` that have no
    //    `c(N)` cache, return an `Element`, and invoke a callee in `reaches_keyed_site` to
    //    populate a `Vec<Element>`).
    let nested_plans = discover_nested_list_components(
        table,
        funcs,
        live,
        items,
        heap,
        facts,
        &keyed_wrappers,
        &reaches_keyed_site,
    );

    // Mark any keyed wrapper (or callee reached by an inlined `PropSet` site) that transitively
    // invokes a nested list component.
    let mut calls_nested: BTreeSet<JsName> = nested_plans.keys().cloned().collect();
    if !nested_plans.is_empty() {
        loop {
            let mut changed = false;
            for fn_name in live {
                if calls_nested.contains(fn_name) || facts.c0_anchors.contains_key(fn_name) {
                    continue;
                }
                let (Some(Ok(func)), Some(interns)) = (
                    funcs.get(fn_name),
                    table.get(fn_name).and_then(|it| it.jir.interns()),
                ) else {
                    continue;
                };
                if func_calls_any(func, interns, items, &calls_nested) {
                    calls_nested.insert(fn_name.clone());
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for (wname, winfo) in &mut keyed_wrappers {
            if calls_nested.contains(wname) {
                winfo.calls_nested_list = true;
            }
        }
    }

    // 5. Find which `c(N)` components actually own a list (callee call into `reaches_keyed_site`
    //    or in-component loop with a keyed site), and collect the set of non-c0 keyed site
    //    functions reachable from those `c(N)` components so we only instrument live React lists.
    let mut active_site_fns: BTreeSet<JsName> = BTreeSet::new();
    let mut comp_has_inline_loop: BTreeSet<JsName> = BTreeSet::new();
    let mut comp_owner_plans: BTreeMap<JsName, Vec<ListOwnerSite>> = BTreeMap::new();

    for comp_name in facts.c0_anchors.keys() {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(comp_name),
            table.get(comp_name).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        if find_cache_alloc_in_func(func, interns).is_none() {
            continue;
        }
        let owners = discover_component_list_owners(
            func,
            interns,
            items,
            heap,
            &keyed_wrappers,
            &reaches_keyed_site,
        );
        if owners.is_empty() {
            continue;
        }
        if owners
            .iter()
            .any(|o| matches!(o, ListOwnerSite::InlineLoop { .. }))
        {
            comp_has_inline_loop.insert(comp_name.clone());
        }
        comp_owner_plans.insert(comp_name.clone(), owners);
    }

    // Collect every non-c0 keyed site function directly owned by a `c(N)` component's `$kc[0]`
    // frame or a `NestedListPlan`'s freshly pushed `$kc[0]` frame. Stop traversal once hitting a
    // non-c0 function in `raw_site_fns` so deeper inner lists (e.g. `SheetRow` -> `<td>` or
    // `Line` -> `<span>` when not a `NestedListPlan`) never collide with the outer list's `$kc[0]`.
    {
        let mut work: Vec<JsName> = comp_owner_plans.keys().cloned().collect();
        let mut seen: BTreeSet<JsName> = work.iter().cloned().collect();
        for (nested_fn, plan) in &nested_plans {
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(nested_fn),
                table.get(nested_fn).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            if let Some(op) = func.blocks[plan.list_call_block].op(plan.list_call_oi) {
                if let Some(HostIntrinsic::BoxRef) = call_host_intrinsic(op, interns) {
                    if let OpKind::Call { args, .. } = &op.kind {
                        if let Some(&clos) = args.get(1) {
                            if let Some(cname) =
                                resolve_closure_fn_name(func.values[clos].ty, interns, items)
                            {
                                if !facts.c0_anchors.contains_key(&cname)
                                    && seen.insert(cname.clone())
                                {
                                    work.push(cname);
                                }
                            }
                        }
                    }
                } else if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic: CallSemantic::Ordinary,
                    ..
                } = &op.kind
                {
                    if let Some(cname_str) = interns.str(*link_name) {
                        let cname = JsName::new(cname_str.to_owned());
                        if !facts.c0_anchors.contains_key(&cname) && seen.insert(cname.clone()) {
                            work.push(cname);
                        }
                    }
                }
            }
        }
        while let Some(cur) = work.pop() {
            if raw_site_fns.contains(&cur) && !facts.c0_anchors.contains_key(&cur) {
                active_site_fns.insert(cur);
                // Do not descend past a keyed-site owner into deeper callees that would share the
                // same `$kc[0]` slot without pushing a fresh nested frame.
                continue;
            }
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(&cur),
                table.get(&cur).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            for callee in direct_and_boxref_callees(func, interns, items) {
                if !facts.c0_anchors.contains_key(&callee) && seen.insert(callee.clone()) {
                    work.push(callee);
                }
            }
        }
    }

    // 6. Instrument keyed element sites in all active non-c0 callees AND in-component loops.
    let mut instrumented_site_fns: BTreeSet<JsName> = BTreeSet::new();
    let all_site_targets: BTreeSet<JsName> = active_site_fns
        .iter()
        .chain(comp_has_inline_loop.iter())
        .cloned()
        .collect();

    for fn_name in all_site_targets {
        let is_c0 = facts.c0_anchors.contains_key(&fn_name);
        let Some(orig_interns) = table.get(&fn_name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let Some(Ok(func)) = funcs.get(&fn_name) else {
            continue;
        };

        let raw_sites = discover_raw_keyed_sites(func, orig_interns, &keyed_wrappers, is_c0);
        // Never instrument an inner loop's keyed site with the same `$kc[0]` Map when an
        // enclosing outer loop in the same function already has a keyed site (prevents inner vs
        // outer key collisions in functions like `Tree`'s folder/file loops).
        let cfg = Cfg::of(func);
        let site_loops: Vec<Option<BTreeSet<RBlockId>>> = raw_sites
            .iter()
            .map(|s| find_innermost_loop_containing(&cfg, s.block).map(|(_, lset)| lset))
            .collect();
        let mut planned: Vec<PlannedKeyedSite> = Vec::new();
        let mut claimed: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
        for (si, site) in raw_sites.into_iter().enumerate() {
            if let Some(ref my_loop) = site_loops[si] {
                let nested_inside_outer_site =
                    site_loops.iter().enumerate().any(|(oi, other_loop)| {
                        oi != si
                            && other_loop
                                .as_ref()
                                .is_some_and(|ol| my_loop.len() < ol.len() && my_loop.is_subset(ol))
                    });
                if nested_inside_outer_site {
                    continue;
                }
            }
            if let Ok(ps) = plan_keyed_site(
                func,
                orig_interns,
                funcs,
                items,
                heap,
                facts,
                &keyed_wrappers,
                &calls_nested,
                &claimed,
                site,
            ) {
                for &loc in &ps.slice_ops {
                    claimed.insert(loc);
                }
                planned.push(ps);
            }
        }
        if planned.is_empty() {
            continue;
        }

        let mut next_interns = orig_interns.clone();
        let ids = ensure_synth_interns(&mut next_interns);
        let Some(Ok(func_mut)) = funcs.get_mut(&fn_name) else {
            continue;
        };
        let outcome = try_rewrite_func(
            func_mut,
            &next_interns.types,
            |candidate| apply_planned_keyed_sites(candidate, &next_interns, heap, &ids, &planned),
            |verified, _| witness::check_all(&[], verified, &next_interns.types).is_ok(),
        );
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(&fn_name) {
                item.jir.use_interns(next_interns);
            }
            *func_mut = updated;
            touched.insert(fn_name.clone());
            instrumented_site_fns.insert(fn_name);
        }
    }

    if instrumented_site_fns.is_empty() {
        return touched;
    }

    // 7. Instrument nested list components (`Group`): pop `$kc[1]`, push `$kc[0]` around inner
    //    list call, compare `Vec<Element>`, and retain previous `Element` when all inner rows hit.
    for (fn_name, plan) in &nested_plans {
        let Some(orig_interns) = table.get(fn_name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let mut next_interns = orig_interns.clone();
        let ids = ensure_synth_interns(&mut next_interns);
        let Some(Ok(func_mut)) = funcs.get_mut(fn_name) else {
            continue;
        };
        let outcome = try_rewrite_func(
            func_mut,
            &next_interns.types,
            |candidate| apply_nested_list_component(candidate, &next_interns, heap, &ids, plan),
            |verified, _| witness::check_all(&[], verified, &next_interns.types).is_ok(),
        );
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(fn_name) {
                item.jir.use_interns(next_interns);
            }
            *func_mut = updated;
            touched.insert(fn_name.clone());
        }
    }

    // 8. Wrap list owner sites inside each `c(N)` component: allocate `c(N + extra)` slots and
    //    push/pop `$kc[0] = [prev_map, next_map]` (plus output array retention on inline loops).
    for (comp_name, owners) in comp_owner_plans {
        let Some(orig_interns) = table.get(&comp_name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        // Re-discover inline loops if step 6 already split blocks inside `comp_name`!
        let effective_owners = if comp_has_inline_loop.contains(&comp_name) {
            let Some(Ok(cur_func)) = funcs.get(&comp_name) else {
                continue;
            };
            discover_component_list_owners_post_site_rewrite(
                cur_func,
                orig_interns,
                items,
                heap,
                &reaches_keyed_site,
            )
        } else {
            owners
        };
        if effective_owners.is_empty() {
            continue;
        }
        let mut next_interns = orig_interns.clone();
        let ids = ensure_synth_interns(&mut next_interns);
        let Some(Ok(func_mut)) = funcs.get_mut(&comp_name) else {
            continue;
        };
        let outcome = try_rewrite_func(
            func_mut,
            &next_interns.types,
            |candidate| {
                apply_list_owners_to_component(
                    candidate,
                    &next_interns,
                    heap,
                    &ids,
                    &effective_owners,
                )
            },
            |verified, _| witness::check_all(&[], verified, &next_interns.types).is_ok(),
        );
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(&comp_name) {
                item.jir.use_interns(next_interns);
            }
            *func_mut = updated;
            touched.insert(comp_name.clone());
        }
    }

    touched
}

// =================================================================================================
// Phase 1: Keyed Wrapper & Site Discovery
// =================================================================================================

fn discover_keyed_wrappers(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
) -> BTreeMap<JsName, KeyedWrapperInfo> {
    let mut wrappers: BTreeMap<JsName, KeyedWrapperInfo> = BTreeMap::new();

    for _ in 0..6 {
        let mut changed = false;
        for fn_name in live {
            if wrappers.contains_key(fn_name) || facts.c0_anchors.contains_key(fn_name) {
                continue;
            }
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(fn_name),
                table.get(fn_name).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            if !is_host_handle_like(&interns.types, func.sig.result) {
                continue;
            }
            if blocks_in_loops(func).iter().any(|&b| b) {
                continue;
            }
            let is_pure_wrapper_candidate = facts.render_pure.contains(fn_name)
                || facts.arg_mut_pure.contains(fn_name)
                || is_pure_once_element_wrapper(func, interns, facts);
            if !is_pure_wrapper_candidate {
                continue;
            }
            let du = build_defs_and_uses(func);
            if let Some(key_param_idx) =
                detect_wrapper_key_param(func, interns, heap, &du, &wrappers)
            {
                let entry_params = &func.blocks[RBlockId(0)].params;
                let kp_ty = func.values[entry_params[key_param_idx]].ty;
                if !is_valid_wrapper_key_param_ty(interns, heap, kp_ty) {
                    continue;
                }
                wrappers.insert(
                    fn_name.clone(),
                    KeyedWrapperInfo {
                        key_param_idx,
                        calls_nested_list: false,
                    },
                );
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    wrappers
}

/// Recognizes pure React element wrapper functions for non-flattened stateful/context components
/// (e.g. `ToggleRow::__mires_render_keyed`, `ThemedRow::__mires_render_keyed`) that lazily
/// materialize the component JS function via `HostIntrinsic::Once` / `Init` and never directly
/// invoke any React hook or mutating operation.
fn is_pure_once_element_wrapper(func: &Func, interns: &Interns, facts: &ProgramReactFacts) -> bool {
    let doms = Dominators::of(func);
    let mut saw_once_or_init = false;
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in blk.all_ops() {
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
                | OpKind::SliceView { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::Drop { .. } => {}
                OpKind::Call {
                    callee, semantic, ..
                } => {
                    if is_memo_cache_alloc(op, interns).is_some()
                        || is_direct_react_hook_call(op, interns)
                    {
                        return false;
                    }
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        if matches!(intr, HostIntrinsic::Once | HostIntrinsic::Init) {
                            saw_once_or_init = true;
                        }
                        if matches!(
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
                                | HostIntrinsic::RawToJs
                                | HostIntrinsic::RawFromJs
                                | HostIntrinsic::Init
                                | HostIntrinsic::Once
                                | HostIntrinsic::BoxNew
                        ) {
                            continue;
                        }
                        return false;
                    }
                    if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                        (semantic, callee)
                    {
                        if let Some(cname) = interns.str(*link_name) {
                            let jn = JsName::new(cname.to_owned());
                            if !facts.calls_react_hook.contains(&jn)
                                && (facts.render_pure.contains(&jn)
                                    || facts.arg_mut_pure.contains(&jn))
                            {
                                continue;
                            }
                        }
                    }
                    return false;
                }
                _ => return false,
            }
        }
    }
    saw_once_or_init
}

fn key_param_is_exclusive_to_key(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    doms: &Dominators,
    key_param: ValueId,
    key_vals: &BTreeSet<ValueId>,
    key_sink_loc: (RBlockId, usize),
) -> bool {
    !du.uses[key_param].iter().any(|&(ub, uo)| {
        if !doms.is_reachable(ub) || (ub, uo) == key_sink_loc {
            return false;
        }
        let Some(uop) = func.blocks[ub].op(uo) else {
            return true;
        };
        if matches!(
            call_host_intrinsic(uop, interns),
            Some(HostIntrinsic::IsUndefined | HostIntrinsic::IsNull)
        ) {
            return false;
        }
        if uop.result.is_some_and(|r| key_vals.contains(&r)) {
            return false;
        }
        true
    })
}

fn is_valid_wrapper_key_param_ty(interns: &Interns, heap: &HeapPlan, ty: TypeId) -> bool {
    if is_valid_map_key_ty(interns, heap, ty) {
        return true;
    }
    let peeled = interns.types.peeled(ty);
    if let Some(TypeKind::Reference { pointee, .. }) = interns.types.get(peeled).map(|d| &d.kind) {
        if matches!(
            interns
                .types
                .get(interns.types.peeled(*pointee))
                .map(|d| &d.kind),
            Some(TypeKind::Str)
        ) {
            return true;
        }
        return is_valid_map_key_ty(interns, heap, *pointee);
    }
    false
}

fn detect_wrapper_key_param(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    du: &DefsAndUses,
    known_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
) -> Option<usize> {
    let entry_params = &func.blocks[RBlockId(0)].params;
    if entry_params.is_empty() {
        return None;
    }

    // Collect values returned by reachable `Return(Some(v))`.
    let doms = Dominators::of(func);
    let mut ret_vals: Vec<ValueId> = Vec::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        if let RTerm::Return(Some(v)) = blk.term {
            ret_vals.push(v);
        }
    }
    if ret_vals.len() != 1 {
        return None;
    }
    let ret_root = peel_copy_move_wrappers(func, interns, &du.defs, ret_vals[0]);

    // Check 1: `HostIntrinsic::PropSet(el, "key", k)` where `el` == `ret_root`.
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in 0..max_oi {
            let Some(op) = blk.op(oi) else {
                continue;
            };
            if call_host_intrinsic(op, interns) == Some(HostIntrinsic::PropSet) {
                if let OpKind::Call { args, .. } = &op.kind {
                    if args.len() == 3
                        && static_str_of(func, interns, &du.defs, args[1]).as_deref() == Some("key")
                        && same_element_root(func, interns, &du.defs, args[0], ret_root)
                    {
                        if let Some((idx, key_vals)) =
                            trace_key_to_single_entry_param(func, interns, heap, du, args[2])
                        {
                            if key_param_is_exclusive_to_key(
                                func,
                                interns,
                                du,
                                &doms,
                                entry_params[idx],
                                &key_vals,
                                (bi, oi),
                            ) {
                                return Some(idx);
                            }
                        }
                    }
                }
            }
        }
    }

    // Check 2: `ret_root` is defined by a keyed `ObjLit` or a call to another known wrapper.
    let (def_bi, def_oi) = du.defs[ret_root]?;
    let def_op = func.blocks[def_bi].op(def_oi)?;
    if let Some(info) = match_react_element_objlit(def_op, func, interns, &du.defs) {
        if !is_definitely_null_or_undef(func, interns, &du.defs, info.key) {
            if let Some((idx, key_vals)) =
                trace_key_to_single_entry_param(func, interns, heap, du, info.key)
            {
                if key_param_is_exclusive_to_key(
                    func,
                    interns,
                    du,
                    &doms,
                    entry_params[idx],
                    &key_vals,
                    (def_bi, def_oi),
                ) {
                    return Some(idx);
                }
            }
            return None;
        }
    }
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &def_op.kind
    {
        if let Some(cname) = interns.str(*link_name) {
            if let Some(winfo) = known_wrappers.get(cname) {
                if let Some(&karg) = args.get(winfo.key_param_idx) {
                    if !is_definitely_null_or_undef(func, interns, &du.defs, karg) {
                        if let Some((idx, key_vals)) =
                            trace_key_to_single_entry_param(func, interns, heap, du, karg)
                        {
                            if key_param_is_exclusive_to_key(
                                func,
                                interns,
                                du,
                                &doms,
                                entry_params[idx],
                                &key_vals,
                                (def_bi, def_oi),
                            ) {
                                return Some(idx);
                            }
                        }
                        return None;
                    }
                }
            }
        }
    }
    None
}

fn same_element_root(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    a: ValueId,
    b: ValueId,
) -> bool {
    let ra = peel_copy_move_wrappers(func, interns, defs, a);
    let rb = peel_copy_move_wrappers(func, interns, defs, b);
    if ra == rb {
        return true;
    }
    if let (Some((ba, oa)), Some((bb, ob))) = (defs[ra], defs[rb]) {
        if let (Some(opa), Some(opb)) = (func.blocks[ba].op(oa), func.blocks[bb].op(ob)) {
            if let (OpKind::CellLoad(ca), OpKind::CellLoad(cb)) = (&opa.kind, &opb.kind) {
                return ca == cb;
            }
        }
    }
    false
}

fn peel_copy_move_wrappers(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..16 {
        let Some((bi, oi)) = defs[v] else {
            // Follow trivial single-incoming-arg non-entry block parameters (e.g. left by
            // `prune_invoke` before `cleanup_c0_cfg_and_params` runs).
            let mut single_in: Option<ValueId> = None;
            let mut ambiguous = false;
            'param_search: for (pbi, pblk) in func.blocks.iter_enumerated() {
                if pbi == RBlockId(0) {
                    continue;
                }
                if let Some(pos) = pblk.params.iter().position(|&p| p == v) {
                    for sblk in &func.blocks {
                        sblk.term.for_each_target(|t| {
                            if t.block == pbi {
                                if let Some(&arg) = t.args.get(pos) {
                                    if arg != v {
                                        match single_in {
                                            None => single_in = Some(arg),
                                            Some(prev) if prev == arg => {}
                                            Some(_) => ambiguous = true,
                                        }
                                    }
                                }
                            }
                        });
                    }
                    break 'param_search;
                }
            }
            if !ambiguous {
                if let Some(arg) = single_in {
                    v = arg;
                    continue;
                }
            }
            break;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            break;
        };
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => v = *s,
            OpKind::Aggregate { fields, .. } => {
                let mut non_zst = fields
                    .iter()
                    .copied()
                    .filter(|&f| !interns.types.is_zst(func.values[f].ty));
                match (non_zst.next(), non_zst.next()) {
                    (Some(only), None) => v = only,
                    _ => break,
                }
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(&interns.types, func.values[*base].ty).map(|(f, _)| f)
                == Some(*field) =>
            {
                v = *base;
            }
            OpKind::Call { args, .. }
                if args.len() == 1
                    && matches!(
                        call_host_intrinsic(op, interns),
                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                    ) =>
            {
                v = args[0];
            }
            _ => break,
        }
    }
    v
}

/// Traces a key expression backward through pure conversions (`Copy`/`Move`/`Add("", k)`/
/// `coerce_element_key` diamonds/`Erase`/`Read`/1-arg key-coercion calls) to see if its sole
/// non-constant input is one of `func`'s entry block parameters.
fn trace_key_to_single_entry_param(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    du: &DefsAndUses,
    start: ValueId,
) -> Option<(usize, BTreeSet<ValueId>)> {
    let entry_params = &func.blocks[RBlockId(0)].params;
    let mut incoming: BTreeMap<(RBlockId, usize), Vec<ValueId>> = BTreeMap::new();
    for blk in &func.blocks {
        blk.term.for_each_target(|t| {
            for (pos, &a) in t.args.iter().enumerate() {
                incoming.entry((t.block, pos)).or_default().push(a);
            }
        });
    }
    let mut param_loc: BTreeMap<ValueId, (RBlockId, usize)> = BTreeMap::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        for (pos, &p) in blk.params.iter().enumerate() {
            param_loc.insert(p, (bi, pos));
        }
    }

    let mut work = vec![start];
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    let mut found_param: Option<usize> = None;

    while let Some(v) = work.pop() {
        if !seen.insert(v) || seen.len() > 64 {
            continue;
        }
        if let Some(pos) = entry_params.iter().position(|&p| p == v) {
            match found_param {
                None => found_param = Some(pos),
                Some(prev) if prev == pos => {}
                Some(_) => return None,
            }
            continue;
        }
        if let Some((bi, oi)) = du.defs[v] {
            let op = func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Const(_) => continue,
                OpKind::Copy(s)
                | OpKind::Move(s)
                | OpKind::Cast { v: s, .. }
                | OpKind::SliceView { ptr: s, .. }
                | OpKind::BorrowView {
                    root: Root::Value(s),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(s),
                    ..
                } => {
                    work.push(*s);
                }
                OpKind::Deref(s) => {
                    if !is_valid_wrapper_key_param_ty(interns, heap, func.values[v].ty) {
                        return None;
                    }
                    work.push(*s);
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    // Reject ANY multi-field struct projection (e.g. `item.id` off `&Item` in a
                    // per-item map closure or `render_row(item)`), while allowing transparent
                    // single-field newtype unwraps (`JsValue(HostHandle)`).
                    if single_non_zst_field(&interns.types, func.values[*base].ty).map(|(f, _)| f)
                        != Some(*field)
                    {
                        return None;
                    }
                    work.push(*base);
                }
                OpKind::Aggregate { fields, .. } => {
                    for &f in fields {
                        if !interns.types.is_zst(func.values[f].ty) {
                            work.push(f);
                        }
                    }
                }
                OpKind::Call { args, semantic, .. } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
                            HostIntrinsic::Null | HostIntrinsic::Undefined => continue,
                            HostIntrinsic::Erase | HostIntrinsic::Read | HostIntrinsic::Add => {
                                for &a in args {
                                    work.push(a);
                                }
                            }
                            _ => return None,
                        }
                    } else if matches!(semantic, CallSemantic::Ordinary) && args.len() <= 2 {
                        for &a in args {
                            if !interns.types.is_zst(func.values[a].ty) {
                                work.push(a);
                            }
                        }
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        } else if let Some(&(bi, pos)) = param_loc.get(&v) {
            if bi == RBlockId(0) {
                return None;
            }
            let in_args = incoming.get(&(bi, pos))?;
            for &a in in_args {
                if a != v {
                    work.push(a);
                }
            }
        } else {
            return None;
        }
    }

    found_param.map(|idx| (idx, seen))
}

fn is_definitely_null_or_undef(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    v: ValueId,
) -> bool {
    let root = peel_copy_move_wrappers(func, interns, defs, v);
    let Some((bi, oi)) = defs[root] else {
        return false;
    };
    let Some(op) = func.blocks[bi].op(oi) else {
        return false;
    };
    matches!(
        call_host_intrinsic(op, interns),
        Some(HostIntrinsic::Null | HostIntrinsic::Undefined)
    )
}

fn discover_raw_keyed_sites(
    func: &Func,
    interns: &Interns,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    in_loop_only: bool,
) -> Vec<RawKeyedSite> {
    let du = build_defs_and_uses(func);
    let doms = Dominators::of(func);
    let in_loop = blocks_in_loops(func);
    let mut sites = Vec::new();

    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        if in_loop_only && !in_loop[bi.0 as usize] {
            continue;
        }
        let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in 0..max_oi {
            let is_invoke = oi == blk.plain_ops.len();
            let Some(op) = blk.op(oi) else {
                continue;
            };
            if is_invoke {
                if let RTerm::Invoke { normal, .. } = &blk.term {
                    if !normal.args.is_empty() {
                        continue;
                    }
                }
            }

            // Site A: Direct keyed React element `ObjLit`.
            if let Some(info) = match_react_element_objlit(op, func, interns, &du.defs) {
                if !is_definitely_null_or_undef(func, interns, &du.defs, info.key) {
                    if let Some(res) = op.result {
                        sites.push(RawKeyedSite {
                            block: bi,
                            op_idx: oi,
                            is_invoke,
                            kind: KeyedSiteKind::DirectObjLit,
                            out_val: res,
                            out_ty: func.values[res].ty,
                            key_val: info.key,
                        });
                        continue;
                    }
                }
            }

            // Site B: `react/jsx-runtime::{jsx,jsxs}` with non-null 3rd arg `key`.
            if is_jsx_element_creation_call(op, interns) {
                if let OpKind::Call { args, .. } = &op.kind {
                    if args.len() >= 3
                        && !is_definitely_null_or_undef(func, interns, &du.defs, args[2])
                    {
                        if let Some(res) = op.result {
                            sites.push(RawKeyedSite {
                                block: bi,
                                op_idx: oi,
                                is_invoke,
                                kind: KeyedSiteKind::JsxRuntime,
                                out_val: res,
                                out_ty: func.values[res].ty,
                                key_val: args[2],
                            });
                            continue;
                        }
                    }
                }
            }

            // Site C: Call to a keyed wrapper (`__mires_render_keyed`, `direct_element`, etc.).
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                semantic: CallSemantic::Ordinary,
                ..
            } = &op.kind
            {
                if let Some(cname) = interns.str(*link_name) {
                    if let Some(winfo) = keyed_wrappers.get(cname) {
                        if let Some(&karg) = args.get(winfo.key_param_idx) {
                            if !is_definitely_null_or_undef(func, interns, &du.defs, karg) {
                                if let Some(res) = op.result {
                                    sites.push(RawKeyedSite {
                                        block: bi,
                                        op_idx: oi,
                                        is_invoke,
                                        kind: KeyedSiteKind::WrapperCall(JsName::new(
                                            cname.to_owned(),
                                        )),
                                        out_val: res,
                                        out_ty: func.values[res].ty,
                                        key_val: karg,
                                    });
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // Site D: Inline `HostIntrinsic::PropSet(el, "key", k)` (e.g. inlined
            // `__mires_render_keyed` inside `ListFilterMap`, `DerivedChain`, `ListWideRow`,
            // `ListPropParent`). Peel transparent wrappers (`Field`/`Erase`/`Copy`) off `args[0]`
            // so `el_val` is the actual `Element` call result (`Row(...)` / `WideRow(...)`).
            if !is_invoke && call_host_intrinsic(op, interns) == Some(HostIntrinsic::PropSet) {
                if let OpKind::Call { args, .. } = &op.kind {
                    if args.len() == 3
                        && static_str_of(func, interns, &du.defs, args[1]).as_deref() == Some("key")
                        && !is_definitely_null_or_undef(func, interns, &du.defs, args[2])
                    {
                        let el_val = peel_copy_move_wrappers(func, interns, &du.defs, args[0]);
                        if du.defs[el_val].is_some()
                            && is_host_handle_like(&interns.types, func.values[el_val].ty)
                        {
                            sites.push(RawKeyedSite {
                                block: bi,
                                op_idx: oi,
                                is_invoke: false,
                                kind: KeyedSiteKind::InlinePropSet { el_val },
                                out_val: el_val,
                                out_ty: func.values[el_val].ty,
                                key_val: args[2],
                            });
                        }
                    }
                }
            }
        }
    }

    sites
}

fn direct_and_boxref_callees(func: &Func, interns: &Interns, items: &ItemIndex) -> Vec<JsName> {
    let mut out = Vec::new();
    let doms = Dominators::of(func);
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in blk.all_ops() {
            if let Some(HostIntrinsic::BoxRef) = call_host_intrinsic(op, interns) {
                if let OpKind::Call { args, .. } = &op.kind {
                    if let Some(&clos) = args.get(1) {
                        if let Some(cname) =
                            resolve_closure_fn_name(func.values[clos].ty, interns, items)
                        {
                            out.push(cname);
                        }
                    }
                }
                continue;
            }
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                semantic: CallSemantic::Ordinary,
                ..
            } = &op.kind
            {
                if let Some(cname) = interns.str(*link_name) {
                    out.push(JsName::new(cname.to_owned()));
                }
            }
        }
    }
    out
}

fn func_calls_any(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    targets: &BTreeSet<JsName>,
) -> bool {
    direct_and_boxref_callees(func, interns, items)
        .iter()
        .any(|c| targets.contains(c))
}

fn propagate_reaches_keyed_site(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
    raw_site_fns: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let mut reaches: BTreeSet<JsName> = raw_site_fns
        .iter()
        .filter(|n| !facts.c0_anchors.contains_key(*n))
        .cloned()
        .collect();

    loop {
        let mut changed = false;
        for fn_name in live {
            if reaches.contains(fn_name)
                || facts.c0_anchors.contains_key(fn_name)
                || facts.calls_react_hook.contains(fn_name)
            {
                continue;
            }
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(fn_name),
                table.get(fn_name).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            if func_calls_any(func, interns, items, &reaches) {
                reaches.insert(fn_name.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    reaches
}

// =================================================================================================
// Phase 1B: Nested List Component Discovery (`ListNested` -> `Group`)
// =================================================================================================

#[expect(
    clippy::too_many_arguments,
    reason = "whole-program discovery of flattened child components owning an inner keyed list"
)]
fn discover_nested_list_components(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    reaches_keyed_site: &BTreeSet<JsName>,
) -> BTreeMap<JsName, NestedListPlan> {
    let mut plans = BTreeMap::new();

    for fn_name in live {
        if facts.c0_anchors.contains_key(fn_name)
            || keyed_wrappers.contains_key(fn_name)
            || !reaches_keyed_site.contains(fn_name)
        {
            continue;
        }
        if !facts.render_pure.contains(fn_name) {
            continue;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(fn_name),
            table.get(fn_name).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        if !is_host_handle_like(&interns.types, func.sig.result) {
            continue;
        }
        // Only match components that do NOT directly have a loop-body keyed site themselves,
        // instead delegating to exactly 1 inner list-producing callee (e.g. `Group` calling
        // `map::fold` into a local `Vec<Element>` and then wrapping it in `<tbody>`).
        if let Some(plan) = detect_nested_list_plan(
            func,
            interns,
            items,
            heap,
            keyed_wrappers,
            reaches_keyed_site,
        ) {
            plans.insert(fn_name.clone(), plan);
        }
    }

    plans
}

fn detect_nested_list_plan(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    heap: &HeapPlan,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    reaches_keyed_site: &BTreeSet<JsName>,
) -> Option<NestedListPlan> {
    let doms = Dominators::of(func);
    let in_loop = blocks_in_loops(func);
    let du = build_defs_and_uses(func);

    // Find non-loop calls to a callee in `reaches_keyed_site` (excluding keyed wrappers).
    let mut list_calls: Vec<(RBlockId, usize, bool)> = Vec::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) || in_loop[bi.0 as usize] {
            continue;
        }
        let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in 0..max_oi {
            let is_invoke = oi == blk.plain_ops.len();
            let Some(op) = blk.op(oi) else {
                continue;
            };
            if is_invoke {
                if let RTerm::Invoke { normal, .. } = &blk.term {
                    if !normal.args.is_empty() {
                        continue;
                    }
                }
            }
            if op_calls_reaches_keyed(op, func, interns, items, keyed_wrappers, reaches_keyed_site)
            {
                list_calls.push((bi, oi, is_invoke));
            }
        }
    }

    if list_calls.len() != 1 {
        return None;
    }
    let (lc_bi, lc_oi, lc_inv) = list_calls[0];
    let lc_op = func.blocks[lc_bi].op(lc_oi)?;

    // Require `lc_bi` to dominate every reachable `Return(Some(_))` block.
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        if matches!(blk.term, RTerm::Return(_)) && !doms.dominates(lc_bi, bi) {
            return None;
        }
    }

    // Locate the `Vec<Element>` produced by `lc_op`: either its direct return value, or a local
    // `Vec<Element>` value/cell/ref passed by `&mut` into `lc_op` (like `map::fold(..., [[d]])`).
    let (vec_src, vec_ty) =
        find_list_call_vec_output(func, interns, heap, &du, &doms, lc_op, lc_bi)?;

    // Find every entry parameter used AFTER `lc_op` (in blocks dominated by `lc_bi`, excluding
    // `lc_op`, ops before it in `lc_bi`, and pure `OpKind::Drop` ops). Every such param must be
    // comparable (e.g. `group: u32`)!
    let mut extra_deps: Vec<(ValueId, TypeId)> = Vec::new();
    for &p in &func.blocks[RBlockId(0)].params {
        if interns.types.is_zst(func.values[p].ty) {
            continue;
        }
        let used_after = du.uses[p].iter().any(|&(ubi, uoi)| {
            if !doms.is_reachable(ubi)
                || !doms.dominates(lc_bi, ubi)
                || (ubi == lc_bi && uoi <= lc_oi)
            {
                return false;
            }
            !matches!(
                func.blocks[ubi].op(uoi).map(|o| &o.kind),
                Some(OpKind::Drop { .. })
            )
        });
        if !used_after {
            continue;
        }
        let pty = func.values[p].ty;
        if !eq_class_of(interns, heap, pty).is_comparable() {
            return None;
        }
        extra_deps.push((p, pty));
    }

    Some(NestedListPlan {
        list_call_block: lc_bi,
        list_call_oi: lc_oi,
        list_call_is_invoke: lc_inv,
        vec_src,
        vec_ty,
        extra_deps,
    })
}

fn find_list_call_vec_output(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    du: &DefsAndUses,
    doms: &Dominators,
    lc_op: &Op,
    lc_bi: RBlockId,
) -> Option<(NestedVecSrc, TypeId)> {
    let is_vec_el = |ty: TypeId| {
        matches!(
            eq_class_of(interns, heap, ty),
            EqClass::NativeVec(elem_ty) if is_host_handle_like(&interns.types, elem_ty)
        )
    };
    if let Some(res) = lc_op.result {
        let ty = func.values[res].ty;
        if is_vec_el(ty) {
            return Some((NestedVecSrc::Value(res), ty));
        }
    }
    let OpKind::Call { args, .. } = &lc_op.kind else {
        return None;
    };
    let mut param_loc: BTreeMap<ValueId, (RBlockId, usize)> = BTreeMap::new();
    let mut incoming: BTreeMap<(RBlockId, usize), Vec<ValueId>> = BTreeMap::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for (pos, &p) in blk.params.iter().enumerate() {
            param_loc.insert(p, (bi, pos));
        }
        blk.term.for_each_target(|t| {
            for (pos, &a) in t.args.iter().enumerate() {
                incoming.entry((t.block, pos)).or_default().push(a);
            }
        });
    }

    let mut work: Vec<ValueId> = args.clone();
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    let mut found_ref: Option<(ValueId, TypeId)> = None;
    while let Some(v) = work.pop() {
        if !seen.insert(v) || seen.len() > 96 {
            continue;
        }
        let v_ty = func.values[v].ty;
        if is_vec_el(v_ty) {
            let def_doms = du.defs[v]
                .map(|(db, _)| db)
                .or_else(|| param_loc.get(&v).map(|&(pb, _)| pb))
                .is_some_and(|db| doms.dominates(db, lc_bi));
            if def_doms {
                return Some((NestedVecSrc::Value(v), v_ty));
            }
        }
        if found_ref.is_none() {
            if let Some(TypeKind::Reference { pointee, .. }) = interns
                .types
                .get(interns.types.peeled(v_ty))
                .map(|d| &d.kind)
            {
                if is_vec_el(*pointee) {
                    let def_doms = du.defs[v]
                        .map(|(db, _)| db)
                        .or_else(|| param_loc.get(&v).map(|&(pb, _)| pb))
                        .is_some_and(|db| doms.dominates(db, lc_bi));
                    if def_doms {
                        found_ref = Some((v, *pointee));
                    }
                }
            }
        }
        let Some((db, do_)) = du.defs[v] else {
            if let Some(&(pbi, pos)) = param_loc.get(&v) {
                if pbi != RBlockId(0) {
                    if let Some(in_args) = incoming.get(&(pbi, pos)) {
                        for &a in in_args {
                            if a != v {
                                work.push(a);
                            }
                        }
                    }
                }
            }
            continue;
        };
        let Some(dop) = func.blocks[db].op(do_) else {
            continue;
        };
        match &dop.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => work.push(*s),
            OpKind::Field { base, .. } => work.push(*base),
            OpKind::Aggregate { fields, .. } => work.extend(fields.iter().copied()),
            OpKind::BorrowView {
                root: Root::Value(s),
                ..
            }
            | OpKind::RawView {
                root: Root::Value(s),
                ..
            } => work.push(*s),
            OpKind::CellLoad(c)
            | OpKind::BorrowView {
                root: Root::Cell(c),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                ..
            } => {
                if is_vec_el(func.cells[*c].ty) {
                    return Some((NestedVecSrc::Cell(*c), func.cells[*c].ty));
                }
                for (sbi, blk) in func.blocks.iter_enumerated() {
                    if !doms.is_reachable(sbi) {
                        continue;
                    }
                    for sop in blk.all_ops() {
                        if let OpKind::CellStore { cell, v: sv } = &sop.kind {
                            if *cell == *c {
                                work.push(*sv);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    found_ref.map(|(r, ty)| (NestedVecSrc::RefDeref(r), ty))
}

fn op_calls_reaches_keyed(
    op: &Op,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    reaches_keyed_site: &BTreeSet<JsName>,
) -> bool {
    if let Some(HostIntrinsic::BoxRef) = call_host_intrinsic(op, interns) {
        if let OpKind::Call { args, .. } = &op.kind {
            if let Some(&clos) = args.get(1) {
                if let Some(cname) = resolve_closure_fn_name(func.values[clos].ty, interns, items) {
                    return reaches_keyed_site.contains(&cname);
                }
            }
        }
        return false;
    }
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    {
        if let Some(cname) = interns.str(*link_name) {
            return reaches_keyed_site.contains(cname) && !keyed_wrappers.contains_key(cname);
        }
    }
    false
}

// =================================================================================================
// Phase 1C: List Owner Discovery Inside `c(N)` Components
// =================================================================================================

fn find_cache_alloc_in_func(func: &Func, interns: &Interns) -> Option<CacheAllocLoc> {
    let du = build_defs_and_uses(func);
    let doms = Dominators::of(func);
    let in_loop = blocks_in_loops(func);
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) || in_loop[bi.0 as usize] {
            continue;
        }
        for (oi, op) in blk.plain_ops.iter().enumerate() {
            let Some(size_v) = is_memo_cache_alloc(op, interns) else {
                continue;
            };
            let Some(n) = const_u32_val(func, &interns.types, &du.defs, size_v) else {
                continue;
            };
            let Some(cache_arr) = op.result else {
                continue;
            };
            if is_host_handle_like(&interns.types, func.values[cache_arr].ty) {
                return Some(CacheAllocLoc {
                    block: bi,
                    op_idx: oi,
                    cache_arr,
                    current_n: n as u32,
                });
            }
        }
    }
    None
}

fn discover_component_list_owners(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    heap: &HeapPlan,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    reaches_keyed_site: &BTreeSet<JsName>,
) -> Vec<ListOwnerSite> {
    let Some(alloc) = find_cache_alloc_in_func(func, interns) else {
        return Vec::new();
    };
    let cfg = Cfg::of(func);
    let in_loop = cfg.looping_blocks();
    let mut owners = Vec::new();

    // 1. Non-loop calls to callees reaching keyed sites (`BoxRef`, `Vec::from_iter`, etc.).
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !cfg.doms.is_reachable(bi)
            || in_loop[bi.0 as usize]
            || !cfg.doms.dominates(alloc.block, bi)
        {
            continue;
        }
        let start_oi = if bi == alloc.block {
            alloc.op_idx + 1
        } else {
            0
        };
        let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in start_oi..max_oi {
            let is_invoke = oi == blk.plain_ops.len();
            let Some(op) = blk.op(oi) else {
                continue;
            };
            if op_calls_reaches_keyed(op, func, interns, items, keyed_wrappers, reaches_keyed_site)
            {
                owners.push(ListOwnerSite::CalleeCall {
                    block: bi,
                    op_idx: oi,
                    is_invoke,
                });
            }
        }
    }

    // 2. Natural loops inside the component directly containing a raw keyed site (`ListRsxFor`,
    //    `ListImperativePush`) OR calling a keyed-site helper (`for item in items { render_row(...) }`).
    let mut seen_headers: BTreeSet<RBlockId> = BTreeSet::new();
    let inline_sites = discover_raw_keyed_sites(func, interns, keyed_wrappers, true);
    for site in &inline_sites {
        if let Some((header, loop_blocks)) =
            find_outermost_loop_containing(&cfg, alloc.block, site.block)
        {
            if seen_headers.insert(header) {
                let accum = detect_inline_loop_accum(
                    func,
                    interns,
                    heap,
                    &cfg,
                    header,
                    &loop_blocks,
                    site.out_val,
                );
                owners.push(ListOwnerSite::InlineLoop {
                    header,
                    loop_blocks,
                    accum,
                });
            }
        }
    }
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !cfg.doms.is_reachable(bi) || !in_loop[bi.0 as usize] {
            continue;
        }
        let calls_keyed = blk.all_ops().any(|op| {
            op_calls_reaches_keyed(op, func, interns, items, keyed_wrappers, reaches_keyed_site)
        });
        if !calls_keyed {
            continue;
        }
        if let Some((header, loop_blocks)) = find_outermost_loop_containing(&cfg, alloc.block, bi) {
            if seen_headers.insert(header) {
                let accum =
                    detect_inline_loop_accum_any(func, interns, heap, &cfg, header, &loop_blocks);
                owners.push(ListOwnerSite::InlineLoop {
                    header,
                    loop_blocks,
                    accum,
                });
            }
        }
    }

    owners
}

/// Re-discovers list owners on a `c(N)` component AFTER inline loop keyed sites inside it were
/// already rewritten in step 6 (identifying loops containing `emit_keyed_stack_cell` reads).
fn discover_component_list_owners_post_site_rewrite(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    heap: &HeapPlan,
    reaches_keyed_site: &BTreeSet<JsName>,
) -> Vec<ListOwnerSite> {
    let Some(alloc) = find_cache_alloc_in_func(func, interns) else {
        return Vec::new();
    };
    let cfg = Cfg::of(func);
    let in_loop = cfg.looping_blocks();
    let empty_wrappers = BTreeMap::new();
    let mut owners = Vec::new();

    for (bi, blk) in func.blocks.iter_enumerated() {
        if !cfg.doms.is_reachable(bi)
            || in_loop[bi.0 as usize]
            || !cfg.doms.dominates(alloc.block, bi)
        {
            continue;
        }
        let start_oi = if bi == alloc.block {
            alloc.op_idx + 1
        } else {
            0
        };
        let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in start_oi..max_oi {
            let is_invoke = oi == blk.plain_ops.len();
            let Some(op) = blk.op(oi) else {
                continue;
            };
            if op_calls_reaches_keyed(
                op,
                func,
                interns,
                items,
                &empty_wrappers,
                reaches_keyed_site,
            ) {
                owners.push(ListOwnerSite::CalleeCall {
                    block: bi,
                    op_idx: oi,
                    is_invoke,
                });
            }
        }
    }

    // Find loops containing a synthesized `HostIntrinsic::Init(Array)` stack-cell read from step 6.
    let mut seen_headers: BTreeSet<RBlockId> = BTreeSet::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !cfg.doms.is_reachable(bi) || !in_loop[bi.0 as usize] {
            continue;
        }
        let has_kc_init = blk.plain_ops.iter().any(|op| {
            call_host_intrinsic(op, interns) == Some(HostIntrinsic::Init)
                && matches!(
                    &op.kind,
                    OpKind::Call { args, .. } if args.first().is_some_and(|&a| {
                        matches!(
                            interns.types.get(interns.types.peeled(func.values[a].ty)).map(|d| &d.kind),
                            Some(TypeKind::FnDef { instance: Some(inst), .. })
                                if interns.str(inst.link_name) == Some("Array")
                        )
                    })
                )
        });
        let calls_keyed = blk.all_ops().any(|op| {
            op_calls_reaches_keyed(
                op,
                func,
                interns,
                items,
                &empty_wrappers,
                reaches_keyed_site,
            )
        });
        if !has_kc_init && !calls_keyed {
            continue;
        }
        if let Some((header, loop_blocks)) = find_outermost_loop_containing(&cfg, alloc.block, bi) {
            if seen_headers.insert(header) {
                let accum =
                    detect_inline_loop_accum_any(func, interns, heap, &cfg, header, &loop_blocks);
                owners.push(ListOwnerSite::InlineLoop {
                    header,
                    loop_blocks,
                    accum,
                });
            }
        }
    }

    owners
}

fn find_outermost_loop_containing(
    cfg: &Cfg,
    dom_root: RBlockId,
    target: RBlockId,
) -> Option<(RBlockId, BTreeSet<RBlockId>)> {
    let mut best: Option<(RBlockId, BTreeSet<RBlockId>)> = None;
    for (bi, _) in cfg.doms.preds.iter_enumerated() {
        if !cfg.doms.is_reachable(bi) || !cfg.doms.dominates(dom_root, bi) {
            continue;
        }
        let has_backedge = cfg.reachable_preds(bi).any(|p| cfg.doms.dominates(bi, p));
        if !has_backedge {
            continue;
        }
        let lset = cfg.natural_loop(bi);
        if lset.contains(&target) {
            let replace = best
                .as_ref()
                .is_none_or(|(_, prev)| lset.len() > prev.len());
            if replace {
                best = Some((bi, lset));
            }
        }
    }
    best
}

fn detect_inline_loop_accum(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    cfg: &Cfg,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    _pushed_val: ValueId,
) -> Option<(ValueId, TypeId, AccumKind)> {
    detect_inline_loop_accum_any(func, interns, heap, cfg, header, loop_blocks)
}

/// Finds a single pre-loop `JsArray` (`new Array()`) or `Vec<Element>` that is mutated inside
/// `loop_blocks` and read after the loop exits (for `ListRsxFor` and `ListImperativePush` output
/// array retention).
fn detect_inline_loop_accum_any(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    cfg: &Cfg,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
) -> Option<(ValueId, TypeId, AccumKind)> {
    let du = build_defs_and_uses(func);

    // Look for a `JsArray` (`new Array()` / `ArrLit([])`) or `Vec<Element>` defined strictly
    // outside and dominating `header`, used inside `loop_blocks`, and used after loop exit.
    let mut candidate: Option<(ValueId, TypeId, AccumKind)> = None;
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !cfg.doms.is_reachable(bi)
            || loop_blocks.contains(&bi)
            || !cfg.doms.dominates(bi, header)
        {
            continue;
        }
        for op in blk.all_ops() {
            let Some(res) = op.result else {
                continue;
            };
            let ty = func.values[res].ty;
            let kind = if call_host_intrinsic(op, interns) == Some(HostIntrinsic::ArrLit)
                && matches!(&op.kind, OpKind::Call { args, .. } if args.is_empty())
            {
                Some(AccumKind::JsArray)
            } else if matches!(
                eq_class_of(interns, heap, ty),
                EqClass::NativeVec(et) if is_host_handle_like(&interns.types, et)
            ) && matches!(
                &op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(_) | CallSemantic::Ordinary,
                    ..
                }
            ) {
                Some(AccumKind::NativeVecElement)
            } else if let Some(desc) = super::common::decode_extern_desc(op, interns) {
                if matches!(
                    desc.op,
                    mires_marker_abi::descriptor::JsOp::New {
                        root: mires_marker_abi::descriptor::BindingRoot::Global,
                        ..
                    }
                ) && desc.name == "Array"
                {
                    Some(AccumKind::JsArray)
                } else {
                    None
                }
            } else {
                None
            };
            let Some(ak) = kind else {
                continue;
            };
            // Verify `res` is used inside `loop_blocks` and ALSO used outside `loop_blocks` in a
            // block dominated by `header` (post-loop).
            let used_in_loop = du.uses[res]
                .iter()
                .any(|&(ub, _)| loop_blocks.contains(&ub));
            let used_post_loop = du.uses[res].iter().any(|&(ub, _)| {
                !loop_blocks.contains(&ub)
                    && cfg.doms.is_reachable(ub)
                    && cfg.doms.dominates(header, ub)
            });
            if used_in_loop && used_post_loop {
                if candidate.is_some() {
                    return None; // ambiguous
                }
                candidate = Some((res, ty, ak));
            }
        }
    }
    candidate
}

// =================================================================================================
// Phase 2: Per-Key Slicing & Dependency Extraction
// =================================================================================================

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "plans per-key backward slice, diamond peeling, RefDeref deps, and Move/Cell safety checks"
)]
fn plan_keyed_site(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    calls_nested: &BTreeSet<JsName>,
    claimed: &BTreeSet<(RBlockId, usize)>,
    site: RawKeyedSite,
) -> Result<PlannedKeyedSite, &'static str> {
    let types = &interns.types;
    let cfg = Cfg::of(func);
    let doms = &cfg.doms;
    let in_loop = cfg.looping_blocks();
    let du = build_defs_and_uses(func);

    let bi = site.block;
    let anchor_oi = site.op_idx;
    if claimed.contains(&(bi, anchor_oi)) {
        return Err("already-claimed");
    }

    // Verify key can be converted to a primitive JS `Map` key.
    if !is_valid_map_key_ty(interns, heap, func.values[site.key_val].ty) {
        return Err("key-not-primitive-compatible");
    }

    // Restrict slicing to the same loop nesting level as `bi` (if `bi` is in a loop, stay inside
    // the innermost natural loop containing `bi` so loop-invariant definitions outside the loop
    // are never sunk inside the loop!).
    let enclosing_loop: Option<(RBlockId, BTreeSet<RBlockId>)> = if in_loop[bi.0 as usize] {
        find_innermost_loop_containing(&cfg, bi)
    } else {
        None
    };

    let is_in_slice_window = |b: RBlockId, o: usize| -> bool {
        if !doms.is_reachable(b) || !doms.dominates(b, bi) {
            return false;
        }
        match &enclosing_loop {
            Some((hdr, lset)) => {
                if !lset.contains(&b) {
                    return false;
                }
                // Never pull ops from loop header before loop-exit check if `bi != hdr` unless `b`
                // dominates `bi` and is still inside `lset`.
                let _ = hdr;
            }
            None => {
                if in_loop[b.0 as usize] {
                    return false;
                }
            }
        }
        if b == bi {
            o < anchor_oi
        } else {
            o < func.blocks[b].plain_ops.len()
                || (o == func.blocks[b].plain_ops.len() && func.blocks[b].invoke_op().is_some())
        }
    };

    // Precompute cell stores/uses/real-drops and `OpKind::Move` locations.
    let n_cells = func.cells.len();
    let mut cell_stores: IndexVec<CellId, Vec<(RBlockId, usize, ValueId)>> =
        IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_uses: IndexVec<CellId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_mutated_in_place: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    let mut val_mut_locs: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), func.values.len());
    let mut cell_has_real_drop: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    let mut move_locs: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), func.values.len());

    for (b_idx, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(b_idx) {
            continue;
        }
        let max_o = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for o_idx in 0..max_o {
            let Some(op) = blk.op(o_idx) else {
                continue;
            };
            if let OpKind::Move(src) = op.kind {
                move_locs[src].push((b_idx, o_idx));
            }
            match &op.kind {
                OpKind::CellStore { cell, v } => {
                    cell_stores[*cell].push((b_idx, o_idx, *v));
                    cell_uses[*cell].push((b_idx, o_idx));
                }
                OpKind::CellLoad(cell) => {
                    cell_uses[*cell].push((b_idx, o_idx));
                }
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    val_mut_locs[*base].push((b_idx, o_idx));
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
                    cell_uses[*cell].push((b_idx, o_idx));
                    if *mutable
                        || !super::common::is_deeply_freeze_for_memo_elision(
                            types,
                            func.cells[*cell].ty,
                            8,
                        )
                    {
                        cell_mutated_in_place[*cell] = true;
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
                        types,
                        func.values[*v].ty,
                        8,
                    ) =>
                {
                    val_mut_locs[*v].push((b_idx, o_idx));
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
    }

    // Mark ops defining `site.key_val` as off-limits for slicing so `site.key_val` stays live
    // before the cache lookup!
    let mut key_protected: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    {
        let mut kw = vec![site.key_val];
        let mut kseen = BTreeSet::new();
        while let Some(kv) = kw.pop() {
            if !kseen.insert(kv) {
                continue;
            }
            if let Some((kb, ko)) = du.defs[kv] {
                key_protected.insert((kb, ko));
                if let Some(kop) = func.blocks[kb].op(ko) {
                    kop.kind.for_each_use(|u| kw.push(u));
                }
            }
        }
    }

    let anchor_op = func.blocks[bi].op(anchor_oi).ok_or("no-anchor-op")?;
    let mut slice_set: BTreeSet<(RBlockId, usize)> = BTreeSet::from([(bi, anchor_oi)]);
    let mut local_cells_in_slice: BTreeSet<CellId> = BTreeSet::new();
    let mut dep_set: BTreeSet<KeyedDep> = BTreeSet::new();
    let mut worklist: Vec<ValueId> = Vec::new();

    if let KeyedSiteKind::InlinePropSet { el_val } = site.kind {
        // Absorb `el_val`'s definition AND any transparent wrapper ops between `el_val` and
        // `PropSet`'s receiver `args[0]` into `slice_set` (alongside `PropSet(args[0], "key", k)`).
        let (eb, eo) = du.defs[el_val].ok_or("inline-propset-el-param")?;
        if !is_in_slice_window(eb, eo)
            || claimed.contains(&(eb, eo))
            || key_protected.contains(&(eb, eo))
        {
            return Err("inline-propset-el-outside-window");
        }
        let el_op = func.blocks[eb].op(eo).ok_or("inline-propset-el-missing")?;
        if !op_is_keyed_absorbable(el_op, func, interns, facts) {
            return Err("inline-propset-el-impure");
        }
        slice_set.insert((eb, eo));
        if let OpKind::Call { args, .. } = &anchor_op.kind {
            if let Some(&recv) = args.first() {
                let mut cur = recv;
                for _ in 0..16 {
                    if cur == el_val {
                        break;
                    }
                    let Some((cb, co)) = du.defs[cur] else {
                        break;
                    };
                    if !is_in_slice_window(cb, co)
                        || claimed.contains(&(cb, co))
                        || key_protected.contains(&(cb, co))
                    {
                        return Err("inline-propset-chain-outside-window");
                    }
                    let Some(cop) = func.blocks[cb].op(co) else {
                        break;
                    };
                    if !op_is_keyed_absorbable(cop, func, interns, facts) {
                        return Err("inline-propset-chain-impure");
                    }
                    slice_set.insert((cb, co));
                    let next = match &cop.kind {
                        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => Some(*s),
                        OpKind::Field { base, .. } => Some(*base),
                        OpKind::Aggregate { fields, .. } => fields
                            .iter()
                            .copied()
                            .find(|&f| !types.is_zst(func.values[f].ty)),
                        OpKind::Call { args: cargs, .. } if cargs.len() == 1 => Some(cargs[0]),
                        _ => None,
                    };
                    let Some(n) = next else {
                        break;
                    };
                    cur = n;
                }
            }
        }
        // Verify `el_val` has NO reachable uses before `(bi, anchor_oi)` outside `slice_set`
        // (post-anchor uses are rewritten to `join_param`!).
        let has_pre_anchor_use = du.uses[el_val].iter().any(|&(ub, uo)| {
            if !doms.is_reachable(ub) || slice_set.contains(&(ub, uo)) {
                return false;
            }
            !(doms.dominates(bi, ub) && (ub != bi || uo > anchor_oi))
        });
        if has_pre_anchor_use {
            return Err("inline-propset-el-pre-use");
        }
        el_op.kind.for_each_use(|u| worklist.push(u));
        // Key value itself is NOT pushed for slicing, only tracked as a dep if needed.
    } else {
        anchor_op.kind.for_each_use(|u| worklist.push(u));
    }

    // Precompute incoming block-param edges for pure Switch diamond peeling.
    let mut param_block: BTreeMap<ValueId, (RBlockId, usize)> = BTreeMap::new();
    for (b_idx, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(b_idx) {
            continue;
        }
        for (pos, &p) in blk.params.iter().enumerate() {
            param_block.insert(p, (b_idx, pos));
        }
    }

    let is_noop_drop_loc = |ub: RBlockId, uo: usize| -> bool {
        let blk = &func.blocks[ub];
        let Some(op) = blk.op(uo) else {
            return false;
        };
        if uo == blk.plain_ops.len()
            && !matches!(&blk.term, RTerm::Invoke { normal, .. } if normal.args.is_empty())
        {
            return false;
        }
        matches!(
            &op.kind,
            OpKind::Drop { root, path, glue }
                if is_effectively_noop_drop(func, interns, funcs, Some(heap), *root, path, glue)
        )
    };

    let mut visited_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut deferred_multi_use: BTreeSet<ValueId> = BTreeSet::new();
    let mut finalized_external: BTreeSet<ValueId> = BTreeSet::new();
    loop {
        while let Some(v) = worklist.pop() {
            if !visited_vals.insert(v) {
                continue;
            }
            let v_ty = func.values[v].ty;
            if types.is_zst(v_ty) {
                continue;
            }

            // Skip zero-cost constant / hoisted leaves (`Const`, `Undefined`, `Null`, `Init`, `Once`).
            if let Some((db, do_)) = du.defs[v] {
                if let Some(dop) = func.blocks[db].op(do_) {
                    if is_zero_cost_leaf_op(dop, interns) {
                        continue;
                    }
                }
            }

            // Never absorb `key_val` or its defining ops into `miss_bb`.
            if v == site.key_val {
                add_value_or_ref_dep(
                    v,
                    func,
                    interns,
                    heap,
                    &du,
                    doms,
                    bi,
                    anchor_oi,
                    &cell_stores,
                    &cell_mutated_in_place,
                    &val_mut_locs,
                    &mut dep_set,
                    &mut worklist,
                )?;
                continue;
            }

            // Decide whether `v`'s defining op should be absorbed into `miss_bb` or treated as an
            // external dep boundary.
            if val_mut_locs[v].iter().all(|loc| slice_set.contains(loc)) {
                if let Some((def_bi, def_oi)) = du.defs[v] {
                    if is_in_slice_window(def_bi, def_oi)
                        && !claimed.contains(&(def_bi, def_oi))
                        && !key_protected.contains(&(def_bi, def_oi))
                    {
                        let def_is_invoke = def_oi == func.blocks[def_bi].plain_ops.len();
                        let invoke_edges_bare = !def_is_invoke
                            || matches!(
                                &func.blocks[def_bi].term,
                                RTerm::Invoke { normal, unwind, .. }
                                    if normal.args.is_empty() && unwind.args.is_empty()
                            );
                        if invoke_edges_bare {
                            if let Some(def_op) = func.blocks[def_bi].op(def_oi) {
                                let single_scope_use = !du.term_uses[v]
                                    && du.uses[v]
                                        .iter()
                                        .filter(|&&(ub, _)| doms.is_reachable(ub))
                                        .all(|&(ub, uo)| {
                                            slice_set.contains(&(ub, uo))
                                                || is_noop_drop_loc(ub, uo)
                                        });
                                // STOP at cheap comparisons (`item.id == current`) so loop-invariant
                                // state like `current` collapses to a 1-bit `bool` dep!
                                let is_cheap_predicate = matches!(
                                    def_op.kind,
                                    OpKind::Binary {
                                        op: BinaryOp::Eq
                                            | BinaryOp::Ne
                                            | BinaryOp::Lt
                                            | BinaryOp::Le
                                            | BinaryOp::Gt
                                            | BinaryOp::Ge,
                                        ..
                                    }
                                );
                                // STOP at ordinary pure calls returning a comparable collection/value
                                // (e.g. `group_of(&items[..], g) -> Vec<Item>`) whose inputs include a
                                // slice (`&[T]`), because pulling the call inside `miss_bb` would expose
                                // an incomparable raw slice/pointer dependency!
                                let is_comparable_call_on_slice = eq_class_of(interns, heap, v_ty)
                                    .is_comparable()
                                    && matches!(
                                        &def_op.kind,
                                        OpKind::Call {
                                            semantic: CallSemantic::Ordinary,
                                            args,
                                            ..
                                        } if args.iter().any(|&a| matches!(
                                            types.get(types.peeled(func.values[a].ty)).map(|d| &d.kind),
                                            Some(TypeKind::Reference { pointee, .. })
                                                if matches!(
                                                    types.get(types.peeled(*pointee)).map(|d| &d.kind),
                                                    Some(TypeKind::Slice(_))
                                                )
                                        ))
                                    );
                                // STOP at direct comparable / `RefDeref`-comparable `Field` / `Deref`
                                // projections off an external param, deref, or non-absorbable op
                                // (e.g. `item.id`, `item.score`, `(&u32,).0`, `tup.1: &Item`) so we
                                // depend on the exact leaf rather than exposing an incomparable
                                // enclosing iterator/closure tuple!
                                let is_dep_leaf_ty = eq_class_of(interns, heap, v_ty)
                                    .is_comparable()
                                    || matches!(
                                        types.get(types.peeled(v_ty)).map(|d| &d.kind),
                                        Some(
                                            TypeKind::Reference { pointee, .. }
                                                | TypeKind::RawPointer { pointee, .. }
                                        ) if eq_class_of(interns, heap, *pointee).is_comparable()
                                    );
                                let is_ref_field_or_deref_leaf = is_dep_leaf_ty
                                    && match &def_op.kind {
                                        OpKind::Deref(ptr) => {
                                            // Stop on deref of an external ref/ptr (not a local cell).
                                            du.defs[*ptr]
                                                .is_none_or(|(pb, po)| !is_in_slice_window(pb, po))
                                                || !matches!(
                                                    func.blocks[du.defs[*ptr].unwrap().0]
                                                        .op(du.defs[*ptr].unwrap().1)
                                                        .map(|o| &o.kind),
                                                    Some(OpKind::BorrowView {
                                                        root: Root::Cell(_),
                                                        ..
                                                    })
                                                )
                                        }
                                        OpKind::BorrowView {
                                            root: Root::Value(base),
                                            path,
                                            mutable: false,
                                        }
                                        | OpKind::RawView {
                                            root: Root::Value(base),
                                            path,
                                            mutable: false,
                                        } if !path.is_empty() => {
                                            let base_is_local_agg = du.defs[*base]
                                                .filter(|&(bb, bo)| is_in_slice_window(bb, bo))
                                                .and_then(|(bb, bo)| func.blocks[bb].op(bo))
                                                .is_some_and(|bop| {
                                                    matches!(bop.kind, OpKind::Aggregate { .. })
                                                });
                                            !base_is_local_agg
                                        }
                                        OpKind::Field { base, .. } => {
                                            // Stop at any comparable / `RefDeref`-comparable `Field`
                                            // projection unless `base` is a locally constructed
                                            // `Aggregate` or absorbable `Call` inside `slice_window`
                                            // (e.g. props structs or `(JsObject, bool)` tuples whose
                                            // sibling fields contain fresh JSX/ObjLit values).
                                            let base_is_local_decomposable =
                                                |mut cur: ValueId| -> bool {
                                                    for _ in 0..16 {
                                                        let Some((bb, bo)) = du.defs[cur] else {
                                                            return false;
                                                        };
                                                        if !is_in_slice_window(bb, bo) {
                                                            return false;
                                                        }
                                                        let Some(bop) = func.blocks[bb].op(bo)
                                                        else {
                                                            return false;
                                                        };
                                                        match &bop.kind {
                                                            OpKind::Copy(s) | OpKind::Move(s) => {
                                                                cur = *s
                                                            }
                                                            OpKind::Aggregate { .. } => {
                                                                return true
                                                            }
                                                            OpKind::Call { .. } => {
                                                                return op_is_keyed_absorbable(
                                                                    bop, func, interns, facts,
                                                                );
                                                            }
                                                            OpKind::CellLoad(cell)
                                                                if !cell_mutated_in_place
                                                                    [*cell]
                                                                    && cell_stores[*cell].len()
                                                                        == 1
                                                                    && is_in_slice_window(
                                                                        cell_stores[*cell][0].0,
                                                                        cell_stores[*cell][0].1,
                                                                    ) =>
                                                            {
                                                                cur = cell_stores[*cell][0].2;
                                                            }
                                                            _ => return false,
                                                        }
                                                    }
                                                    false
                                                };
                                            !base_is_local_decomposable(*base)
                                        }
                                        _ => false,
                                    };

                                let absorbable_candidate = !is_cheap_predicate
                                    && !is_comparable_call_on_slice
                                    && !is_ref_field_or_deref_leaf
                                    && op_is_keyed_absorbable(def_op, func, interns, facts);
                                if absorbable_candidate
                                    && !single_scope_use
                                    && !finalized_external.contains(&v)
                                {
                                    // Sibling uses of `v` (e.g. multiple `Field` projections off a
                                    // multi-field props struct) may not yet be in `slice_set`; defer
                                    // until the current worklist drains so we re-check at fixpoint.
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
                                                return Err("borrow-cell-nonempty-path");
                                            }
                                            let stores = &cell_stores[*cell];
                                            if stores.len() == 1 {
                                                let (sbi, soi, stored_v) = stores[0];
                                                if *mutable {
                                                    if !is_in_slice_window(sbi, soi)
                                                        || claimed.contains(&(sbi, soi))
                                                        || cell_has_real_drop[*cell]
                                                    {
                                                        return Err("mut-cell-unsafe");
                                                    }
                                                    let exclusive =
                                                        cell_uses[*cell].iter().all(|loc| {
                                                            *loc == (def_bi, def_oi)
                                                                || *loc == (sbi, soi)
                                                                || slice_set.contains(loc)
                                                        });
                                                    if !exclusive {
                                                        return Err("mut-cell-not-exclusive");
                                                    }
                                                    slice_set.insert((def_bi, def_oi));
                                                    slice_set.insert((sbi, soi));
                                                    local_cells_in_slice.insert(*cell);
                                                    worklist.push(stored_v);
                                                    continue;
                                                }
                                                if !cell_mutated_in_place[*cell]
                                                    && doms.dominates(sbi, bi)
                                                    && (sbi != bi || soi < anchor_oi)
                                                {
                                                    // Immutable borrow of a cell written once before us:
                                                    // keep `BorrowView` inside `miss_bb` if `stored_v` is
                                                    // pushed as a dep, or absorb `CellStore` if single-use!
                                                    let cell_exclusive =
                                                        is_in_slice_window(sbi, soi)
                                                            && !claimed.contains(&(sbi, soi))
                                                            && !cell_has_real_drop[*cell]
                                                            && cell_uses[*cell].iter().all(|loc| {
                                                                *loc == (def_bi, def_oi)
                                                                    || *loc == (sbi, soi)
                                                                    || slice_set.contains(loc)
                                                            });
                                                    if cell_exclusive {
                                                        slice_set.insert((def_bi, def_oi));
                                                        slice_set.insert((sbi, soi));
                                                        local_cells_in_slice.insert(*cell);
                                                        worklist.push(stored_v);
                                                        continue;
                                                    }
                                                    if eq_class_of(
                                                        interns,
                                                        heap,
                                                        func.cells[*cell].ty,
                                                    )
                                                    .is_comparable()
                                                    {
                                                        dep_set.insert(KeyedDep::CellLoad(
                                                            *cell,
                                                            func.cells[*cell].ty,
                                                        ));
                                                        slice_set.insert((def_bi, def_oi));
                                                        continue;
                                                    }
                                                    worklist.push(stored_v);
                                                    slice_set.insert((def_bi, def_oi));
                                                    continue;
                                                }
                                            }
                                            return Err("borrow-cell-multi-store");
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
                                                return Err("mut-val-nonempty-path");
                                            }
                                            let exclusive_base = !du.term_uses[*base]
                                                && du.uses[*base].iter().all(|loc| {
                                                    *loc == (def_bi, def_oi)
                                                        || slice_set.contains(loc)
                                                });
                                            if !exclusive_base {
                                                return Err("mut-val-not-exclusive");
                                            }
                                            slice_set.insert((def_bi, def_oi));
                                            worklist.push(*base);
                                            continue;
                                        }
                                        OpKind::CellLoad(cell) => {
                                            if cell_mutated_in_place[*cell] {
                                                return Err("cell-load-mutated-in-place");
                                            }
                                            let stores = &cell_stores[*cell];
                                            if stores.len() == 1 {
                                                let (sbi, soi, stored_v) = stores[0];
                                                if !cell_mutated_in_place[*cell]
                                                    && doms.dominates(sbi, bi)
                                                    && (sbi != bi || soi < anchor_oi)
                                                {
                                                    if eq_class_of(
                                                        interns,
                                                        heap,
                                                        func.cells[*cell].ty,
                                                    )
                                                    .is_comparable()
                                                    {
                                                        dep_set.insert(KeyedDep::CellLoad(
                                                            *cell,
                                                            func.cells[*cell].ty,
                                                        ));
                                                        slice_set.insert((def_bi, def_oi));
                                                        continue;
                                                    }
                                                    worklist.push(stored_v);
                                                    slice_set.insert((def_bi, def_oi));
                                                    continue;
                                                }
                                            }
                                            return Err("cell-load-multi-store");
                                        }
                                        _ => {
                                            slice_set.insert((def_bi, def_oi));
                                            def_op.kind.for_each_use(|u| worklist.push(u));
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // External dependency: try pure Switch diamond peeling for non-entry block params first,
            // then comparable value / `&T` deref peeling.
            if let Some(&(pbi, ppos)) = param_block.get(&v) {
                if pbi != RBlockId(0) && !eq_class_of(interns, heap, v_ty).is_comparable() {
                    if let Some(diamond_deps) = peel_pure_switch_diamond(
                        func, interns, doms, &in_loop, &du, facts, pbi, ppos,
                    ) {
                        for dd in diamond_deps {
                            worklist.push(dd);
                        }
                        continue;
                    }
                }
            }

            add_value_or_ref_dep(
                v,
                func,
                interns,
                heap,
                &du,
                doms,
                bi,
                anchor_oi,
                &cell_stores,
                &cell_mutated_in_place,
                &val_mut_locs,
                &mut dep_set,
                &mut worklist,
            )?;
        }

        // Re-check any deferred multi-use values now that sibling uses may have entered `slice_set`.
        let ready: Vec<ValueId> = deferred_multi_use
            .iter()
            .copied()
            .filter(|&dv| {
                !du.term_uses[dv]
                    && du.uses[dv]
                        .iter()
                        .filter(|&&(ub, _)| doms.is_reachable(ub))
                        .all(|&(ub, uo)| slice_set.contains(&(ub, uo)) || is_noop_drop_loc(ub, uo))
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

    if dep_set.len() > MAX_KEYED_DEPS {
        return Err("too-many-deps");
    }

    // Safety check 1: every op in `slice_set` (except anchor, and `el_val` def for InlinePropSet)
    // must have ALL non-noop-drop uses strictly inside `slice_set`. Collect any proven no-op
    // `OpKind::Drop` uses so they are erased when their defining value moves into `miss_bb`.
    let mut noop_drops_to_erase: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let inline_el_def = match site.kind {
        KeyedSiteKind::InlinePropSet { el_val } => du.defs[el_val],
        _ => None,
    };
    for &(sb, so) in &slice_set {
        if (sb, so) == (bi, anchor_oi) || Some((sb, so)) == inline_el_def {
            continue;
        }
        if let Some(res) = func.blocks[sb].op(so).and_then(|o| o.result) {
            if du.term_uses[res] {
                return Err("safety-use-outside-slice");
            }
            for &(ub, uo) in &du.uses[res] {
                if !doms.is_reachable(ub) || slice_set.contains(&(ub, uo)) {
                    continue;
                }
                if is_noop_drop_loc(ub, uo) {
                    noop_drops_to_erase.insert((ub, uo));
                } else {
                    return Err("safety-use-outside-slice");
                }
            }
        }
    }

    // Safety check 2: never sink an op past an external `Move` of one of its operands.
    for &(sb, so) in &slice_set {
        if (sb, so) == (bi, anchor_oi) {
            continue;
        }
        let mut bad_move = false;
        if let Some(sop) = func.blocks[sb].op(so) {
            sop.kind.for_each_use(|u| {
                for &(mb, mo) in &move_locs[u] {
                    if !slice_set.contains(&(mb, mo)) {
                        let strictly_after = doms.dominates(bi, mb) && (mb != bi || mo > anchor_oi);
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

    // Safety check 3: local cells absorbed into `slice_set` have no external stores, and every
    // external dep & `key_val` is defined outside `slice_set` and dominates `(bi, anchor_oi)`.
    for cell in &local_cells_in_slice {
        if cell_stores[*cell]
            .iter()
            .any(|&(sb, so, _)| !slice_set.contains(&(sb, so)))
        {
            return Err("safety-local-cell-external-store");
        }
    }
    let check_dom_outside = |v: ValueId| -> Result<(), &'static str> {
        if let Some((db, do_)) = du.defs[v] {
            if slice_set.contains(&(db, do_)) {
                return Err("safety-dep-inside-slice");
            }
            if !doms.dominates(db, bi) || (db == bi && do_ >= anchor_oi) {
                return Err("safety-dep-no-dom");
            }
        }
        Ok(())
    };
    check_dom_outside(site.key_val)?;
    for dep in &dep_set {
        match *dep {
            KeyedDep::Val(v, _) | KeyedDep::RefDeref(v, _) => check_dom_outside(v)?,
            KeyedDep::CellLoad(_, _) => {}
        }
    }

    // Sort `slice_ops` in topological (RPO block rank, op index) order.
    let mut rpo_rank: IndexVec<RBlockId, usize> =
        IndexVec::from_elem(usize::MAX, func.blocks.len());
    for (rank, &b_id) in doms.rpo.iter().enumerate() {
        rpo_rank[b_id] = rank;
    }
    let mut slice_ops: Vec<(RBlockId, usize)> = slice_set.into_iter().collect();
    slice_ops.sort_by_key(|&(b, o)| (rpo_rank[b], o));

    let has_nested_list = match &site.kind {
        KeyedSiteKind::WrapperCall(wname) => keyed_wrappers
            .get(wname)
            .is_some_and(|w| w.calls_nested_list),
        _ => false,
    } || (!calls_nested.is_empty()
        && slice_ops.iter().any(|&(sb, so)| {
            func.blocks[sb].op(so).is_some_and(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        semantic: CallSemantic::Ordinary,
                        ..
                    } if interns.str(*link_name).is_some_and(|c| calls_nested.contains(c))
                )
            })
        }));

    // Ensure `slice_ops` actually does memo-worthy work (JSX/wrapper call/ObjLit).
    let _ = items;

    Ok(PlannedKeyedSite {
        anchor_block: bi,
        anchor_oi,
        anchor_is_invoke: site.is_invoke,
        kind: site.kind,
        out_val: site.out_val,
        out_ty: site.out_ty,
        key_val: site.key_val,
        slice_ops,
        noop_drops_to_erase: noop_drops_to_erase.into_iter().collect(),
        deps: dep_set.into_iter().collect(),
        has_nested_list,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "resolves an external keyed-site dependency into Val, CellLoad, RefDeref, or peeled sub-values"
)]
fn add_value_or_ref_dep(
    v: ValueId,
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    du: &DefsAndUses,
    doms: &Dominators,
    bi: RBlockId,
    anchor_oi: usize,
    cell_stores: &IndexVec<CellId, Vec<(RBlockId, usize, ValueId)>>,
    cell_mutated_in_place: &IndexVec<CellId, bool>,
    val_mut_locs: &IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    dep_set: &mut BTreeSet<KeyedDep>,
    worklist: &mut Vec<ValueId>,
) -> Result<(), &'static str> {
    if super::common::val_mutated_after_anchor(func, du, v, &val_mut_locs[v], bi, anchor_oi) {
        return Err("ext-dep-val-mutated");
    }
    let types = &interns.types;
    let v_ty = func.values[v].ty;

    if eq_class_of(interns, heap, v_ty).is_comparable() {
        dep_set.insert(KeyedDep::Val(v, v_ty));
        return Ok(());
    }
    if !val_mut_locs[v].is_empty() {
        return Err("ext-dep-mutated-val-incomparable");
    }

    // Peel transparent/copy/view/slice/cell wrappers.
    if let Some((db, do_)) = du.defs[v] {
        if doms.dominates(db, bi) && (db != bi || do_ < anchor_oi) {
            if let Some(dop) = func.blocks[db].op(do_) {
                match &dop.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => {
                        worklist.push(*s);
                        return Ok(());
                    }
                    OpKind::BorrowView {
                        root: Root::Value(base),
                        path,
                        mutable: false,
                    }
                    | OpKind::RawView {
                        root: Root::Value(base),
                        path,
                        mutable: false,
                    } if path.is_empty() => {
                        worklist.push(*base);
                        return Ok(());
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
                    } if path.is_empty()
                        && !cell_mutated_in_place[*cell]
                        && cell_stores[*cell].len() == 1 =>
                    {
                        let (sbi, soi, sv) = cell_stores[*cell][0];
                        if doms.dominates(sbi, bi) && (sbi != bi || soi < anchor_oi) {
                            if eq_class_of(interns, heap, func.cells[*cell].ty).is_comparable() {
                                dep_set.insert(KeyedDep::CellLoad(*cell, func.cells[*cell].ty));
                            } else {
                                worklist.push(sv);
                            }
                            return Ok(());
                        }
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
                        return Ok(());
                    }
                    OpKind::Aggregate { fields, .. } => {
                        for &f in fields {
                            if !types.is_zst(func.values[f].ty) {
                                worklist.push(f);
                            }
                        }
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }
    }

    // Reference / raw pointer to a comparable pointee (`&String`, `&Item`, `&Vec<u32>`, `&u32`,
    // `&Status`, `&Option<String>`, `&Callback`, etc.): dereference at check time with zero clone!
    if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        types.get(types.peeled(v_ty)).map(|d| &d.kind)
    {
        let pty = *pointee;
        if eq_class_of(interns, heap, pty).is_comparable() {
            dep_set.insert(KeyedDep::RefDeref(v, pty));
            return Ok(());
        }
    }

    Err("ext-dep-incomparable")
}

/// Checks if block parameter `(join_bb, param_pos)` is the output of a pure `Switch` diamond
/// (`split_bb = idom[join_bb] -> { pure arms } -> join_bb`), returning the `Switch` scrutinee plus
/// any non-constant free values read inside the pure arms.
#[expect(
    clippy::too_many_arguments,
    reason = "verifies SESE pure Switch diamond and collects its scrutinee plus free inputs"
)]
fn peel_pure_switch_diamond(
    func: &Func,
    interns: &Interns,
    doms: &Dominators,
    in_loop: &[bool],
    du: &DefsAndUses,
    facts: &ProgramReactFacts,
    join_bb: RBlockId,
    param_pos: usize,
) -> Option<Vec<ValueId>> {
    let split_bb = doms.idom[join_bb]?;
    if split_bb == join_bb || in_loop[split_bb.0 as usize] != in_loop[join_bb.0 as usize] {
        return None;
    }
    let RTerm::Switch { scrut, .. } = &func.blocks[split_bb].term else {
        return None;
    };

    // Collect every block reachable from `split_bb`'s successors without crossing `join_bb`.
    let mut diamond_blocks: BTreeSet<RBlockId> = BTreeSet::new();
    let mut work: Vec<RBlockId> = Vec::new();
    func.blocks[split_bb].term.for_each_target(|t| {
        if t.block != join_bb && diamond_blocks.insert(t.block) {
            work.push(t.block);
        }
    });
    while let Some(b) = work.pop() {
        if diamond_blocks.len() > 8 || !doms.dominates(split_bb, b) {
            return None;
        }
        match &func.blocks[b].term {
            RTerm::Goto(t) => {
                if t.block != join_bb && diamond_blocks.insert(t.block) {
                    work.push(t.block);
                }
            }
            RTerm::Switch { .. } => {
                func.blocks[b].term.for_each_target(|t| {
                    if t.block != join_bb && diamond_blocks.insert(t.block) {
                        work.push(t.block);
                    }
                });
            }
            _ => return None,
        }
    }

    // Verify every reachable predecessor of `join_bb` is either `split_bb` or in `diamond_blocks`.
    for &pred in &doms.preds[join_bb] {
        if doms.is_reachable(pred) && pred != split_bb && !diamond_blocks.contains(&pred) {
            return None;
        }
    }

    // Verify all ops inside `diamond_blocks` are pure and collect external values flowing into
    // `join_bb.params[param_pos]` or nested switches.
    let mut free_deps: Vec<ValueId> = vec![*scrut];
    for &b in &diamond_blocks {
        for op in &func.blocks[b].plain_ops {
            if !op_is_keyed_absorbable(op, func, interns, facts) {
                return None;
            }
            op.kind.for_each_use(|u| {
                let inside = du.defs[u].is_some_and(|(ub, _)| diamond_blocks.contains(&ub));
                if !inside && !is_const_or_leaf(func, interns, du, u) {
                    free_deps.push(u);
                }
            });
        }
        if let RTerm::Switch { scrut: s2, .. } = &func.blocks[b].term {
            let inside = du.defs[*s2].is_some_and(|(ub, _)| diamond_blocks.contains(&ub));
            if !inside && !is_const_or_leaf(func, interns, du, *s2) {
                free_deps.push(*s2);
            }
        }
        func.blocks[b].term.for_each_target(|t| {
            if t.block == join_bb {
                if let Some(&arg) = t.args.get(param_pos) {
                    let inside = du.defs[arg].is_some_and(|(ub, _)| diamond_blocks.contains(&ub));
                    if !inside && !is_const_or_leaf(func, interns, du, arg) {
                        free_deps.push(arg);
                    }
                }
            }
        });
    }
    func.blocks[split_bb].term.for_each_target(|t| {
        if t.block == join_bb {
            if let Some(&arg) = t.args.get(param_pos) {
                if !is_const_or_leaf(func, interns, du, arg) {
                    free_deps.push(arg);
                }
            }
        }
    });

    Some(free_deps)
}

fn is_const_or_leaf(func: &Func, interns: &Interns, du: &DefsAndUses, v: ValueId) -> bool {
    du.defs[v].is_some_and(|(b, o)| {
        func.blocks[b]
            .op(o)
            .is_some_and(|op| is_zero_cost_leaf_op(op, interns))
    })
}

fn is_zero_cost_leaf_op(op: &Op, interns: &Interns) -> bool {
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

fn is_valid_map_key_ty(interns: &Interns, heap: &HeapPlan, ty: TypeId) -> bool {
    let mut cur = ty;
    for _ in 0..4 {
        match eq_class_of(interns, heap, cur) {
            EqClass::ScalarEq
            | EqClass::FloatEq
            | EqClass::HandleStrictEq
            | EqClass::NativeString => return true,
            _ => {
                if let Some((_, inner)) = single_non_zst_field(&interns.types, cur) {
                    if inner != cur {
                        cur = inner;
                        continue;
                    }
                }
                return false;
            }
        }
    }
    false
}

fn find_innermost_loop_containing(
    cfg: &Cfg,
    target: RBlockId,
) -> Option<(RBlockId, BTreeSet<RBlockId>)> {
    let mut best: Option<(RBlockId, BTreeSet<RBlockId>)> = None;
    for (bi, _) in cfg.doms.preds.iter_enumerated() {
        if !cfg.doms.is_reachable(bi) {
            continue;
        }
        let has_backedge = cfg.reachable_preds(bi).any(|p| cfg.doms.dominates(bi, p));
        if !has_backedge {
            continue;
        }
        let lset = cfg.natural_loop(bi);
        if lset.contains(&target) {
            let replace = best
                .as_ref()
                .is_none_or(|(_, prev)| lset.len() < prev.len());
            if replace {
                best = Some((bi, lset));
            }
        }
    }
    best
}

fn op_is_keyed_absorbable(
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
            if is_memo_cache_alloc(op, interns).is_some() || is_direct_react_hook_call(op, interns)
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
                        | HostIntrinsic::BoxNew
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

// =================================================================================================
// Phase 3: Keyed Element Site JIR-R Emission
// =================================================================================================

fn apply_planned_keyed_sites(
    candidate: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    sites: &[PlannedKeyedSite],
) -> Option<()> {
    let orig_plain_len: IndexVec<RBlockId, usize> =
        candidate.blocks.iter().map(|b| b.plain_ops.len()).collect();

    // Remove every absorbed op from its original block and store in `extracted`.
    let mut removed_by_block: BTreeMap<RBlockId, BTreeSet<usize>> = BTreeMap::new();
    let mut anchor_by_block: BTreeMap<RBlockId, Vec<usize>> = BTreeMap::new();
    for (idx, s) in sites.iter().enumerate() {
        for &(sb, so) in &s.slice_ops {
            removed_by_block.entry(sb).or_default().insert(so);
        }
        for &(db, do_) in &s.noop_drops_to_erase {
            removed_by_block.entry(db).or_default().insert(do_);
        }
        anchor_by_block.entry(s.anchor_block).or_default().push(idx);
    }
    for list in anchor_by_block.values_mut() {
        list.sort_by_key(|&idx| sites[idx].anchor_oi);
    }

    let mut extracted: BTreeMap<(RBlockId, usize), ExtractedOp> = BTreeMap::new();
    for (&b_id, rem_set) in &removed_by_block {
        let orig_len = orig_plain_len[b_id];
        let old_ops = std::mem::take(&mut candidate.blocks[b_id].plain_ops);
        let mut kept_ops = Vec::with_capacity(old_ops.len());
        for (oi, op) in old_ops.into_iter().enumerate() {
            if rem_set.contains(&oi) {
                extracted.insert((b_id, oi), ExtractedOp::Plain(op));
            } else {
                kept_ops.push(op);
            }
        }
        candidate.blocks[b_id].plain_ops = kept_ops;

        if rem_set.contains(&orig_len) {
            let old_term = std::mem::replace(&mut candidate.blocks[b_id].term, RTerm::Unreachable);
            if let RTerm::Invoke { op, normal, unwind } = old_term {
                extracted.insert((b_id, orig_len), ExtractedOp::Invoke { op, unwind });
                candidate.blocks[b_id].term = RTerm::Goto(normal);
            } else {
                candidate.blocks[b_id].term = old_term;
                return None;
            }
        }
    }

    // Track `out_val -> join_param` substitutions; for `InlinePropSet`, only rewrite uses
    // strictly after the site (in `join_bb` and blocks dominated by it), while for other sites
    // `out_val` is only defined inside `miss_bb` so rewriting all external uses is exact.
    let mut global_val_subst: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut post_site_subst: Vec<(RBlockId, ValueId, ValueId)> = Vec::new();
    let mut protected_miss_blocks: BTreeSet<RBlockId> = BTreeSet::new();

    for (orig_bb, site_indices) in anchor_by_block {
        let rem_set = removed_by_block.get(&orig_bb);
        let old_kept = std::mem::take(&mut candidate.blocks[orig_bb].plain_ops);
        let orig_term = std::mem::replace(&mut candidate.blocks[orig_bb].term, RTerm::Unreachable);

        let mut kept_with_orig_oi: Vec<(usize, Op)> = Vec::with_capacity(old_kept.len());
        let mut kept_iter = old_kept.into_iter();
        for oi in 0..orig_plain_len[orig_bb] {
            if rem_set.is_some_and(|r| r.contains(&oi)) {
                continue;
            }
            kept_with_orig_oi.push((oi, kept_iter.next()?));
        }

        let mut cur_bb = orig_bb;
        let mut kept_cursor = 0usize;
        for &s_idx in &site_indices {
            let site = &sites[s_idx];
            while kept_cursor < kept_with_orig_oi.len()
                && kept_with_orig_oi[kept_cursor].0 < site.anchor_oi
            {
                candidate.blocks[cur_bb]
                    .plain_ops
                    .push(kept_with_orig_oi[kept_cursor].1.clone());
                kept_cursor += 1;
            }

            let mut memo_ops: Vec<ExtractedOp> = Vec::with_capacity(site.slice_ops.len());
            for &(sb, so) in &site.slice_ops {
                memo_ops.push(extracted.remove(&(sb, so))?);
            }
            let origin = memo_ops.last().map_or(OriginId(0), ExtractedOp::origin);
            let is_last_invoke = site.anchor_is_invoke && s_idx == *site_indices.last()?;
            let join_goto = if is_last_invoke {
                match &orig_term {
                    RTerm::Goto(t) => Some(t.clone()),
                    _ => return None,
                }
            } else {
                None
            };

            let (join_bb, join_param, miss_blocks) = emit_keyed_site_cfg(
                candidate, interns, heap, ids, cur_bb, site, memo_ops, join_goto, origin,
            )?;
            protected_miss_blocks.extend(miss_blocks);

            if matches!(site.kind, KeyedSiteKind::InlinePropSet { .. }) {
                post_site_subst.push((join_bb, site.out_val, join_param));
            } else {
                global_val_subst.insert(site.out_val, join_param);
            }
            cur_bb = join_bb;
        }

        while kept_cursor < kept_with_orig_oi.len() {
            candidate.blocks[cur_bb]
                .plain_ops
                .push(kept_with_orig_oi[kept_cursor].1.clone());
            kept_cursor += 1;
        }
        let last_was_invoke = site_indices
            .last()
            .is_some_and(|&i| sites[i].anchor_is_invoke);
        if !last_was_invoke {
            candidate.blocks[cur_bb].term = orig_term;
        }
    }

    // Apply global substitutions outside miss/store blocks of each site.
    if !global_val_subst.is_empty() {
        for (bi, blk) in candidate.blocks.iter_enumerated_mut() {
            if protected_miss_blocks.contains(&bi) {
                continue;
            }
            for op in &mut blk.plain_ops {
                op.kind.visit_values_mut(|v| {
                    if let Some(&rep) = global_val_subst.get(v) {
                        *v = rep;
                    }
                });
            }
            if let Some(inv) = blk.invoke_op_mut() {
                inv.visit_values_mut(|v| {
                    if let Some(&rep) = global_val_subst.get(v) {
                        *v = rep;
                    }
                });
            }
            blk.term.visit_values_mut(|v| {
                if let Some(&rep) = global_val_subst.get(v) {
                    *v = rep;
                }
            });
        }
    }

    // Apply post-site substitutions for `InlinePropSet` sites only in blocks dominated by
    // `join_bb` (where `join_param` is in scope!).
    if !post_site_subst.is_empty() {
        let doms = Dominators::of(candidate);
        for (join_bb, old_v, new_v) in post_site_subst {
            for (bi, blk) in candidate.blocks.iter_enumerated_mut() {
                if !doms.is_reachable(bi) || !doms.dominates(join_bb, bi) {
                    continue;
                }
                for op in &mut blk.plain_ops {
                    op.kind.visit_values_mut(|v| {
                        if *v == old_v {
                            *v = new_v;
                        }
                    });
                }
                if let Some(inv) = blk.invoke_op_mut() {
                    inv.visit_values_mut(|v| {
                        if *v == old_v {
                            *v = new_v;
                        }
                    });
                }
                blk.term.visit_values_mut(|v| {
                    if *v == old_v {
                        *v = new_v;
                    }
                });
            }
        }
    }

    Some(())
}

impl ExtractedOp {
    fn origin(&self) -> OriginId {
        match self {
            Self::Plain(op) => op.origin,
            Self::Invoke { op, .. } => op.origin,
        }
    }
}

/// Emits a JS primitive `Map` key value from `key_val` (`NativeString` -> `.s`, 1-field wrapper
/// unwrapped, scalar/JsValue copied directly).
fn emit_map_key(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    bb: RBlockId,
    mut v: ValueId,
    origin: OriginId,
) -> Option<ValueId> {
    let types = &interns.types;
    for _ in 0..4 {
        let ty = func.values[v].ty;
        match eq_class_of(interns, heap, ty) {
            EqClass::ScalarEq | EqClass::FloatEq | EqClass::HandleStrictEq => {
                let c = func.push_value(ty, Carrier::Baseline, origin);
                func.blocks[bb].plain_ops.push(Op {
                    result: Some(c),
                    origin,
                    kind: OpKind::Copy(v),
                });
                return Some(c);
            }
            EqClass::NativeString => {
                let s_ty = match types.get(types.peeled(ty)).map(|d| &d.kind) {
                    Some(TypeKind::Adt {
                        kind: AdtKind::Struct { fields, .. },
                        ..
                    }) => fields.first().map(|f| f.ty),
                    _ => None,
                }
                .or_else(|| {
                    types
                        .get(types.peeled(ty))
                        .and_then(|d| d.js.fields.first().map(|f| f.ty))
                })?;
                let s_val = func.push_value(s_ty, Carrier::Baseline, origin);
                func.blocks[bb].plain_ops.push(Op {
                    result: Some(s_val),
                    origin,
                    kind: OpKind::Field {
                        base: v,
                        variant: None,
                        field: 0,
                    },
                });
                return Some(s_val);
            }
            _ => {
                let (fi, inner_ty) = single_non_zst_field(types, ty)?;
                let inner = func.push_value(inner_ty, Carrier::Baseline, origin);
                func.blocks[bb].plain_ops.push(Op {
                    result: Some(inner),
                    origin,
                    kind: OpKind::Field {
                        base: v,
                        variant: None,
                        field: fi,
                    },
                });
                v = inner;
            }
        }
    }
    None
}

/// Materializes one `KeyedDep` in `bb` into `(dep_val, dep_ty)`, projecting `NativeString` to its
/// immutable JS string primitive `.s` so hits do 1 `===` with zero allocation.
fn materialize_keyed_dep(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    bb: RBlockId,
    dep: &KeyedDep,
    origin: OriginId,
) -> Option<(ValueId, TypeId)> {
    let types = &interns.types;
    let (raw_v, raw_ty) = match *dep {
        KeyedDep::Val(v, ty) => (v, ty),
        KeyedDep::CellLoad(cell, ty) => {
            let loaded = func.push_value(ty, Carrier::Baseline, origin);
            func.blocks[bb].plain_ops.push(Op {
                result: Some(loaded),
                origin,
                kind: OpKind::CellLoad(cell),
            });
            (loaded, ty)
        }
        KeyedDep::RefDeref(ptr, pty) => {
            let derefed = func.push_value(pty, Carrier::Baseline, origin);
            func.blocks[bb].plain_ops.push(Op {
                result: Some(derefed),
                origin,
                kind: OpKind::Deref(ptr),
            });
            (derefed, pty)
        }
    };

    // Project `NativeString` to its immutable JS string field `.s` (field 0)!
    if eq_class_of(interns, heap, raw_ty) == EqClass::NativeString {
        let s_ty = match types.get(types.peeled(raw_ty)).map(|d| &d.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            }) => fields.first().map(|f| f.ty),
            _ => None,
        }
        .or_else(|| {
            types
                .get(types.peeled(raw_ty))
                .and_then(|d| d.js.fields.first().map(|f| f.ty))
        });
        if let Some(s_ty) = s_ty {
            if is_direct_strict_eq_slot_ty(types, s_ty) {
                let s_val = func.push_value(s_ty, Carrier::Baseline, origin);
                func.blocks[bb].plain_ops.push(Op {
                    result: Some(s_val),
                    origin,
                    kind: OpKind::Field {
                        base: raw_v,
                        variant: None,
                        field: 0,
                    },
                });
                return Some((s_val, s_ty));
            }
        }
    }

    Some((raw_v, raw_ty))
}

#[expect(
    clippy::too_many_arguments,
    reason = "emits full per-key Map lookup, structural dep compare chain, UseAfterMove-safe miss chain, nested child handoff, and join block"
)]
fn emit_keyed_site_cfg(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    cur_bb: RBlockId,
    site: &PlannedKeyedSite,
    memo_ops: Vec<ExtractedOp>,
    join_goto: Option<BlockTarget>,
    origin: OriginId,
) -> Option<(RBlockId, ValueId, Vec<RBlockId>)> {
    let types = &interns.types;

    // 1. Materialize primitive Map key & all deps in `cur_bb` before checking active cache frame.
    let map_key = emit_map_key(func, interns, heap, cur_bb, site.key_val, origin)?;
    let mut mat_deps: Vec<(ValueId, TypeId)> = Vec::with_capacity(site.deps.len());
    for dep in &site.deps {
        mat_deps.push(materialize_keyed_dep(
            func, interns, heap, cur_bb, dep, origin,
        )?);
    }

    // 2. Read active cache frame `frame = $kc[0]` (`[prev_map, next_map]` or `undefined`).
    let kc_cell = emit_keyed_stack_cell(func, cur_bb, ids, origin);
    let frame = emit_slot_get(func, cur_bb, ids, kc_cell, 0, origin);
    let no_frame = emit_is_undefined(func, cur_bb, ids, frame, origin);
    let undef_entry = emit_undefined(func, cur_bb, ids, origin);

    let lookup_bb = push_empty_block(func);
    let hit_bb = push_empty_block(func);
    let miss_bb = push_empty_block(func);
    let prev_entry_param = func.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    func.blocks[miss_bb].params.push(prev_entry_param);
    let join_bb = push_empty_block(func);
    let join_param = func.push_value(site.out_ty, Carrier::Baseline, origin);
    func.blocks[join_bb].params.push(join_param);
    if let Some(target) = join_goto {
        func.blocks[join_bb].term = RTerm::Goto(target);
    }

    // If `no_frame` -> jump straight to `miss_bb(undefined)`.
    func.blocks[cur_bb].term = RTerm::Switch {
        scrut: no_frame,
        scrut_ty: ids.base.bool_ty,
        cases: vec![BlockTarget {
            block: miss_bb,
            args: vec![undef_entry],
        }]
        .into_iter()
        .map(|target| crate::jir::repr::SwitchCase { value: 1, target })
        .collect(),
        default: BlockTarget::bare(lookup_bb),
    };

    // 3. In `lookup_bb`: read `prev_map = frame[0]`, `next_map = frame[1]`.
    let prev_map = emit_slot_get(func, lookup_bb, ids, frame, 0, origin);
    let next_map_hit = emit_slot_get(func, lookup_bb, ids, frame, 1, origin);
    let no_prev_map = emit_is_undefined(func, lookup_bb, ids, prev_map, origin);
    let get_bb = push_empty_block(func);
    func.blocks[lookup_bb].term = RTerm::Switch {
        scrut: no_prev_map,
        scrut_ty: ids.base.bool_ty,
        cases: vec![crate::jir::repr::SwitchCase {
            value: 1,
            target: BlockTarget {
                block: miss_bb,
                args: vec![undef_entry],
            },
        }],
        default: BlockTarget::bare(get_bb),
    };

    // 4. In `get_bb`: `prev_entry = prev_map.get(map_key)`.
    let prev_entry = emit_map_get(func, get_bb, ids, prev_map, map_key, origin);
    let entry_undef = emit_is_undefined(func, get_bb, ids, prev_entry, origin);
    let first_cmp_bb = if mat_deps.is_empty() {
        hit_bb
    } else {
        push_empty_block(func)
    };
    func.blocks[get_bb].term = RTerm::Switch {
        scrut: entry_undef,
        scrut_ty: ids.base.bool_ty,
        cases: vec![crate::jir::repr::SwitchCase {
            value: 1,
            target: BlockTarget {
                block: miss_bb,
                args: vec![undef_entry],
            },
        }],
        default: BlockTarget::bare(first_cmp_bb),
    };

    // 5. Compare each dep against `prev_entry[1 + j]`. On mismatch, jump to `miss_bb(prev_entry)`
    //    so nested list sites reuse `prev_entry[1 + k]` (`inner_slot_box`)!
    if !mat_deps.is_empty() {
        let mismatch_bb = push_empty_block(func);
        func.blocks[mismatch_bb].term = RTerm::Goto(BlockTarget {
            block: miss_bb,
            args: vec![prev_entry],
        });

        let mut chk_bb = first_cmp_bb;
        for (j, &(dv, dty)) in mat_deps.iter().enumerate() {
            let next_ok = if j + 1 < mat_deps.len() {
                push_empty_block(func)
            } else {
                hit_bb
            };
            let prev_dep_raw = emit_slot_get(func, chk_bb, ids, prev_entry, 1 + j as u32, origin);
            if is_direct_strict_eq_slot_ty(types, dty) {
                let eq = emit_strict_eq(func, chk_bb, ids, prev_dep_raw, dv, origin);
                emit_branch_bool(func, chk_bb, ids, eq, next_ok, mismatch_bb);
            } else {
                let prev_dep_val = emit_raw_from_js(func, chk_bb, ids, prev_dep_raw, dty, origin);
                if !emit_structural_eq(
                    func,
                    interns,
                    heap,
                    ids,
                    chk_bb,
                    dty,
                    prev_dep_val,
                    dv,
                    next_ok,
                    mismatch_bb,
                    origin,
                ) {
                    return None;
                }
            }
            chk_bb = next_ok;
        }
    }

    // 6. `hit_bb`: reuse `prev_entry[0]` and carry `prev_entry` forward into `next_map`!
    let cached_raw = emit_slot_get(func, hit_bb, ids, prev_entry, 0, origin);
    let cached_el = emit_read_typed(func, hit_bb, ids, cached_raw, site.out_ty, origin);
    emit_map_set(func, hit_bb, ids, next_map_hit, map_key, prev_entry, origin);
    func.blocks[hit_bb].term = RTerm::Goto(BlockTarget {
        block: join_bb,
        args: vec![cached_el],
    });

    // 7. `miss_bb(prev_entry_param)`: save key & all deps BEFORE running `memo_ops` so any
    //    `OpKind::Move` inside `memo_ops` cannot cause `UseAfterMove`!
    let mut miss_blocks: Vec<RBlockId> = vec![miss_bb];
    let saved_key = func.push_value(func.values[map_key].ty, Carrier::Baseline, origin);
    func.blocks[miss_bb].plain_ops.push(Op {
        result: Some(saved_key),
        origin,
        kind: OpKind::Copy(map_key),
    });
    let mut saved_deps: Vec<ValueId> = Vec::with_capacity(mat_deps.len());
    for &(dv, dty) in &mat_deps {
        let sv = if is_direct_strict_eq_slot_ty(types, dty) {
            let c = func.push_value(dty, Carrier::Baseline, origin);
            func.blocks[miss_bb].plain_ops.push(Op {
                result: Some(c),
                origin,
                kind: OpKind::Copy(dv),
            });
            c
        } else {
            emit_raw_to_js(func, miss_bb, ids, dv, origin)
        };
        saved_deps.push(sv);
    }

    // For nested list sites (`ListNested` -> `Group`), extract or allocate `inner_slot_box`,
    // save `$kc[0]`/`$kc[1]`, isolate `$kc[0] = undefined`, and hand `inner_slot_box` via `$kc[1]`.
    let (run_bb, nested_ctx) = if site.has_nested_list {
        let inner_slot_idx = 1 + mat_deps.len() as u32;
        let pe_is_undef = emit_is_undefined(func, miss_bb, ids, prev_entry_param, origin);
        let alloc_box_bb = push_empty_block(func);
        let reuse_box_bb = push_empty_block(func);
        let run_nested_bb = push_empty_block(func);
        let inner_box_param = func.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
        func.blocks[run_nested_bb].params.push(inner_box_param);
        miss_blocks.extend([alloc_box_bb, reuse_box_bb, run_nested_bb]);
        emit_branch_bool(func, miss_bb, ids, pe_is_undef, alloc_box_bb, reuse_box_bb);

        let u0 = emit_undefined(func, alloc_box_bb, ids, origin);
        let fresh_box = emit_arr_lit(func, alloc_box_bb, ids, vec![u0, u0, u0], origin);
        func.blocks[alloc_box_bb].term = RTerm::Goto(BlockTarget {
            block: run_nested_bb,
            args: vec![fresh_box],
        });

        let reused_box = emit_slot_get(
            func,
            reuse_box_bb,
            ids,
            prev_entry_param,
            inner_slot_idx,
            origin,
        );
        func.blocks[reuse_box_bb].term = RTerm::Goto(BlockTarget {
            block: run_nested_bb,
            args: vec![reused_box],
        });

        let saved_kc1 = emit_slot_get(func, run_nested_bb, ids, kc_cell, 1, origin);
        let u_clear = emit_undefined(func, run_nested_bb, ids, origin);
        emit_slot_set(func, run_nested_bb, ids, kc_cell, 0, u_clear, origin);
        emit_slot_set(
            func,
            run_nested_bb,
            ids,
            kc_cell,
            1,
            inner_box_param,
            origin,
        );
        (run_nested_bb, Some((inner_box_param, saved_kc1)))
    } else {
        (miss_bb, None)
    };

    // Emit `memo_ops` chain; if `nested_ctx.is_some()`, restore `$kc[0]`/`$kc[1]` on every unwind!
    let mut cur_run = run_bb;
    for item in memo_ops {
        match item {
            ExtractedOp::Plain(op) => {
                func.blocks[cur_run].plain_ops.push(op);
            }
            ExtractedOp::Invoke { op, unwind } => {
                let next_bb = push_empty_block(func);
                miss_blocks.push(next_bb);
                let eff_unwind = if let Some((_, saved_kc1)) = nested_ctx {
                    let tramp = push_empty_block(func);
                    miss_blocks.push(tramp);
                    emit_slot_set(func, tramp, ids, kc_cell, 0, frame, origin);
                    emit_slot_set(func, tramp, ids, kc_cell, 1, saved_kc1, origin);
                    func.blocks[tramp].term = RTerm::Goto(unwind);
                    BlockTarget::bare(tramp)
                } else {
                    unwind
                };
                func.blocks[cur_run].term = RTerm::Invoke {
                    op,
                    normal: BlockTarget::bare(next_bb),
                    unwind: eff_unwind,
                };
                cur_run = next_bb;
            }
        }
    }

    // Restore `$kc[0]` and `$kc[1]` on normal return if nested.
    if let Some((_, saved_kc1)) = nested_ctx {
        emit_slot_set(func, cur_run, ids, kc_cell, 0, frame, origin);
        emit_slot_set(func, cur_run, ids, kc_cell, 1, saved_kc1, origin);
    }

    // Copy output value before storing into `next_map` (only when `frame !== undefined`).
    let fresh_out = func.push_value(site.out_ty, Carrier::Baseline, origin);
    func.blocks[cur_run].plain_ops.push(Op {
        result: Some(fresh_out),
        origin,
        kind: OpKind::Copy(site.out_val),
    });

    let write_bb = push_empty_block(func);
    let skip_write_bb = push_empty_block(func);
    miss_blocks.extend([write_bb, skip_write_bb]);
    emit_branch_bool(func, cur_run, ids, no_frame, skip_write_bb, write_bb);

    func.blocks[skip_write_bb].term = RTerm::Goto(BlockTarget {
        block: join_bb,
        args: vec![fresh_out],
    });

    let mut entry_elems: Vec<ValueId> =
        Vec::with_capacity(1 + saved_deps.len() + usize::from(nested_ctx.is_some()));
    entry_elems.push(fresh_out);
    entry_elems.extend(saved_deps);
    if let Some((inner_box, _)) = nested_ctx {
        entry_elems.push(inner_box);
    }
    let new_entry = emit_arr_lit(func, write_bb, ids, entry_elems, origin);
    let next_map_s = emit_slot_get(func, write_bb, ids, frame, 1, origin);
    emit_map_set(
        func, write_bb, ids, next_map_s, saved_key, new_entry, origin,
    );
    func.blocks[write_bb].term = RTerm::Goto(BlockTarget {
        block: join_bb,
        args: vec![fresh_out],
    });

    Some((join_bb, join_param, miss_blocks))
}

// =================================================================================================
// Phase 4: Nested List Component (`Group`) Instrumentation
// =================================================================================================

#[expect(
    clippy::too_many_lines,
    reason = "synthesizes child slot-box pop, inner Map push/pop, Vec<Element> retention, and outer Element reuse"
)]
fn apply_nested_list_component(
    candidate: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    plan: &NestedListPlan,
) -> Option<()> {
    let origin = candidate.blocks[plan.list_call_block]
        .op(plan.list_call_oi)
        .map_or(OriginId(0), |o| o.origin);
    let ret_ty = candidate.sig.result;

    // 1. At the start of entry block `RBlockId(0)`, pop `slot_box = $kc[1]` and clear `$kc[1]`.
    let entry_old_ops = std::mem::take(&mut candidate.blocks[RBlockId(0)].plain_ops);
    let kc_cell = emit_keyed_stack_cell(candidate, RBlockId(0), ids, origin);
    let slot_box = emit_slot_get(candidate, RBlockId(0), ids, kc_cell, 1, origin);
    let u_clear = emit_undefined(candidate, RBlockId(0), ids, origin);
    emit_slot_set(candidate, RBlockId(0), ids, kc_cell, 1, u_clear, origin);
    let has_no_box = emit_is_undefined(candidate, RBlockId(0), ids, slot_box, origin);
    let entry_prefix_len = candidate.blocks[RBlockId(0)].plain_ops.len();
    candidate.blocks[RBlockId(0)]
        .plain_ops
        .extend(entry_old_ops);

    let lc_bb = plan.list_call_block;
    let lc_oi = if lc_bb == RBlockId(0) {
        plan.list_call_oi + entry_prefix_len
    } else {
        plan.list_call_oi
    };

    // 2. Split `lc_bb` right before `lc_oi`: push `$kc[0] = [slot_box[0], next_map]` when
    //    `!has_no_box`, run `lc_op`, then restore `$kc[0]`, commit `slot_box[0] = next_map`, and
    //    check if `vec_val == slot_box[1]` && all `extra_deps == slot_box[3..]` -> early return
    //    `slot_box[2]`!
    let mut before_ops = std::mem::take(&mut candidate.blocks[lc_bb].plain_ops);
    let (lc_extracted, after_ops, orig_term) = if plan.list_call_is_invoke {
        let old_term = std::mem::replace(&mut candidate.blocks[lc_bb].term, RTerm::Unreachable);
        let RTerm::Invoke { op, normal, unwind } = old_term else {
            return None;
        };
        (
            ExtractedOp::Invoke { op, unwind },
            Vec::new(),
            RTerm::Goto(normal),
        )
    } else {
        let after = before_ops.split_off(lc_oi + 1);
        let lc_op = before_ops.pop()?;
        let old_term = std::mem::replace(&mut candidate.blocks[lc_bb].term, RTerm::Unreachable);
        (ExtractedOp::Plain(lc_op), after, old_term)
    };
    candidate.blocks[lc_bb].plain_ops = before_ops;

    let saved_kc0 = emit_slot_get(candidate, lc_bb, ids, kc_cell, 0, origin);
    let push_bb = push_empty_block(candidate);
    let run_bb = push_empty_block(candidate);
    let next_map_param = candidate.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    candidate.blocks[run_bb].params.push(next_map_param);
    let u_nomap = emit_undefined(candidate, lc_bb, ids, origin);
    candidate.blocks[lc_bb].term = RTerm::Switch {
        scrut: has_no_box,
        scrut_ty: ids.base.bool_ty,
        cases: vec![crate::jir::repr::SwitchCase {
            value: 1,
            target: BlockTarget {
                block: run_bb,
                args: vec![u_nomap],
            },
        }],
        default: BlockTarget::bare(push_bb),
    };

    let prev_map = emit_slot_get(candidate, push_bb, ids, slot_box, 0, origin);
    let fresh_next_map = emit_map_new(candidate, push_bb, ids, origin);
    let frame = emit_arr_lit(
        candidate,
        push_bb,
        ids,
        vec![prev_map, fresh_next_map],
        origin,
    );
    emit_slot_set(candidate, push_bb, ids, kc_cell, 0, frame, origin);
    candidate.blocks[push_bb].term = RTerm::Goto(BlockTarget {
        block: run_bb,
        args: vec![fresh_next_map],
    });

    // Emit `lc_extracted` in `run_bb` -> lands in `post_lc_bb`.
    let post_lc_bb = push_empty_block(candidate);
    match lc_extracted {
        ExtractedOp::Plain(op) => {
            candidate.blocks[run_bb].plain_ops.push(op);
            candidate.blocks[run_bb].term = RTerm::Goto(BlockTarget::bare(post_lc_bb));
        }
        ExtractedOp::Invoke { op, unwind } => {
            let tramp = push_empty_block(candidate);
            emit_slot_set(candidate, tramp, ids, kc_cell, 0, saved_kc0, origin);
            candidate.blocks[tramp].term = RTerm::Goto(unwind);
            candidate.blocks[run_bb].term = RTerm::Invoke {
                op,
                normal: BlockTarget::bare(post_lc_bb),
                unwind: BlockTarget::bare(tramp),
            };
        }
    }

    // In `post_lc_bb`: restore `$kc[0] = saved_kc0`. If `has_no_box`, jump straight to `cont_bb`.
    emit_slot_set(candidate, post_lc_bb, ids, kc_cell, 0, saved_kc0, origin);
    let check_bb = push_empty_block(candidate);
    let cont_bb = push_empty_block(candidate);
    emit_branch_bool(candidate, post_lc_bb, ids, has_no_box, cont_bb, check_bb);

    // In `check_bb`: commit `slot_box[0] = next_map_param`, materialize `cur_vec_val` right after
    // `lc_op`, and check `slot_box[1]` (`prev_vec`) & `slot_box[2]` (`prev_el`) & `slot_box[3..]`.
    emit_slot_set(
        candidate,
        check_bb,
        ids,
        slot_box,
        0,
        next_map_param,
        origin,
    );
    let cur_vec_val = match plan.vec_src {
        NestedVecSrc::Value(v) => v,
        NestedVecSrc::Cell(c) => {
            let loaded = candidate.push_value(plan.vec_ty, Carrier::Baseline, origin);
            candidate.blocks[check_bb].plain_ops.push(Op {
                result: Some(loaded),
                origin,
                kind: OpKind::CellLoad(c),
            });
            loaded
        }
        NestedVecSrc::RefDeref(r) => {
            let derefed = candidate.push_value(plan.vec_ty, Carrier::Baseline, origin);
            candidate.blocks[check_bb].plain_ops.push(Op {
                result: Some(derefed),
                origin,
                kind: OpKind::Deref(r),
            });
            derefed
        }
    };
    let prev_vec_raw = emit_slot_get(candidate, check_bb, ids, slot_box, 1, origin);
    let prev_el_raw = emit_slot_get(candidate, check_bb, ids, slot_box, 2, origin);
    let no_prev_vec = emit_is_undefined(candidate, check_bb, ids, prev_vec_raw, origin);
    let chk_el_bb = push_empty_block(candidate);
    let update_vec_bb = push_empty_block(candidate);
    emit_branch_bool(
        candidate,
        check_bb,
        ids,
        no_prev_vec,
        update_vec_bb,
        chk_el_bb,
    );

    let no_prev_el = emit_is_undefined(candidate, chk_el_bb, ids, prev_el_raw, origin);
    let chk_vec_eq_bb = push_empty_block(candidate);
    emit_branch_bool(
        candidate,
        chk_el_bb,
        ids,
        no_prev_el,
        update_vec_bb,
        chk_vec_eq_bb,
    );

    let chk_deps_bb = push_empty_block(candidate);
    let fast_ret_bb = push_empty_block(candidate);
    let prev_vec_val = emit_raw_from_js(
        candidate,
        chk_vec_eq_bb,
        ids,
        prev_vec_raw,
        plan.vec_ty,
        origin,
    );
    if !emit_structural_eq(
        candidate,
        interns,
        heap,
        ids,
        chk_vec_eq_bb,
        plan.vec_ty,
        prev_vec_val,
        cur_vec_val,
        chk_deps_bb,
        update_vec_bb,
        origin,
    ) {
        return None;
    }

    // Check `extra_deps` against `slot_box[3 + j]`.
    let mut dep_chk_bb = chk_deps_bb;
    for (j, &(dv, dty)) in plan.extra_deps.iter().enumerate() {
        let next_ok = if j + 1 < plan.extra_deps.len() {
            push_empty_block(candidate)
        } else {
            fast_ret_bb
        };
        let prev_d_raw = emit_slot_get(candidate, dep_chk_bb, ids, slot_box, 3 + j as u32, origin);
        if is_direct_strict_eq_slot_ty(&interns.types, dty) {
            let eq = emit_strict_eq(candidate, dep_chk_bb, ids, prev_d_raw, dv, origin);
            emit_branch_bool(candidate, dep_chk_bb, ids, eq, next_ok, update_vec_bb);
        } else {
            let prev_d = emit_raw_from_js(candidate, dep_chk_bb, ids, prev_d_raw, dty, origin);
            if !emit_structural_eq(
                candidate,
                interns,
                heap,
                ids,
                dep_chk_bb,
                dty,
                prev_d,
                dv,
                next_ok,
                update_vec_bb,
                origin,
            ) {
                return None;
            }
        }
        dep_chk_bb = next_ok;
    }
    if plan.extra_deps.is_empty() {
        candidate.blocks[chk_deps_bb].term = RTerm::Goto(BlockTarget::bare(fast_ret_bb));
    }

    // `fast_ret_bb`: return cached `slot_box[2]` (`prev_el`) immediately!
    let cached_ret = emit_read_typed(candidate, fast_ret_bb, ids, prev_el_raw, ret_ty, origin);
    candidate.blocks[fast_ret_bb].term = RTerm::Return(Some(cached_ret));

    // `update_vec_bb`: save `slot_box[1] = RawToJs(cur_vec_val)` and `slot_box[3 + j] = extra_dep[j]`,
    // then continue into `cont_bb`.
    let packed_vec = emit_raw_to_js(candidate, update_vec_bb, ids, cur_vec_val, origin);
    emit_slot_set(
        candidate,
        update_vec_bb,
        ids,
        slot_box,
        1,
        packed_vec,
        origin,
    );
    for (j, &(dv, dty)) in plan.extra_deps.iter().enumerate() {
        let sv = if is_direct_strict_eq_slot_ty(&interns.types, dty) {
            let c = candidate.push_value(dty, Carrier::Baseline, origin);
            candidate.blocks[update_vec_bb].plain_ops.push(Op {
                result: Some(c),
                origin,
                kind: OpKind::Copy(dv),
            });
            c
        } else {
            emit_raw_to_js(candidate, update_vec_bb, ids, dv, origin)
        };
        emit_slot_set(
            candidate,
            update_vec_bb,
            ids,
            slot_box,
            3 + j as u32,
            sv,
            origin,
        );
    }
    candidate.blocks[update_vec_bb].term = RTerm::Goto(BlockTarget::bare(cont_bb));

    // `cont_bb`: original ops after `lc_op` and original terminator.
    candidate.blocks[cont_bb].plain_ops = after_ops;
    candidate.blocks[cont_bb].term = orig_term;

    // 3. Intercept every reachable `Return(Some(rv))` (excluding `fast_ret_bb`) to store
    //    `slot_box[2] = rv` when `!has_no_box`.
    let doms = Dominators::of(candidate);
    let ret_bbs: Vec<(RBlockId, ValueId)> = candidate
        .blocks
        .iter_enumerated()
        .filter_map(|(bi, blk)| {
            if bi == fast_ret_bb || !doms.is_reachable(bi) {
                return None;
            }
            match blk.term {
                RTerm::Return(Some(rv)) => Some((bi, rv)),
                _ => None,
            }
        })
        .collect();
    for (rbi, rv) in ret_bbs {
        let store_el_bb = push_empty_block(candidate);
        let do_ret_bb = push_empty_block(candidate);
        emit_branch_bool(candidate, rbi, ids, has_no_box, do_ret_bb, store_el_bb);
        let rv_copy = candidate.push_value(ret_ty, Carrier::Baseline, origin);
        candidate.blocks[store_el_bb].plain_ops.push(Op {
            result: Some(rv_copy),
            origin,
            kind: OpKind::Copy(rv),
        });
        emit_slot_set(candidate, store_el_bb, ids, slot_box, 2, rv_copy, origin);
        candidate.blocks[store_el_bb].term = RTerm::Goto(BlockTarget::bare(do_ret_bb));
        candidate.blocks[do_ret_bb].term = RTerm::Return(Some(rv));
    }

    Some(())
}

// =================================================================================================
// Phase 5: List Owner Wrapping in `c(N)` Components
// =================================================================================================

#[expect(
    clippy::too_many_lines,
    reason = "upgrades c(N) slot count and wraps callee-hosted calls and inline natural loops with active Map frame push/pop"
)]
fn apply_list_owners_to_component(
    candidate: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    owners: &[ListOwnerSite],
) -> Option<()> {
    let alloc = find_cache_alloc_in_func(candidate, interns)?;
    let extra_slots: u32 = owners
        .iter()
        .map(|o| match o {
            ListOwnerSite::CalleeCall { .. } => 1u32,
            ListOwnerSite::InlineLoop { accum, .. } => {
                if accum.is_some() {
                    2u32
                } else {
                    1u32
                }
            }
        })
        .sum();
    let new_total = alloc.current_n.checked_add(extra_slots)?;
    if new_total as usize > MAX_TOTAL_SLOTS {
        return None;
    }

    // Upgrade `c(N)` -> `c(N + extra_slots)` in place by inserting a new `Const(new_total)` right
    // before the `c(...)` op (note: `op_idx` in `alloc.block` shifts by +1!).
    let alloc_origin = candidate.blocks[alloc.block].plain_ops[alloc.op_idx].origin;
    let new_n_val = candidate.push_value(ids.base.u32_ty, Carrier::Baseline, alloc_origin);
    candidate.blocks[alloc.block].plain_ops.insert(
        alloc.op_idx,
        Op {
            result: Some(new_n_val),
            origin: alloc_origin,
            kind: OpKind::Const(ConstTree::Scalar {
                bits: u128::from(new_total),
                bytes: 4,
            }),
        },
    );
    if let OpKind::Call { args, .. } =
        &mut candidate.blocks[alloc.block].plain_ops[alloc.op_idx + 1].kind
    {
        let a0 = args.first_mut()?;
        *a0 = new_n_val;
    } else {
        return None;
    }
    let cache_arr = alloc.cache_arr;

    // Reuse an existing dominating `Symbol.for("react.memo_cache_sentinel")` (e.g. hoisted by
    // `scopes.rs`) when available; otherwise hoist one right after `c(new_total)` in `alloc.block`
    // so every keyed-list owner and inline-loop retention check in this function shares one value.
    let min_alloc_callee_oi = owners
        .iter()
        .filter_map(|o| match o {
            ListOwnerSite::CalleeCall {
                block,
                op_idx,
                is_invoke,
            } if *block == alloc.block => {
                let adj = if *is_invoke || *op_idx >= alloc.op_idx {
                    *op_idx + 1
                } else {
                    *op_idx
                };
                Some(adj)
            }
            _ => None,
        })
        .min()
        .unwrap_or(usize::MAX);
    let (sentinel, alloc_shift) = if let Some(existing) =
        find_dominating_sentinel(candidate, interns, ids, &alloc, min_alloc_callee_oi, owners)
    {
        (existing, 1usize)
    } else {
        if alloc.op_idx + 2 > min_alloc_callee_oi {
            return None;
        }
        let (s, [k_op, call_op]) = make_sentinel_ops(candidate, ids, alloc_origin);
        candidate.blocks[alloc.block]
            .plain_ops
            .insert(alloc.op_idx + 2, k_op);
        candidate.blocks[alloc.block]
            .plain_ops
            .insert(alloc.op_idx + 3, call_op);
        (s, 3usize)
    };

    struct PlannedInlineLoop {
        header: RBlockId,
        loop_blocks: BTreeSet<RBlockId>,
        accum: Option<(ValueId, TypeId, AccumKind)>,
        map_slot: u32,
        out_slot: Option<u32>,
    }

    // Group `CalleeCall` owners by block (descending `op_idx` so splitting later ops first keeps
    // earlier `op_idx`s valid without shifting!).
    let mut next_slot = alloc.current_n;
    let mut callee_by_block: BTreeMap<RBlockId, Vec<(usize, bool, u32)>> = BTreeMap::new();
    let mut inline_loops: Vec<PlannedInlineLoop> = Vec::new();

    for owner in owners {
        match owner {
            ListOwnerSite::CalleeCall {
                block,
                op_idx,
                is_invoke,
            } => {
                let adj_oi = if *block == alloc.block && (*is_invoke || *op_idx >= alloc.op_idx) {
                    *op_idx + alloc_shift
                } else {
                    *op_idx
                };
                let slot = next_slot;
                next_slot += 1;
                callee_by_block
                    .entry(*block)
                    .or_default()
                    .push((adj_oi, *is_invoke, slot));
            }
            ListOwnerSite::InlineLoop {
                header,
                loop_blocks,
                accum,
            } => {
                let map_slot = next_slot;
                next_slot += 1;
                let out_slot = accum.map(|_| {
                    let s = next_slot;
                    next_slot += 1;
                    s
                });
                inline_loops.push(PlannedInlineLoop {
                    header: *header,
                    loop_blocks: loop_blocks.clone(),
                    accum: *accum,
                    map_slot,
                    out_slot,
                });
            }
        }
    }

    // 1. Wrap `CalleeCall` sites (descending `op_idx` within each block).
    for (bi, mut list) in callee_by_block {
        list.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (oi, is_invoke, map_slot) in list {
            let origin = candidate.blocks[bi]
                .op(oi)
                .map_or(OriginId(0), |o| o.origin);
            let mut before_ops = std::mem::take(&mut candidate.blocks[bi].plain_ops);
            let (call_op, after_ops, orig_term) = if is_invoke {
                let old_term =
                    std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);
                let RTerm::Invoke { op, normal, unwind } = old_term else {
                    return None;
                };
                (
                    ExtractedOp::Invoke { op, unwind },
                    Vec::new(),
                    RTerm::Goto(normal),
                )
            } else {
                let after = before_ops.split_off(oi + 1);
                let op = before_ops.pop()?;
                let old_term =
                    std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);
                (ExtractedOp::Plain(op), after, old_term)
            };
            candidate.blocks[bi].plain_ops = before_ops;

            let (kc_cell, saved_frame, next_map, call_bb) =
                emit_push_keyed_frame(candidate, ids, bi, cache_arr, sentinel, map_slot, origin);

            let after_bb = push_empty_block(candidate);
            match call_op {
                ExtractedOp::Plain(op) => {
                    candidate.blocks[call_bb].plain_ops.push(op);
                    candidate.blocks[call_bb].term = RTerm::Goto(BlockTarget::bare(after_bb));
                }
                ExtractedOp::Invoke { op, unwind } => {
                    let tramp = push_empty_block(candidate);
                    emit_slot_set(candidate, tramp, ids, kc_cell, 0, saved_frame, origin);
                    candidate.blocks[tramp].term = RTerm::Goto(unwind);
                    candidate.blocks[call_bb].term = RTerm::Invoke {
                        op,
                        normal: BlockTarget::bare(after_bb),
                        unwind: BlockTarget::bare(tramp),
                    };
                }
            }

            emit_slot_set(candidate, after_bb, ids, kc_cell, 0, saved_frame, origin);
            emit_slot_set(
                candidate, after_bb, ids, cache_arr, map_slot, next_map, origin,
            );
            candidate.blocks[after_bb].plain_ops.extend(after_ops);
            candidate.blocks[after_bb].term = orig_term;
        }
    }

    // 2. Wrap `InlineLoop` sites: insert a dedicated preheader block pushing `$kc[0]` on all
    //    outside edges into `header`, and restore/commit (plus optional output-array retention) on
    //    every exit edge leaving `loop_blocks`.
    for PlannedInlineLoop {
        header,
        loop_blocks,
        accum,
        map_slot,
        out_slot,
    } in inline_loops
    {
        let origin = candidate.blocks[header]
            .plain_ops
            .first()
            .map_or(OriginId(0), |o| o.origin);
        let cfg = Cfg::of(candidate);

        // Require all outside predecessors of `header` to pass identical empty args (true for
        // natural Rust `for` loops whose header params, if any, only take loop-entry state; if
        // `header` has params, forward them cleanly through `pre_bb`!).
        let outside_preds: Vec<RBlockId> = cfg
            .reachable_preds(header)
            .filter(|p| !loop_blocks.contains(p))
            .collect();
        if outside_preds.is_empty() {
            continue;
        }

        // Create `pre_bb` mirroring `header`'s params so outside edges redirect to `pre_bb` and
        // `pre_bb` forwards them to `header`.
        let pre_bb = push_empty_block(candidate);
        let header_param_tys: Vec<TypeId> = candidate.blocks[header]
            .params
            .iter()
            .map(|&p| candidate.values[p].ty)
            .collect();
        let mut pre_params = Vec::with_capacity(header_param_tys.len());
        for pty in header_param_tys {
            let pv = candidate.push_value(pty, Carrier::Baseline, origin);
            candidate.blocks[pre_bb].params.push(pv);
            pre_params.push(pv);
        }
        for &op_bb in &outside_preds {
            candidate.blocks[op_bb].term.for_each_target_mut(|t| {
                if t.block == header {
                    t.block = pre_bb;
                }
            });
        }

        let (kc_cell, saved_frame, next_map, pre_end_bb) = emit_push_keyed_frame(
            candidate, ids, pre_bb, cache_arr, sentinel, map_slot, origin,
        );
        candidate.blocks[pre_end_bb].term = RTerm::Goto(BlockTarget {
            block: header,
            args: pre_params,
        });

        // Redirect every edge leaving `loop_blocks` to an exit trampoline that restores `$kc[0]`
        // and commits `cache_arr[map_slot] = next_map` (and retains `accum` if applicable).
        // Separate normal exits from unwind exits (unwind exits restore `$kc[0]` only!).
        let mut exit_targets: Vec<(RBlockId, RBlockId, bool)> = Vec::new();
        for &lb in &loop_blocks {
            match &candidate.blocks[lb].term {
                RTerm::Invoke { normal, unwind, .. } => {
                    if !loop_blocks.contains(&normal.block) {
                        exit_targets.push((lb, normal.block, false));
                    }
                    if !loop_blocks.contains(&unwind.block) {
                        exit_targets.push((lb, unwind.block, true));
                    }
                }
                term => {
                    term.for_each_target(|t| {
                        if !loop_blocks.contains(&t.block) {
                            exit_targets.push((lb, t.block, false));
                        }
                    });
                }
            }
        }
        exit_targets.sort_unstable();
        exit_targets.dedup();

        // Check if there is a single normal exit target block (so output-array retention can
        // cleanly replace all post-loop uses of `accum_val`).
        let normal_exit_blocks: BTreeSet<RBlockId> = exit_targets
            .iter()
            .filter(|&&(_, _, is_u)| !is_u)
            .map(|&(_, tb, _)| tb)
            .collect();
        let can_retain_accum =
            accum.is_some() && out_slot.is_some() && normal_exit_blocks.len() == 1 && {
                let tb = *normal_exit_blocks.iter().next().unwrap();
                // Ensure `tb` has no predecessors outside `loop_blocks`.
                cfg.reachable_preds(tb).all(|p| loop_blocks.contains(&p))
            };

        let mut tramp_map: BTreeMap<(RBlockId, bool), RBlockId> = BTreeMap::new();
        for &(lb, tb, is_u) in &exit_targets {
            let tramp = *tramp_map.entry((tb, is_u)).or_insert_with(|| {
                let tr = push_empty_block(candidate);
                // Mirror `tb`'s params on `tr`.
                let ptys: Vec<TypeId> = candidate.blocks[tb]
                    .params
                    .iter()
                    .map(|&p| candidate.values[p].ty)
                    .collect();
                let mut tparams = Vec::with_capacity(ptys.len());
                for pty in ptys {
                    let pv = candidate.push_value(pty, Carrier::Baseline, origin);
                    candidate.blocks[tr].params.push(pv);
                    tparams.push(pv);
                }
                emit_slot_set(candidate, tr, ids, kc_cell, 0, saved_frame, origin);
                if !is_u {
                    emit_slot_set(candidate, tr, ids, cache_arr, map_slot, next_map, origin);
                }
                candidate.blocks[tr].term = RTerm::Goto(BlockTarget {
                    block: tb,
                    args: tparams,
                });
                tr
            });
            match &mut candidate.blocks[lb].term {
                RTerm::Invoke { normal, unwind, .. } => {
                    if !is_u && normal.block == tb {
                        normal.block = tramp;
                    }
                    if is_u && unwind.block == tb {
                        unwind.block = tramp;
                    }
                }
                term => {
                    term.for_each_target_mut(|t| {
                        if t.block == tb {
                            t.block = tramp;
                        }
                    });
                }
            }
        }

        // Emit output-array retention right at the single normal exit block `tb`!
        if can_retain_accum {
            let (accum_val, accum_ty, accum_kind) = accum.unwrap();
            let oslot = out_slot.unwrap();
            let exit_bb = *normal_exit_blocks.iter().next().unwrap();
            emit_inline_loop_accum_retention(
                candidate, interns, heap, ids, exit_bb, cache_arr, sentinel, oslot, accum_val,
                accum_ty, accum_kind, origin,
            )?;
        }
    }

    Some(())
}

/// Searches reachable blocks dominating `alloc.block` (and every keyed-list owner) for an unmoved
/// `Symbol.for("react.memo_cache_sentinel")` value already computed before the first list owner.
fn find_dominating_sentinel(
    func: &Func,
    interns: &Interns,
    ids: &SynthIds,
    alloc: &CacheAllocLoc,
    min_alloc_callee_oi: usize,
    owners: &[ListOwnerSite],
) -> Option<ValueId> {
    let doms = Dominators::of(func);
    let du = build_defs_and_uses(func);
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
    let dominates_all_owners = |bi: RBlockId| -> bool {
        owners.iter().all(|o| match o {
            ListOwnerSite::CalleeCall { block, .. } => doms.dominates(bi, *block),
            ListOwnerSite::InlineLoop { header, .. } => {
                bi != *header && doms.dominates(bi, *header)
            }
        })
    };
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) || !doms.dominates(bi, alloc.block) || !dominates_all_owners(bi) {
            continue;
        }
        let max_oi = if bi == alloc.block {
            min_alloc_callee_oi.min(blk.plain_ops.len())
        } else {
            blk.plain_ops.len()
        };
        for op in &blk.plain_ops[..max_oi] {
            let Some(res) = op.result else {
                continue;
            };
            if moved_vals.contains(&res)
                || !is_host_handle_like(&interns.types, func.values[res].ty)
            {
                continue;
            }
            if let OpKind::Call {
                args,
                semantic: CallSemantic::Host(HostPayload::Extern(bytes_id)),
                ..
            } = &op.kind
            {
                if *bytes_id == ids.symbol_for_bytes
                    && args.len() == 1
                    && static_str_of(func, interns, &du.defs, args[0]).as_deref()
                        == Some("react.memo_cache_sentinel")
                {
                    return Some(res);
                }
            }
        }
    }
    None
}

/// Emits `$kc[0] = [prev_map, new Map()]` (handling `sentinel` -> `undefined`) in `bb` and
/// returns `(kc_cell, saved_frame, next_map, end_bb)`.
fn emit_push_keyed_frame(
    func: &mut Func,
    ids: &SynthIds,
    bb: RBlockId,
    cache_arr: ValueId,
    sentinel: ValueId,
    map_slot: u32,
    origin: OriginId,
) -> (ValueId, ValueId, ValueId, RBlockId) {
    let kc_cell = emit_keyed_stack_cell(func, bb, ids, origin);
    let saved_frame = emit_slot_get(func, bb, ids, kc_cell, 0, origin);
    let prev_raw = emit_slot_get(func, bb, ids, cache_arr, map_slot, origin);
    let is_sent = emit_strict_eq(func, bb, ids, prev_raw, sentinel, origin);
    let u_val = emit_undefined(func, bb, ids, origin);

    let set_frame_bb = push_empty_block(func);
    let prev_map_param = func.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    func.blocks[set_frame_bb].params.push(prev_map_param);
    func.blocks[bb].term = RTerm::Switch {
        scrut: is_sent,
        scrut_ty: ids.base.bool_ty,
        cases: vec![crate::jir::repr::SwitchCase {
            value: 1,
            target: BlockTarget {
                block: set_frame_bb,
                args: vec![u_val],
            },
        }],
        default: BlockTarget {
            block: set_frame_bb,
            args: vec![prev_raw],
        },
    };

    let next_map = emit_map_new(func, set_frame_bb, ids, origin);
    let frame = emit_arr_lit(
        func,
        set_frame_bb,
        ids,
        vec![prev_map_param, next_map],
        origin,
    );
    emit_slot_set(func, set_frame_bb, ids, kc_cell, 0, frame, origin);
    (kc_cell, saved_frame, next_map, set_frame_bb)
}

#[expect(
    clippy::too_many_arguments,
    reason = "emits elementwise === array retention at single post-loop exit block and rewrites post-loop uses"
)]
fn emit_inline_loop_accum_retention(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    exit_bb: RBlockId,
    cache_arr: ValueId,
    sentinel: ValueId,
    out_slot: u32,
    accum_val: ValueId,
    accum_ty: TypeId,
    accum_kind: AccumKind,
    origin: OriginId,
) -> Option<()> {
    let old_ops = std::mem::take(&mut func.blocks[exit_bb].plain_ops);
    let old_term = std::mem::replace(&mut func.blocks[exit_bb].term, RTerm::Unreachable);

    let prev_raw = emit_slot_get(func, exit_bb, ids, cache_arr, out_slot, origin);
    let is_sent = emit_strict_eq(func, exit_bb, ids, prev_raw, sentinel, origin);

    let cmp_bb = push_empty_block(func);
    let store_new_bb = push_empty_block(func);
    let keep_prev_bb = push_empty_block(func);
    let cont_bb = push_empty_block(func);
    let retained_param = func.push_value(accum_ty, Carrier::Baseline, origin);
    func.blocks[cont_bb].params.push(retained_param);

    emit_branch_bool(func, exit_bb, ids, is_sent, store_new_bb, cmp_bb);

    let prev_typed = match accum_kind {
        AccumKind::JsArray => {
            let p = emit_read_typed(func, cmp_bb, ids, prev_raw, accum_ty, origin);
            emit_js_array_strict_eq(
                func,
                ids,
                cmp_bb,
                p,
                accum_val,
                keep_prev_bb,
                store_new_bb,
                origin,
            );
            p
        }
        AccumKind::NativeVecElement => {
            let p = emit_raw_from_js(func, cmp_bb, ids, prev_raw, accum_ty, origin);
            if !emit_structural_eq(
                func,
                interns,
                heap,
                ids,
                cmp_bb,
                accum_ty,
                p,
                accum_val,
                keep_prev_bb,
                store_new_bb,
                origin,
            ) {
                return None;
            }
            p
        }
    };

    func.blocks[keep_prev_bb].term = RTerm::Goto(BlockTarget {
        block: cont_bb,
        args: vec![prev_typed],
    });

    let stored_val = match accum_kind {
        AccumKind::JsArray => {
            let c = func.push_value(accum_ty, Carrier::Baseline, origin);
            func.blocks[store_new_bb].plain_ops.push(Op {
                result: Some(c),
                origin,
                kind: OpKind::Copy(accum_val),
            });
            c
        }
        AccumKind::NativeVecElement => emit_raw_to_js(func, store_new_bb, ids, accum_val, origin),
    };
    emit_slot_set(
        func,
        store_new_bb,
        ids,
        cache_arr,
        out_slot,
        stored_val,
        origin,
    );
    func.blocks[store_new_bb].term = RTerm::Goto(BlockTarget {
        block: cont_bb,
        args: vec![accum_val],
    });

    func.blocks[cont_bb].plain_ops = old_ops;
    func.blocks[cont_bb].term = old_term;

    // Rewrite every post-loop use of `accum_val` in blocks dominated by `cont_bb` to
    // `retained_param`.
    let doms = Dominators::of(func);
    for (bi, blk) in func.blocks.iter_enumerated_mut() {
        if !doms.is_reachable(bi) || !doms.dominates(cont_bb, bi) {
            continue;
        }
        for op in &mut blk.plain_ops {
            op.kind.visit_values_mut(|v| {
                if *v == accum_val {
                    *v = retained_param;
                }
            });
        }
        if let Some(inv) = blk.invoke_op_mut() {
            inv.visit_values_mut(|v| {
                if *v == accum_val {
                    *v = retained_param;
                }
            });
        }
        blk.term.visit_values_mut(|v| {
            if *v == accum_val {
                *v = retained_param;
            }
        });
    }

    Some(())
}
