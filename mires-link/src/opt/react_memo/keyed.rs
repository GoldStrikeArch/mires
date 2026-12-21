//! Whole-program SSA keyed-list discovery and per-key `Map` cache lowering.
//!
//! Runs after `scopes::memoize_c0_components_keeping_empty` and
//! `callbacks::stabilize_event_only_callbacks` on `PreAbi` JIR-R:
//! 1. Discovers keyed React element wrappers (`PropSet(el, "key", k)` or keyed `ObjLit`) and
//!    keyed element creation sites across all loop forms (`for`, imperative `push`,
//!    `Vec::from_iter`, `map().collect()`, `filter().map()`, `enumerate().map()`, inline host
//!    elements, plain helper functions, children-carrying components, and extern components).
//! 2. Uses a single module-scoped active-frame cell (`HostIntrinsic::Init(Array)` ->
//!    `const $mires_init_<hash> = Array();`, slot 0 = persistent `[map, gen, touched]` state,
//!    slot 1 = child persistent `slot_box` for nested keyed lists and prop-subset callee scopes)
//!    so `c(N)` components push/pop per-list `Map` caches cleanly across `HostIntrinsic::BoxRef`,
//!    stdlib iterators, and helper functions without changing any Rust ABI signature or touching
//!    `lower/`.
//! 3. At each keyed element site, slices pure per-item allocations/clones/children (and guarded
//!    empty-container loops) into `miss_bb`, uses unstringified small-integer `Map` keys when
//!    possible, stops at static-string `Erase`, peels `&T`/single-upvar closures and constant-leaf
//!    `Switch` diamonds to compact scalar arm tags, and synthesizes generation-stamped `Map.get` +
//!    in-place miss updates + O(1) stale-entry sweep in JIR-R.
//! 4. Supports nested keyed lists (`ListNested` -> `Group`, `Sheet` -> `SheetRow`) and prop-subset
//!    derived memo scopes inside keyed callees (straight-line pure calls and pure SESE loops) via
//!    per-key packed `slot_box` arrays handed through `$kc[1]`.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{BindingRoot, JsOp, MemberRoot};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, ConstTree, DropGlue, HostPayload, StandardOperation, TypeId, UnaryOp,
};
use mires_object::jir::types::{AdtKind, IntWidth, TypeKind, TypeTable};

use crate::analysis::heap::{ty_effectively_needs_drop, HeapPlan};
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
use crate::opt::tx::{try_rewrite_func, Evidence, TxOutcome};

use super::analysis::{
    eq_class_of, is_raw_js_slot_storable, match_react_element_objlit, op_produces_jsx, EqClass,
    ProgramReactFacts,
};
use super::callbacks::static_str_of;
use super::common::{
    blocks_in_loops, build_defs_and_uses, can_reach_return, const_u32_val,
    contains_mut_ref_or_mut_ptr, is_cacheable_result_ty, is_direct_react_hook_call,
    is_host_handle_like, is_jsx_element_creation_call, is_mut_ref_or_mut_ptr,
    resolve_closure_fn_name, single_non_zst_field, DefsAndUses,
};
use super::eq_synth::{
    emit_arr_lit, emit_branch_bool, emit_const_bool, emit_const_f64, emit_const_u32, emit_f64_inc,
    emit_is_undefined, emit_js_array_strict_eq, emit_keyed_stack_cell, emit_map_get, emit_map_new,
    emit_map_set, emit_prop_get_str, emit_raw_from_js, emit_raw_to_js, emit_read_typed,
    emit_slot_get, emit_slot_set, emit_strict_eq, emit_structural_eq, emit_sweep_stale_map_entries,
    emit_undefined, ensure_synth_interns, is_direct_strict_eq_slot_ty, make_sentinel_ops,
    push_empty_block, SynthIds,
};
use super::read_only::{are_read_only_gc_values, is_effectively_noop_drop, is_read_only_gc_result};

const MAX_KEYED_DEPS: usize = 28;
const MAX_TOTAL_SLOTS: usize = 4096;

#[derive(Clone, Debug)]
struct KeyedWrapperInfo {
    key_param_idx: usize,
    slot_box_len: u32,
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
    /// Single non-ZST upvar projection off a dominating `Closure` (optionally dereferencing an
    /// immutable `&T` / `*const T` upvar to comparable `T`).
    ClosureUpvar {
        base: ValueId,
        field: u32,
        field_ty: TypeId,
        deref_ty: Option<TypeId>,
    },
    /// Compact `u32` arm tag synthesized on a constant-leaf `Switch` diamond merge block.
    DiamondArmTag(usize),
    /// Synthetic 1-bit `bool` guard condition for a sunk guarded empty-container region.
    GuardedCond(usize),
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ConstLeafKey {
    Str(String),
    Scalar { bits: u128, bytes: u8 },
    UnitVariant(u32),
    Unit,
    Null,
    Undefined,
}

#[derive(Clone, Debug)]
struct PlannedDiamondArmTag {
    join_bb: RBlockId,
    param_pos: usize,
    /// Ordered mapping from `(pred_bb, edge_ordinal_targeting_join)` -> compact `u32` tag.
    edge_tags: BTreeMap<(RBlockId, usize), u32>,
}

#[derive(Clone, Debug)]
struct SunkGuardedRegion {
    container_val: ValueId,
    alloc_op: (RBlockId, usize),
    guard_blocks: BTreeSet<RBlockId>,
    body_entry: RBlockId,
    body_blocks: BTreeSet<RBlockId>,
    merge_bb: RBlockId,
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
    map_key_val: ValueId,
    slice_ops: Vec<(RBlockId, usize)>,
    noop_drops_to_erase: Vec<(RBlockId, usize)>,
    deps: Vec<KeyedDep>,
    diamond_arm_tags: Vec<PlannedDiamondArmTag>,
    sunk_regions: Vec<SunkGuardedRegion>,
    slot_box_len: u32,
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

enum KeyedSubScopeKind {
    /// Form 1: call-anchored straight-line derived scope (e.g. `calculate(inputs, rate)`).
    StraightLine {
        anchor_block: RBlockId,
        anchor_oi: usize,
        anchor_is_invoke: bool,
        slice_ops: Vec<(RBlockId, usize)>,
        noop_drops_to_erase: Vec<(RBlockId, usize)>,
    },
    /// Form 2: pure SESE multi-block / loop region with single live-out (e.g. inlined
    /// `text.split(' ')...collect() -> Vec<Element>`).
    SeseRegion {
        entry_bb: RBlockId,
        entry_keep_ops: BTreeSet<usize>,
        exit_bb: RBlockId,
        region_blocks: BTreeSet<RBlockId>,
        out_is_exit_param: bool,
    },
}

struct KeyedSubScope {
    kind: KeyedSubScopeKind,
    out_val: ValueId,
    out_ty: TypeId,
    use_raw_js: bool,
    deps: Vec<KeyedDep>,
    base_slot: u32,
}

struct KeyedCalleeCachePlan {
    nested: Option<NestedListPlan>,
    sub_scopes: Vec<KeyedSubScope>,
    slot_box_len: u32,
}

struct CacheAllocLoc {
    block: RBlockId,
    op_idx: usize,
    cache_arr: ValueId,
    current_n: u32,
}

/// Runs whole-program SSA keyed-list discovery and per-key `Map` cache lowering, returning both
/// the set of modified functions and per-owner-component keyed list counts.
#[expect(
    clippy::too_many_lines,
    reason = "coordinates whole-program keyed wrapper discovery, two-round site instrumentation, callee cache pruning, and owner wrapping"
)]
pub(super) fn memoize_keyed_lists_with_counts(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
) -> (BTreeSet<JsName>, BTreeMap<JsName, u32>) {
    if facts.c0_anchors.is_empty() {
        return (BTreeSet::new(), BTreeMap::new());
    }

    let mut touched = BTreeSet::new();
    let mut owner_counts: BTreeMap<JsName, u32> = BTreeMap::new();

    // 1. Discover keyed element wrapper functions (`__mires_render_keyed`, `direct_element`, etc.).
    let mut keyed_wrappers = discover_keyed_wrappers(table, funcs, live, heap, facts);

    // 2. Discover candidate functions containing raw keyed sites (excluding wrappers themselves).
    //    Clean dead unreachable unwind blocks & trivial params on non-c0 callees before planning.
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
        return (touched, owner_counts);
    }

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
        let outcome = try_rewrite_func(func_mut, &interns.types, |candidate| {
            super::scopes::cleanup_c0_cfg_and_params(candidate).then_some((
                (),
                Evidence::StructuralOnly(
                    "React keyed-list CFG/param cleanup; structural SSA transformation",
                ),
            ))
        });
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            *func_mut = updated;
            touched.insert(fn_name.clone());
        }
    }

    // 3. Propagate `reaches_keyed_site` bottom-up through non-c0 pure callees (direct calls &
    //    `BoxRef` closures).
    let reaches_keyed_site =
        propagate_reaches_keyed_site(table, funcs, live, items, facts, &raw_site_fns);

    // 4A. Discover candidate nested list components (`Group`, `SheetRow`, etc.).
    let cand_nested_plans = discover_nested_list_components(
        table,
        funcs,
        live,
        items,
        heap,
        facts,
        &keyed_wrappers,
        &reaches_keyed_site,
    );

    let mut calls_cand_nested: BTreeSet<JsName> = cand_nested_plans.keys().cloned().collect();
    if !cand_nested_plans.is_empty() {
        propagate_callers_of(table, funcs, live, items, facts, &mut calls_cand_nested);
    }

    // 5. Find `c(N)` list owners and collect all active non-c0 keyed site functions (including
    //    peer element-producer callees like `SpecFromIterNested`'s peeled 0th `Iterator::next`).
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

    {
        let mut work: Vec<JsName> = comp_owner_plans.keys().cloned().collect();
        let mut seen: BTreeSet<JsName> = work.iter().cloned().collect();
        for (nested_fn, plan) in &cand_nested_plans {
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(nested_fn),
                table.get(nested_fn).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            if let Some(op) = func.blocks[plan.list_call_block].op(plan.list_call_oi) {
                if let Some(cname) = op_direct_or_boxref_callee(op, func, interns, items) {
                    if !facts.c0_anchors.contains_key(&cname) && seen.insert(cname.clone()) {
                        work.push(cname);
                    }
                }
            }
        }
        while let Some(cur) = work.pop() {
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(&cur),
                table.get(&cur).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            if raw_site_fns.contains(&cur) && !facts.c0_anchors.contains_key(&cur) {
                active_site_fns.insert(cur.clone());
                // Descend into peer element-producer callees (e.g. `SpecFromIterNested`'s peeled
                // 0th `Iterator::next`) while skipping element-building calls and deeper nested
                // loops that would otherwise collide on `$kc[0]`.
                for peer in peer_keyed_site_callees(
                    func,
                    interns,
                    items,
                    &keyed_wrappers,
                    &cand_nested_plans,
                    &calls_cand_nested,
                    &reaches_keyed_site,
                ) {
                    if !facts.c0_anchors.contains_key(&peer) && seen.insert(peer.clone()) {
                        work.push(peer);
                    }
                }
                continue;
            }
            for callee in direct_and_boxref_callees(func, interns, items) {
                if !facts.c0_anchors.contains_key(&callee) && seen.insert(callee.clone()) {
                    work.push(callee);
                }
            }
        }
    }

    let all_site_targets: BTreeSet<JsName> = active_site_fns
        .iter()
        .chain(comp_has_inline_loop.iter())
        .cloned()
        .collect();

    if all_site_targets.is_empty() {
        return (touched, owner_counts);
    }

    // 4B. Discover eligible outer-keyed-site callees and plan prop-subset derived sub-scopes
    //     (Form 1 straight-line calls and Form 2 pure SESE multi-block / loop regions).
    let reachable_site_callees = collect_keyed_site_callees(
        table,
        funcs,
        items,
        facts,
        &keyed_wrappers,
        &all_site_targets,
    );
    for cname in &reachable_site_callees {
        if raw_site_fns.contains(cname) || facts.c0_anchors.contains_key(cname) {
            continue;
        }
        let Some(interns) = table.get(cname).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let Some(Ok(func_mut)) = funcs.get_mut(cname) else {
            continue;
        };
        let outcome = try_rewrite_func(func_mut, &interns.types, |candidate| {
            super::scopes::cleanup_c0_cfg_and_params(candidate).then_some((
                (),
                Evidence::StructuralOnly(
                    "React keyed-list CFG/param cleanup; structural SSA transformation",
                ),
            ))
        });
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            *func_mut = updated;
            touched.insert(cname.clone());
        }
    }

    // Re-discover `cand_nested_plans` after callee cleanup so `list_call_block`/`oi` are exact.
    let cand_nested_plans = discover_nested_list_components(
        table,
        funcs,
        live,
        items,
        heap,
        facts,
        &keyed_wrappers,
        &reaches_keyed_site,
    );

    let mut cand_callee_plans: BTreeMap<JsName, KeyedCalleeCachePlan> = BTreeMap::new();
    for (fname, nplan) in cand_nested_plans {
        cand_callee_plans.insert(
            fname,
            KeyedCalleeCachePlan {
                nested: Some(nplan),
                sub_scopes: Vec::new(),
                slot_box_len: 0,
            },
        );
    }
    for cname in &reachable_site_callees {
        let nested_ref = cand_callee_plans.get(cname).and_then(|p| p.nested.as_ref());
        let sub_scopes =
            discover_callee_sub_scopes(cname, table, funcs, live, items, heap, facts, nested_ref);
        if !sub_scopes.is_empty() {
            cand_callee_plans
                .entry(cname.clone())
                .or_insert_with(|| KeyedCalleeCachePlan {
                    nested: None,
                    sub_scopes: Vec::new(),
                    slot_box_len: 0,
                })
                .sub_scopes = sub_scopes;
        }
    }

    let mut calls_cand_nested_after: BTreeSet<JsName> = cand_callee_plans
        .iter()
        .filter(|(_, p)| p.nested.is_some())
        .map(|(k, _)| k.clone())
        .collect();
    if !calls_cand_nested_after.is_empty() {
        propagate_callers_of(
            table,
            funcs,
            live,
            items,
            facts,
            &mut calls_cand_nested_after,
        );
    }

    // Callees with ONLY `sub_scopes` (no `nested` inner list) already have final `slot_box_len`
    // before Round 1, enabling 3-level nesting (`Outer -> Mid(nested) -> Inner -> Leaf(sub_scopes)`).
    let r1_initial_lens: BTreeMap<JsName, u32> = cand_callee_plans
        .iter()
        .filter(|(_, p)| p.nested.is_none() && !p.sub_scopes.is_empty())
        .filter_map(|(fname, p)| {
            let len: u32 = p
                .sub_scopes
                .iter()
                .fold(0u32, |acc, sc| acc.saturating_add(sc.deps.len() as u32 + 1));
            (len > 0).then(|| (fname.clone(), len))
        })
        .collect();
    let r1_slot_box_len =
        propagate_slot_box_lens(table, funcs, live, items, facts, r1_initial_lens);
    for (wname, winfo) in &mut keyed_wrappers {
        if let Some(&len) = r1_slot_box_len.get(wname) {
            winfo.slot_box_len = winfo.slot_box_len.max(len);
        }
    }

    // 6A. Round 1: Instrument inner/leaf keyed site functions (those NOT calling any candidate
    //     `NestedListPlan`) FIRST so we know which nested list targets actually succeeded.
    let mut instrumented_site_fns: BTreeSet<JsName> = BTreeSet::new();
    let mut attempted_site_fns: BTreeSet<JsName> = BTreeSet::new();
    let mut committed_outer_with_box: BTreeSet<JsName> = BTreeSet::new();

    for fn_name in &all_site_targets {
        if calls_cand_nested_after.contains(fn_name) {
            continue;
        }
        attempted_site_fns.insert(fn_name.clone());
        if let Some(used_slot_box) = instrument_site_fn(
            fn_name,
            table,
            funcs,
            items,
            heap,
            facts,
            &keyed_wrappers,
            &r1_slot_box_len,
        ) {
            touched.insert(fn_name.clone());
            instrumented_site_fns.insert(fn_name.clone());
            if used_slot_box {
                committed_outer_with_box.insert(fn_name.clone());
            }
        }
    }

    // Compute `reaches_instrumented` bottom-up from Round 1 sites and PRUNE any candidate
    // `NestedListPlan` whose `list_call` target did NOT reach an instrumented inner site so we
    // never emit empty nested-Map frames!
    let reaches_after_r1 =
        propagate_reaches_keyed_site(table, funcs, live, items, facts, &instrumented_site_fns);

    let mut callee_cache_plans: BTreeMap<JsName, KeyedCalleeCachePlan> = BTreeMap::new();
    for (fname, mut plan) in cand_callee_plans {
        if let Some(ref np) = plan.nested {
            let inner_ok = funcs
                .get(&fname)
                .and_then(|r| r.as_ref().ok())
                .zip(table.get(&fname).and_then(|it| it.jir.interns()))
                .and_then(|(func, interns)| {
                    let op = func.blocks[np.list_call_block].op(np.list_call_oi)?;
                    Some(op_calls_reaches_keyed(
                        op,
                        func,
                        interns,
                        items,
                        &keyed_wrappers,
                        &reaches_after_r1,
                    ))
                })
                .unwrap_or(false);
            if !inner_ok {
                plan.nested = None;
                if reachable_site_callees.contains(&fname) {
                    plan.sub_scopes = discover_callee_sub_scopes(
                        &fname, table, funcs, live, items, heap, facts, None,
                    );
                }
            }
        }
        if plan.nested.is_none() && plan.sub_scopes.is_empty() {
            continue;
        }
        let nested_slots: u32 = plan
            .nested
            .as_ref()
            .map_or(0, |np| 3 + np.extra_deps.len() as u32);
        let mut cursor = nested_slots;
        for sc in &mut plan.sub_scopes {
            sc.base_slot = cursor;
            cursor = cursor.saturating_add(sc.deps.len() as u32 + 1);
        }
        plan.slot_box_len = cursor;
        callee_cache_plans.insert(fname, plan);
    }

    // Propagate exact `slot_box_len` bottom-up from surviving `callee_cache_plans` to wrappers
    // and intermediate callers before instrumenting outer keyed sites in Round 2.
    let initial_callee_lens: BTreeMap<JsName, u32> = callee_cache_plans
        .iter()
        .filter(|(_, p)| p.slot_box_len > 0)
        .map(|(k, p)| (k.clone(), p.slot_box_len))
        .collect();
    let callee_slot_box_len =
        propagate_slot_box_lens(table, funcs, live, items, facts, initial_callee_lens);
    for (wname, winfo) in &mut keyed_wrappers {
        winfo.slot_box_len = callee_slot_box_len.get(wname).copied().unwrap_or(0);
    }

    // 6B. Round 2: Instrument remaining (outer) keyed site functions with exact `slot_box_len`.
    for fn_name in &all_site_targets {
        if attempted_site_fns.contains(fn_name) {
            continue;
        }
        if let Some(used_slot_box) = instrument_site_fn(
            fn_name,
            table,
            funcs,
            items,
            heap,
            facts,
            &keyed_wrappers,
            &callee_slot_box_len,
        ) {
            touched.insert(fn_name.clone());
            instrumented_site_fns.insert(fn_name.clone());
            if used_slot_box {
                committed_outer_with_box.insert(fn_name.clone());
            }
        }
    }

    if instrumented_site_fns.is_empty() {
        return (touched, owner_counts);
    }

    let reaches_instrumented =
        propagate_reaches_keyed_site(table, funcs, live, items, facts, &instrumented_site_fns);

    // Only instrument `callee_cache_plans` actually reached from a committed outer keyed site that
    // passes a `slot_box` via `$kc[1]`.
    let active_callee_plans =
        collect_reachable_from_set(table, funcs, items, facts, &committed_outer_with_box);

    // 7. Instrument surviving keyed callees (`Group`, `SheetRow`, `Line`, etc.): pop `$kc[1]`,
    //    apply nested-list generation-stamped `Map` + retention, and apply prop-subset sub-scopes.
    for (fn_name, plan) in &callee_cache_plans {
        if !active_callee_plans.contains(fn_name) {
            continue;
        }
        let Some(orig_interns) = table.get(fn_name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let mut next_interns = orig_interns.clone();
        let ids = ensure_synth_interns(&mut next_interns);
        let Some(Ok(func_mut)) = funcs.get_mut(fn_name) else {
            continue;
        };
        let outcome = try_rewrite_func(func_mut, &next_interns.types, |candidate| {
            apply_keyed_callee_cache(candidate, &next_interns, heap, &ids, plan).map(|()| {
                (
                    (),
                    Evidence::StructuralOnly(
                        "React keyed callee cache instrumentation; structural SSA transformation",
                    ),
                )
            })
        });
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(fn_name) {
                item.jir.use_interns(next_interns);
            }
            *func_mut = updated;
            touched.insert(fn_name.clone());
        }
    }

    // 8. Wrap list owner sites inside each `c(N)` component, pruned strictly to owners that
    //    actually reach `instrumented_site_fns` (never emit empty `new Map()` frames!).
    for (comp_name, owners) in comp_owner_plans {
        let Some(orig_interns) = table.get(&comp_name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let effective_owners = if comp_has_inline_loop.contains(&comp_name) {
            let Some(Ok(cur_func)) = funcs.get(&comp_name) else {
                continue;
            };
            discover_component_list_owners_post_site_rewrite(
                cur_func,
                orig_interns,
                items,
                heap,
                &reaches_instrumented,
            )
        } else {
            let Some(Ok(cur_func)) = funcs.get(&comp_name) else {
                continue;
            };
            owners
                .into_iter()
                .filter(|owner| match owner {
                    ListOwnerSite::CalleeCall { block, op_idx, .. } => {
                        cur_func.blocks[*block].op(*op_idx).is_some_and(|op| {
                            op_calls_reaches_keyed(
                                op,
                                cur_func,
                                orig_interns,
                                items,
                                &keyed_wrappers,
                                &reaches_instrumented,
                            )
                        })
                    }
                    ListOwnerSite::InlineLoop { .. } => true,
                })
                .collect()
        };
        if effective_owners.is_empty() {
            continue;
        }
        let owner_count = effective_owners.len() as u32;
        let mut next_interns = orig_interns.clone();
        let ids = ensure_synth_interns(&mut next_interns);
        let Some(Ok(func_mut)) = funcs.get_mut(&comp_name) else {
            continue;
        };
        let outcome = try_rewrite_func(func_mut, &next_interns.types, |candidate| {
            apply_list_owners_to_component(candidate, &next_interns, heap, &ids, &effective_owners)
                .map(|()| {
                    (
                        (),
                        Evidence::StructuralOnly(
                            "React keyed list-owner frame wrapping; structural SSA transformation",
                        ),
                    )
                })
        });
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(&comp_name) {
                item.jir.use_interns(next_interns);
            }
            *func_mut = updated;
            touched.insert(comp_name.clone());
            owner_counts.insert(comp_name, owner_count);
        }
    }

    (touched, owner_counts)
}

#[expect(
    clippy::too_many_arguments,
    reason = "plans and transactionally commits keyed site instrumentation for one function"
)]
fn instrument_site_fn(
    fn_name: &JsName,
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    callee_slot_box_len: &BTreeMap<JsName, u32>,
) -> Option<bool> {
    let is_c0 = facts.c0_anchors.contains_key(fn_name);
    let orig_interns = table.get(fn_name).and_then(|it| it.jir.interns())?;
    let Ok(func) = funcs.get(fn_name)? else {
        return None;
    };

    let raw_sites = discover_raw_keyed_sites(func, orig_interns, keyed_wrappers, is_c0);
    let cfg = Cfg::of(func);
    let site_loops: Vec<Option<BTreeSet<RBlockId>>> = raw_sites
        .iter()
        .map(|s| find_innermost_loop_containing(&cfg, s.block).map(|(_, lset)| lset))
        .collect();
    let mut planned: Vec<PlannedKeyedSite> = Vec::new();
    let mut claimed: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut claimed_sunk_blocks: BTreeSet<RBlockId> = BTreeSet::new();
    for (si, site) in raw_sites.into_iter().enumerate() {
        if let Some(ref my_loop) = site_loops[si] {
            let nested_inside_outer_site = site_loops.iter().enumerate().any(|(oi, other_loop)| {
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
            table,
            funcs,
            items,
            heap,
            facts,
            keyed_wrappers,
            callee_slot_box_len,
            &claimed,
            &claimed_sunk_blocks,
            site,
        ) {
            for &loc in &ps.slice_ops {
                claimed.insert(loc);
            }
            for sr in &ps.sunk_regions {
                claimed.insert(sr.alloc_op);
                claimed_sunk_blocks.extend(sr.guard_blocks.iter().copied());
                claimed_sunk_blocks.extend(sr.body_blocks.iter().copied());
                claimed_sunk_blocks.insert(sr.merge_bb);
            }
            planned.push(ps);
        }
    }
    if planned.is_empty() {
        return None;
    }

    let used_slot_box = planned.iter().any(|p| p.slot_box_len > 0);
    let mut next_interns = orig_interns.clone();
    let ids = ensure_synth_interns(&mut next_interns);
    let Ok(func_mut) = funcs.get_mut(fn_name)? else {
        return None;
    };
    let outcome = try_rewrite_func(func_mut, &next_interns.types, |candidate| {
        apply_planned_keyed_sites(candidate, &next_interns, heap, &ids, &planned).map(|()| {
            (
                (),
                Evidence::StructuralOnly(
                    "React keyed site memoization instrumentation; structural SSA transformation",
                ),
            )
        })
    });
    if let TxOutcome::Committed { func: updated, .. } = outcome {
        if let Some(item) = table.get_mut(fn_name) {
            item.jir.use_interns(next_interns);
        }
        *func_mut = updated;
        Some(used_slot_box)
    } else {
        None
    }
}

fn op_direct_or_boxref_callee(
    op: &Op,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
) -> Option<JsName> {
    if let Some(HostIntrinsic::BoxRef) = call_host_intrinsic(op, interns) {
        if let OpKind::Call { args, .. } = &op.kind {
            if let Some(&clos) = args.get(1) {
                return resolve_closure_fn_name(func.values[clos].ty, interns, items);
            }
        }
        return None;
    }
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    {
        return interns.str(*link_name).map(|s| JsName::new(s.to_owned()));
    }
    None
}

fn propagate_callers_of(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
    set: &mut BTreeSet<JsName>,
) {
    loop {
        let mut changed = false;
        for fn_name in live {
            if set.contains(fn_name) || facts.c0_anchors.contains_key(fn_name) {
                continue;
            }
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(fn_name),
                table.get(fn_name).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            if func_calls_any(func, interns, items, set) {
                set.insert(fn_name.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

fn propagate_slot_box_lens(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
    mut lens: BTreeMap<JsName, u32>,
) -> BTreeMap<JsName, u32> {
    if lens.is_empty() {
        return lens;
    }
    loop {
        let mut changed = false;
        for fn_name in live {
            if facts.c0_anchors.contains_key(fn_name) {
                continue;
            }
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(fn_name),
                table.get(fn_name).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            let mut best = lens.get(fn_name).copied().unwrap_or(0);
            for callee in direct_and_boxref_callees(func, interns, items) {
                if let Some(&clen) = lens.get(&callee) {
                    if clen > best {
                        best = clen;
                    }
                }
            }
            if best > lens.get(fn_name).copied().unwrap_or(0) {
                lens.insert(fn_name.clone(), best);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    lens
}

fn collect_reachable_from_set(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
    seeds: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let mut seen: BTreeSet<JsName> = BTreeSet::new();
    let mut work: Vec<JsName> = seeds.iter().cloned().collect();
    while let Some(cur) = work.pop() {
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
    seen
}

/// Collects eligible non-c0, non-wrapper, `facts.render_pure` `Element`-returning callees
/// reachable from outer keyed site functions (e.g. `SheetRow`, `Group`, `Line`).
fn collect_keyed_site_callees(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    site_fns: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let mut out = BTreeSet::new();
    let mut seen: BTreeSet<JsName> = BTreeSet::new();
    let mut work: Vec<JsName> = site_fns.iter().cloned().collect();
    while let Some(cur) = work.pop() {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&cur),
            table.get(&cur).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        for callee in direct_and_boxref_callees(func, interns, items) {
            if facts.c0_anchors.contains_key(&callee) || !seen.insert(callee.clone()) {
                continue;
            }
            if keyed_wrappers.contains_key(&callee) {
                work.push(callee);
                continue;
            }
            if !facts.render_pure.contains(&callee) {
                continue;
            }
            let (Some(Ok(cfunc)), Some(cinterns)) = (
                funcs.get(&callee),
                table.get(&callee).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            if is_host_handle_like(&cinterns.types, cfunc.sig.result) {
                out.insert(callee.clone());
            }
        }
    }
    out
}

/// Inspects a keyed-site function (`raw_site_fns`) and returns peer element-producer callees
/// (such as `SpecFromIterNested`'s peeled 0th `Iterator::next`) outside element-building sites
/// and strictly nested inner loops.
fn peer_keyed_site_callees(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    nested_plans: &BTreeMap<JsName, NestedListPlan>,
    calls_nested: &BTreeSet<JsName>,
    reaches_keyed_site: &BTreeSet<JsName>,
) -> Vec<JsName> {
    let raw_sites = discover_raw_keyed_sites(func, interns, keyed_wrappers, false);
    let du = build_defs_and_uses(func);
    let cfg = Cfg::of(func);
    let doms = &cfg.doms;
    let site_loops: Vec<Option<BTreeSet<RBlockId>>> = raw_sites
        .iter()
        .map(|s| find_innermost_loop_containing(&cfg, s.block).map(|(_, lset)| lset))
        .collect();

    let mut skip_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    for s in &raw_sites {
        match s.kind {
            KeyedSiteKind::WrapperCall(_) => {
                skip_ops.insert((s.block, s.op_idx));
            }
            KeyedSiteKind::InlinePropSet { el_val } => {
                if let Some(el_loc) = du.defs[el_val] {
                    skip_ops.insert(el_loc);
                }
            }
            KeyedSiteKind::DirectObjLit | KeyedSiteKind::JsxRuntime => {}
        }
    }

    let mut out = Vec::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        if let Some((_, my_loop)) = find_innermost_loop_containing(&cfg, bi) {
            let strictly_inside_site_loop = site_loops.iter().any(|other_loop| {
                other_loop
                    .as_ref()
                    .is_some_and(|ol| my_loop.len() < ol.len() && my_loop.is_subset(ol))
            });
            if strictly_inside_site_loop {
                continue;
            }
        }
        let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in 0..max_oi {
            if skip_ops.contains(&(bi, oi)) {
                continue;
            }
            let Some(op) = blk.op(oi) else {
                continue;
            };
            let Some(callee) = op_direct_or_boxref_callee(op, func, interns, items) else {
                continue;
            };
            if !reaches_keyed_site.contains(&callee)
                || keyed_wrappers.contains_key(&callee)
                || nested_plans.contains_key(&callee)
                || calls_nested.contains(&callee)
            {
                continue;
            }
            out.push(callee);
        }
    }
    out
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
                        slot_box_len: 0,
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
// Phase 1B2: Shared Function Mutation/PostDom Info & Prop-Subset Callee Sub-Scope Discovery (B2)
// =================================================================================================

struct FuncMutInfo {
    cell_stores: IndexVec<CellId, Vec<(RBlockId, usize, ValueId)>>,
    cell_uses: IndexVec<CellId, Vec<(RBlockId, usize)>>,
    cell_drop_locs: IndexVec<CellId, Vec<(RBlockId, usize, bool)>>,
    cell_mutated_in_place: IndexVec<CellId, bool>,
    val_mut_locs: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    cell_has_real_drop: IndexVec<CellId, bool>,
    move_locs: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    param_block: BTreeMap<ValueId, (RBlockId, usize)>,
    incoming: BTreeMap<(RBlockId, usize), Vec<ValueId>>,
}

/// Whether an immutable borrow (`&T` / `*const T`) of a value of type `ty` cannot introduce
/// interior mutability (deeply-`Freeze`, `&Freeze`, `&str`, `&[Freeze]`, or a closure/tuple whose
/// non-ZST elements all satisfy this predicate).
fn is_immutably_freeze_for_borrow(types: &TypeTable, ty: TypeId, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    if super::common::is_deeply_freeze_for_memo_elision(types, ty, depth) {
        return true;
    }
    let peeled = types.peeled(ty);
    let Some(desc) = types.get(peeled) else {
        return false;
    };
    if desc.layout.is_zst() {
        return true;
    }
    match &desc.kind {
        TypeKind::Reference {
            pointee,
            mutable: false,
        } => {
            let p_peeled = types.peeled(*pointee);
            matches!(types.get(p_peeled).map(|d| &d.kind), Some(TypeKind::Str))
                || matches!(
                    types.get(p_peeled).map(|d| &d.kind),
                    Some(TypeKind::Slice(elem))
                        if types.is_zst(*elem)
                            || super::common::is_deeply_freeze_for_memo_elision(
                                types,
                                *elem,
                                depth - 1,
                            )
                )
                || super::common::is_deeply_freeze_for_memo_elision(types, *pointee, depth - 1)
                || is_immutably_freeze_for_borrow(types, *pointee, depth - 1)
        }
        TypeKind::Closure { upvars, .. } => upvars
            .iter()
            .all(|&u| types.is_zst(u) || is_immutably_freeze_for_borrow(types, u, depth - 1)),
        TypeKind::Tuple(elems) => elems
            .iter()
            .all(|&e| types.is_zst(e) || is_immutably_freeze_for_borrow(types, e, depth - 1)),
        _ => false,
    }
}

fn build_func_mut_info(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    heap: &HeapPlan,
    du: &DefsAndUses,
    doms: &Dominators,
) -> FuncMutInfo {
    let types = &interns.types;
    let n_cells = func.cells.len();
    let mut cell_stores: IndexVec<CellId, Vec<(RBlockId, usize, ValueId)>> =
        IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_uses: IndexVec<CellId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_drop_locs: IndexVec<CellId, Vec<(RBlockId, usize, bool)>> =
        IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_mutated_in_place: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    let mut val_mut_locs: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), func.values.len());
    let mut cell_has_real_drop: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    let mut move_locs: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), func.values.len());
    let mut param_block: BTreeMap<ValueId, (RBlockId, usize)> = BTreeMap::new();
    let mut incoming: BTreeMap<(RBlockId, usize), Vec<ValueId>> = BTreeMap::new();

    for (b_idx, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(b_idx) {
            continue;
        }
        for (pos, &p) in blk.params.iter().enumerate() {
            param_block.insert(p, (b_idx, pos));
        }
        blk.term.for_each_target(|t| {
            for (pos, &a) in t.args.iter().enumerate() {
                incoming.entry((t.block, pos)).or_default().push(a);
            }
        });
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
                    if *mutable || !is_immutably_freeze_for_borrow(types, func.cells[*cell].ty, 8) {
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
                } if *mutable || !is_immutably_freeze_for_borrow(types, func.values[*v].ty, 8) => {
                    val_mut_locs[*v].push((b_idx, o_idx));
                }
                OpKind::Drop {
                    root: Root::Cell(cell),
                    path,
                    glue,
                } => {
                    let is_real = !is_effectively_noop_drop(
                        func,
                        interns,
                        funcs,
                        Some(heap),
                        Root::Cell(*cell),
                        path,
                        glue,
                    );
                    cell_drop_locs[*cell].push((b_idx, o_idx, is_real));
                    if is_real {
                        cell_has_real_drop[*cell] = true;
                    }
                }
                OpKind::Call { args, .. } => {
                    let mutates_first_arg = matches!(
                        call_host_intrinsic(op, interns),
                        Some(HostIntrinsic::SlotSet | HostIntrinsic::PropSet)
                    ) || super::common::decode_extern_desc(op, interns)
                        .is_some_and(|desc| {
                            matches!(
                                desc.op,
                                JsOp::Method {
                                    root: MemberRoot::Argument,
                                    ..
                                }
                            ) && matches!(
                                desc.name.as_str(),
                                "push"
                                    | "pop"
                                    | "splice"
                                    | "shift"
                                    | "unshift"
                                    | "set"
                                    | "delete"
                                    | "clear"
                                    | "reverse"
                                    | "sort"
                                    | "fill"
                            )
                        });
                    if mutates_first_arg {
                        if let Some(&recv) = args.first() {
                            let root = peel_copy_move_wrappers(func, interns, &du.defs, recv);
                            val_mut_locs[root].push((b_idx, o_idx));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    FuncMutInfo {
        cell_stores,
        cell_uses,
        cell_drop_locs,
        cell_mutated_in_place,
        val_mut_locs,
        cell_has_real_drop,
        move_locs,
        param_block,
        incoming,
    }
}

/// Computes immediate post-dominators over normal-flow edges (`Goto`, `Switch`, `Invoke.normal`)
/// among reachable blocks that can reach `RTerm::Return(_)`.
fn normal_post_dominators(
    func: &Func,
    doms: &Dominators,
    can_reach_ret: &[bool],
) -> IndexVec<RBlockId, Option<RBlockId>> {
    let n = func.blocks.len();
    let exit_node = n;
    let total = n + 1;

    // Build normal successors (`succs[b]`) and reversed-CFG successors (`rev_succs[u]`).
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); total];
    let mut rev_succs: Vec<Vec<usize>> = vec![Vec::new(); total];
    for (bi, blk) in func.blocks.iter_enumerated() {
        let u = bi.0 as usize;
        if !doms.is_reachable(bi) || !can_reach_ret[u] {
            continue;
        }
        match &blk.term {
            RTerm::Return(_) => {
                succs[u].push(exit_node);
                rev_succs[exit_node].push(u);
            }
            RTerm::Goto(t) => {
                let s = t.block.0 as usize;
                if can_reach_ret[s] {
                    succs[u].push(s);
                    rev_succs[s].push(u);
                }
            }
            RTerm::Switch { cases, default, .. } => {
                for c in cases {
                    let s = c.target.block.0 as usize;
                    if can_reach_ret[s] && !succs[u].contains(&s) {
                        succs[u].push(s);
                        rev_succs[s].push(u);
                    }
                }
                let ds = default.block.0 as usize;
                if can_reach_ret[ds] && !succs[u].contains(&ds) {
                    succs[u].push(ds);
                    rev_succs[ds].push(u);
                }
            }
            RTerm::Invoke { normal, .. } => {
                let s = normal.block.0 as usize;
                if can_reach_ret[s] {
                    succs[u].push(s);
                    rev_succs[s].push(u);
                }
            }
            RTerm::Throw(_) | RTerm::Unreachable => {}
        }
    }

    // Iterative DFS RPO on the reversed normal-flow graph starting from `exit_node`.
    let mut visited = vec![false; total];
    let mut postorder = Vec::with_capacity(total);
    let mut stack: Vec<(usize, usize)> = vec![(exit_node, 0)];
    visited[exit_node] = true;
    while let Some((u, idx)) = stack.last_mut() {
        let cur = *u;
        if *idx < rev_succs[cur].len() {
            let nxt = rev_succs[cur][*idx];
            *idx += 1;
            if !visited[nxt] {
                visited[nxt] = true;
                stack.push((nxt, 0));
            }
        } else {
            postorder.push(cur);
            stack.pop();
        }
    }
    postorder.reverse();
    let mut rpo_idx = vec![usize::MAX; total];
    for (i, &node) in postorder.iter().enumerate() {
        rpo_idx[node] = i;
    }

    const UNDEF: usize = usize::MAX;
    let mut ipdom = vec![UNDEF; total];
    ipdom[exit_node] = exit_node;

    let intersect = |mut a: usize, mut b: usize, ipdom: &[usize], rpo_idx: &[usize]| -> usize {
        while a != b {
            while rpo_idx[a] > rpo_idx[b] {
                a = ipdom[a];
            }
            while rpo_idx[b] > rpo_idx[a] {
                b = ipdom[b];
            }
        }
        a
    };

    for _ in 0..1000 {
        let mut changed = false;
        for &u in &postorder {
            if u == exit_node {
                continue;
            }
            let mut new_id = UNDEF;
            for &s in &succs[u] {
                if ipdom[s] != UNDEF {
                    new_id = if new_id == UNDEF {
                        s
                    } else {
                        intersect(new_id, s, &ipdom, &rpo_idx)
                    };
                }
            }
            if new_id != UNDEF && ipdom[u] != new_id {
                ipdom[u] = new_id;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut out = IndexVec::from_elem(None, n);
    for i in 0..n {
        if ipdom[i] != UNDEF && ipdom[i] != exit_node {
            out[RBlockId(i as u32)] = Some(RBlockId(ipdom[i] as u32));
        }
    }
    out
}

/// Checks whether a multi-block region `R` is strictly region-pure (no hooks, no writes to
/// external values or cells other than optional `extra_mutable_val`, all ops absorbable or
/// strictly `R`-internal mutations) and collects its external `ValueId` and `CellId` inputs.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "verifies multi-block SESE region purity and collects external inputs for B2 Form 2 and B3"
)]
fn check_region_pure_and_collect_inputs(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    du: &DefsAndUses,
    mut_info: &FuncMutInfo,
    doms: &Dominators,
    region_blocks: &BTreeSet<RBlockId>,
    cold_owned: &BTreeSet<RBlockId>,
    entry_bb: RBlockId,
    entry_keep_ops: &BTreeSet<usize>,
    extra_mutable_val: Option<ValueId>,
    include_entry_params_as_external: bool,
) -> Option<(Vec<ValueId>, Vec<CellId>)> {
    let types = &interns.types;
    let is_loc_in_r = |b: RBlockId, o: usize| -> bool {
        region_blocks.contains(&b) && (b != entry_bb || !entry_keep_ops.contains(&o))
    };
    let is_val_in_r = |v: ValueId| -> bool {
        if let Some((db, do_)) = du.defs[v] {
            is_loc_in_r(db, do_)
        } else if let Some(&(pb, _)) = mut_info.param_block.get(&v) {
            region_blocks.contains(&pb) && (!include_entry_params_as_external || pb != entry_bb)
        } else {
            false
        }
    };
    let is_cell_private_to_r = |c: CellId| -> bool {
        mut_info.cell_uses[c].iter().all(|&(ub, uo)| {
            !doms.is_reachable(ub) || is_loc_in_r(ub, uo) || cold_owned.contains(&ub)
        }) && mut_info.cell_drop_locs[c].iter().all(|&(ub, uo, is_real)| {
            !is_real || !doms.is_reachable(ub) || is_loc_in_r(ub, uo) || cold_owned.contains(&ub)
        })
    };
    let is_cell_alloc_private_to_r = |c: CellId| -> bool {
        is_cell_private_to_r(c)
            && mut_info.cell_drop_locs[c].iter().all(|&(ub, uo, _)| {
                !doms.is_reachable(ub) || is_loc_in_r(ub, uo) || cold_owned.contains(&ub)
            })
    };

    let mut ext_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut ext_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut mut_allowed_vals: BTreeSet<ValueId> = BTreeSet::new();
    if let Some(ev) = extra_mutable_val {
        mut_allowed_vals.insert(ev);
    }

    for &b in region_blocks {
        let blk = &func.blocks[b];
        let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in 0..max_oi {
            if b == entry_bb && entry_keep_ops.contains(&oi) {
                continue;
            }
            let op = blk.op(oi)?;
            match &op.kind {
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Unary { .. }
                | OpKind::Binary { .. }
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::Deref(_)
                | OpKind::SliceView { .. }
                | OpKind::Assert { .. }
                | OpKind::VtableEq { .. } => {}
                OpKind::Intrinsic { name, args, .. } => {
                    let iname = interns.str(*name)?;
                    if iname.starts_with("atomic_")
                        || iname.starts_with("volatile_")
                        || matches!(iname, "abort" | "breakpoint")
                    {
                        return None;
                    }
                    if matches!(iname, "copy" | "copy_nonoverlapping") {
                        let dst = *args.get(1)?;
                        if !is_val_in_r(dst) && !mut_allowed_vals.contains(&dst) {
                            return None;
                        }
                    } else if matches!(iname, "write_bytes" | "write_via_move") {
                        let dst = *args.first()?;
                        if !is_val_in_r(dst) && !mut_allowed_vals.contains(&dst) {
                            return None;
                        }
                    }
                }
                OpKind::Cast { to, v: src, .. } => {
                    if is_mut_ref_or_mut_ptr(types, *to)
                        && !is_val_in_r(*src)
                        && !mut_allowed_vals.contains(src)
                    {
                        return None;
                    }
                }
                OpKind::CellAlloc(c) => {
                    if !is_cell_alloc_private_to_r(*c) {
                        return None;
                    }
                }
                OpKind::CellStore { cell: c, .. } => {
                    if !is_cell_private_to_r(*c) {
                        return None;
                    }
                }
                OpKind::CellLoad(c) => {
                    if !is_cell_private_to_r(*c) {
                        if mut_info.cell_mutated_in_place[*c] || mut_info.cell_stores[*c].len() != 1
                        {
                            return None;
                        }
                        let (sbi, soi, _) = mut_info.cell_stores[*c][0];
                        if !doms.dominates(sbi, entry_bb)
                            || (sbi == entry_bb && !entry_keep_ops.contains(&soi))
                        {
                            return None;
                        }
                        ext_cells.insert(*c);
                    }
                }
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    if !is_val_in_r(*base) && !mut_allowed_vals.contains(base) {
                        return None;
                    }
                }
                OpKind::BorrowView { root, mutable, .. }
                | OpKind::RawView { root, mutable, .. } => match root {
                    Root::Value(v) => {
                        if *mutable && !is_val_in_r(*v) && !mut_allowed_vals.contains(v) {
                            return None;
                        }
                    }
                    Root::Cell(c) => {
                        if *mutable {
                            if !is_cell_private_to_r(*c) {
                                return None;
                            }
                        } else if !is_cell_private_to_r(*c) {
                            if mut_info.cell_mutated_in_place[*c]
                                || mut_info.cell_stores[*c].len() != 1
                            {
                                return None;
                            }
                            let (sbi, soi, _) = mut_info.cell_stores[*c][0];
                            if !doms.dominates(sbi, entry_bb)
                                || (sbi == entry_bb && !entry_keep_ops.contains(&soi))
                            {
                                return None;
                            }
                            ext_cells.insert(*c);
                        }
                    }
                },
                OpKind::StoreThrough { ptr, .. } => {
                    if !is_val_in_r(*ptr) && !mut_allowed_vals.contains(ptr) {
                        return None;
                    }
                }
                OpKind::Drop { root, path, glue } => {
                    if !is_effectively_noop_drop(
                        func,
                        interns,
                        funcs,
                        Some(heap),
                        *root,
                        path,
                        glue,
                    ) {
                        return None;
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if is_memo_cache_alloc(op, interns).is_some()
                        || is_direct_react_hook_call(op, interns)
                    {
                        return None;
                    }
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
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
                            | HostIntrinsic::Callback4 => {}
                            HostIntrinsic::PropSet | HostIntrinsic::SlotSet if args.len() == 3 => {
                                let root =
                                    peel_copy_move_wrappers(func, interns, &du.defs, args[0]);
                                if !is_val_in_r(root) && !mut_allowed_vals.contains(&root) {
                                    return None;
                                }
                            }
                            HostIntrinsic::BoxRef if args.len() == 2 => {
                                let cfn = resolve_closure_fn_name(
                                    func.values[args[1]].ty,
                                    interns,
                                    items,
                                )?;
                                if !facts.render_pure.contains(&cfn) {
                                    return None;
                                }
                            }
                            _ => return None,
                        }
                    } else if matches!(callee, RCallee::Nop)
                        || is_jsx_element_creation_call(op, interns)
                        || matches!(
                            semantic,
                            CallSemantic::GlobalAllocator | CallSemantic::Standard(_)
                        )
                    {
                        // Standard/allocator/JSX calls are safe because every `&mut`/`*mut`
                        // value inside `R` originates strictly from `R`-internal allocations or
                        // `extra_mutable_val`.
                    } else if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                        (semantic, callee)
                    {
                        let cname = interns.str(*link_name)?;
                        if !facts.render_pure.contains(cname) && !facts.arg_mut_pure.contains(cname)
                        {
                            return None;
                        }
                    } else {
                        let desc = super::common::decode_extern_desc(op, interns)?;
                        let is_read_only_extern = matches!(
                            desc.op,
                            JsOp::Get { .. } | JsOp::Index { .. } | JsOp::Has { .. }
                        );
                        let is_internal_arr_push = matches!(
                            desc.op,
                            JsOp::Method {
                                root: MemberRoot::Argument,
                                ..
                            }
                        ) && desc.name == "push"
                            && args
                                .first()
                                .is_some_and(|&a| is_val_in_r(a) || mut_allowed_vals.contains(&a));
                        if !is_read_only_extern && !is_internal_arr_push {
                            return None;
                        }
                    }
                }
                _ => return None,
            }

            // Collect external value uses of `op`.
            let mut bad_mut_ext = false;
            op.kind.for_each_use(|u| {
                if types.is_zst(func.values[u].ty)
                    || is_val_in_r(u)
                    || Some(u) == extra_mutable_val
                    || is_zero_cost_leaf_val(func, interns, du, u)
                {
                    return;
                }
                if contains_mut_ref_or_mut_ptr(types, func.values[u].ty, 6) {
                    bad_mut_ext = true;
                    return;
                }
                ext_vals.insert(u);
            });
            if bad_mut_ext {
                return None;
            }
        }

        // Also collect external value uses in `blk.term`.
        let mut bad_term_ext = false;
        blk.term.for_each_use(|u| {
            if types.is_zst(func.values[u].ty)
                || is_val_in_r(u)
                || Some(u) == extra_mutable_val
                || is_zero_cost_leaf_val(func, interns, du, u)
            {
                return;
            }
            if contains_mut_ref_or_mut_ptr(types, func.values[u].ty, 6) {
                bad_term_ext = true;
                return;
            }
            ext_vals.insert(u);
        });
        if bad_term_ext {
            return None;
        }
    }

    Some((
        ext_vals.into_iter().collect(),
        ext_cells.into_iter().collect(),
    ))
}

/// Returns `true` if `op` constructs a fresh JS object/element/closure whose `HandleStrictEq`
/// (`===`) identity is brand new on every execution, so caching a sub-scope keyed on it would
/// always miss.
fn is_fresh_uncached_dep_op(op: &Op, interns: &Interns) -> bool {
    if is_jsx_element_creation_call(op, interns) {
        return true;
    }
    matches!(
        call_host_intrinsic(op, interns),
        Some(
            HostIntrinsic::ObjLit
                | HostIntrinsic::ArrLit
                | HostIntrinsic::BoxNew
                | HostIntrinsic::Callback0
                | HostIntrinsic::Callback1
                | HostIntrinsic::Callback2
                | HostIntrinsic::Callback3
                | HostIntrinsic::Callback4
        )
    )
}

/// Computes the set of non-ZST entry parameters transitively read by `deps`.
fn used_entry_params_of_deps(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    mut_info: &FuncMutInfo,
    doms: &Dominators,
    deps: &[KeyedDep],
    prior_scopes: &[KeyedSubScope],
) -> BTreeSet<ValueId> {
    let entry_non_zst: BTreeSet<ValueId> = func.blocks[RBlockId(0)]
        .params
        .iter()
        .copied()
        .filter(|&p| !interns.types.is_zst(func.values[p].ty))
        .collect();
    let mut used = BTreeSet::new();
    let mut work: Vec<ValueId> = Vec::new();
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();

    let push_dep = |dep: &KeyedDep, work: &mut Vec<ValueId>| match *dep {
        KeyedDep::Val(v, _) | KeyedDep::RefDeref(v, _) | KeyedDep::ClosureUpvar { base: v, .. } => {
            work.push(v)
        }
        KeyedDep::CellLoad(c, _) => {
            for &(_, _, sv) in &mut_info.cell_stores[c] {
                work.push(sv);
            }
        }
        KeyedDep::DiamondArmTag(_) | KeyedDep::GuardedCond(_) => {}
    };

    for dep in deps {
        push_dep(dep, &mut work);
    }

    while let Some(v) = work.pop() {
        if !seen.insert(v) || seen.len() > 512 {
            continue;
        }
        if entry_non_zst.contains(&v) {
            used.insert(v);
            continue;
        }
        // Prior pure sub-scopes summarize all external inputs to their `out_val`.
        if let Some(sc) = prior_scopes.iter().find(|sc| sc.out_val == v) {
            for d in &sc.deps {
                push_dep(d, &mut work);
            }
            continue;
        }
        // Trace in-place mutations on containers (e.g. `vec.push(elem)` / `&mut vec` calls) so
        // values flowing into a mutated aggregate/Vec contribute their entry-param provenance.
        for &(mb, mo) in &mut_info.val_mut_locs[v] {
            if let Some(mop) = func.blocks[mb].op(mo) {
                mop.kind.for_each_use(|u| work.push(u));
                if matches!(mop.kind, OpKind::BorrowView { .. } | OpKind::RawView { .. }) {
                    if let Some(ref_val) = mop.result {
                        for &(ub, uo) in &du.uses[ref_val] {
                            if let Some(uop) = func.blocks[ub].op(uo) {
                                uop.kind.for_each_use(|u| work.push(u));
                            }
                        }
                    }
                }
            }
        }
        if let Some((db, do_)) = du.defs[v] {
            if let Some(op) = func.blocks[db].op(do_) {
                match &op.kind {
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => {
                        for &(_, _, sv) in &mut_info.cell_stores[*c] {
                            work.push(sv);
                        }
                        for &(ub, uo) in &mut_info.cell_uses[*c] {
                            if let Some(uop) = func.blocks[ub].op(uo) {
                                if matches!(
                                    uop.kind,
                                    OpKind::BorrowView { mutable: true, .. }
                                        | OpKind::RawView { mutable: true, .. }
                                ) {
                                    if let Some(ref_val) = uop.result {
                                        for &(rub, ruo) in &du.uses[ref_val] {
                                            if let Some(ruop) = func.blocks[rub].op(ruo) {
                                                ruop.kind.for_each_use(|u| work.push(u));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                op.kind.for_each_use(|u| work.push(u));
            }
        } else if let Some(&(pbi, ppos)) = mut_info.param_block.get(&v) {
            if pbi != RBlockId(0) {
                if let Some(in_args) = mut_info.incoming.get(&(pbi, ppos)) {
                    for &a in in_args {
                        if a != v {
                            work.push(a);
                        }
                    }
                }
                // Include branch scrutinees controlling a multi-predecessor join block param
                // (e.g. `if pinned { "pinned" } else if selected { "selected" } else { "normal" }`).
                if let Some(idom) = doms.idom[pbi] {
                    for (cand_bi, cand_blk) in func.blocks.iter_enumerated() {
                        if doms.is_reachable(cand_bi)
                            && doms.dominates(idom, cand_bi)
                            && cand_bi != pbi
                            && !doms.dominates(pbi, cand_bi)
                        {
                            if let RTerm::Switch { scrut, .. } = cand_blk.term {
                                work.push(scrut);
                            }
                        }
                    }
                }
            }
        }
    }
    used
}

fn collect_ret_roots(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    mut_info: &FuncMutInfo,
    doms: &Dominators,
) -> BTreeSet<ValueId> {
    func.blocks
        .iter_enumerated()
        .filter_map(|(bi, b)| {
            if !doms.is_reachable(bi) {
                return None;
            }
            match b.term {
                RTerm::Return(Some(v)) => {
                    let mut root = peel_copy_move_wrappers(func, interns, &du.defs, v);
                    if let Some((db, do_)) = du.defs[root] {
                        if let Some(Op {
                            kind: OpKind::CellLoad(c),
                            ..
                        }) = func.blocks[db].op(do_)
                        {
                            if !mut_info.cell_mutated_in_place[*c]
                                && mut_info.cell_stores[*c].len() == 1
                            {
                                root = peel_copy_move_wrappers(
                                    func,
                                    interns,
                                    &du.defs,
                                    mut_info.cell_stores[*c][0].2,
                                );
                            }
                        }
                    }
                    Some(root)
                }
                _ => None,
            }
        })
        .collect()
}

/// Discovers non-overlapping prop-subset derived sub-scopes inside an outer keyed site callee
/// (`Form 1` call-anchored straight-line scopes + `Form 2` pure SESE multi-block / loop regions).
#[expect(
    clippy::too_many_arguments,
    reason = "discovers Form 1 straight-line and Form 2 pure SESE prop-subset scopes inside keyed callees"
)]
fn discover_callee_sub_scopes(
    fn_name: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    nested_plan: Option<&NestedListPlan>,
) -> Vec<KeyedSubScope> {
    let (Some(Ok(func)), Some(interns)) = (
        funcs.get(fn_name),
        table.get(fn_name).and_then(|it| it.jir.interns()),
    ) else {
        return Vec::new();
    };
    let types = &interns.types;
    let total_non_zst_params = func.blocks[RBlockId(0)]
        .params
        .iter()
        .filter(|&&p| !types.is_zst(func.values[p].ty))
        .count();
    if total_non_zst_params < 2 {
        return Vec::new();
    }

    let cfg = Cfg::of(func);
    let doms = &cfg.doms;
    let in_loop = cfg.looping_blocks();
    let du = build_defs_and_uses(func);
    let mut_info = build_func_mut_info(func, interns, funcs, heap, &du, doms);
    let can_reach_ret = can_reach_return(func);
    let ipdom = normal_post_dominators(func, doms, &can_reach_ret);

    let ret_blocks: Vec<RBlockId> = func
        .blocks
        .iter_enumerated()
        .filter_map(|(bi, b)| {
            (doms.is_reachable(bi) && matches!(b.term, RTerm::Return(_))).then_some(bi)
        })
        .collect();
    let ret_roots = collect_ret_roots(func, interns, &du, &mut_info, doms);

    let mut scopes: Vec<KeyedSubScope> = Vec::new();
    let mut claimed_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut claimed_blocks: BTreeSet<RBlockId> = BTreeSet::new();
    if let Some(np) = nested_plan {
        claimed_ops.insert((np.list_call_block, np.list_call_oi));
    }

    let dominates_all_rets =
        |b: RBlockId| !ret_blocks.is_empty() && ret_blocks.iter().all(|&rb| doms.dominates(b, rb));
    let precedes_nested_loc = |b: RBlockId, oi: usize| -> bool {
        match nested_plan {
            None => true,
            Some(np) => {
                doms.dominates(b, np.list_call_block)
                    && (b != np.list_call_block || oi < np.list_call_oi)
            }
        }
    };

    // Pass 1 (Form 1): Call-anchored straight-line derived scopes in non-loop blocks dominating
    // all returns (in RPO order, anchored at `RBlockId(0)` first).
    let rpo_blocks: Vec<RBlockId> = doms.rpo.clone();
    for &bi in &rpo_blocks {
        if in_loop[bi.0 as usize] || !dominates_all_rets(bi) {
            continue;
        }
        let blk = &func.blocks[bi];
        let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in 0..max_oi {
            if claimed_ops.contains(&(bi, oi)) || !precedes_nested_loc(bi, oi) {
                continue;
            }
            let is_invoke = oi == blk.plain_ops.len();
            if is_invoke
                && !matches!(
                    &blk.term,
                    RTerm::Invoke { normal, unwind, .. }
                        if normal.args.is_empty() && unwind.args.is_empty()
                )
            {
                continue;
            }
            let Some(op) = blk.op(oi) else {
                continue;
            };
            let Some(out_val) = op.result else {
                continue;
            };
            if ret_roots.contains(&out_val) {
                continue;
            }
            let eligible_anchor = match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic: CallSemantic::Ordinary,
                    ..
                } => interns.str(*link_name).is_some_and(|c| {
                    facts.render_pure.contains(c) && facts.nontrivial_fn.contains(c)
                }),
                OpKind::Call { args, .. }
                    if call_host_intrinsic(op, interns) == Some(HostIntrinsic::BoxRef) =>
                {
                    args.get(1)
                        .and_then(|&c| resolve_closure_fn_name(func.values[c].ty, interns, items))
                        .is_some_and(|cfn| facts.render_pure.contains(&cfn))
                }
                _ => op_produces_jsx(op, func, interns, &du.defs, items, facts),
            };
            if !eligible_anchor {
                continue;
            }

            let out_ty = func.values[out_val].ty;
            let use_raw_js = if is_cacheable_result_ty(types, out_ty) {
                !is_direct_strict_eq_slot_ty(types, out_ty)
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
                true
            } else {
                continue;
            };

            if let Some(scope) = plan_callee_form1_scope(
                func,
                interns,
                funcs,
                heap,
                facts,
                &du,
                &mut_info,
                doms,
                &in_loop,
                &claimed_ops,
                &scopes,
                bi,
                oi,
                is_invoke,
                out_val,
                out_ty,
                use_raw_js,
                total_non_zst_params,
            ) {
                if let KeyedSubScopeKind::StraightLine {
                    ref slice_ops,
                    ref noop_drops_to_erase,
                    ..
                } = scope.kind
                {
                    for &loc in slice_ops {
                        claimed_ops.insert(loc);
                    }
                    for &loc in noop_drops_to_erase {
                        claimed_ops.insert(loc);
                    }
                }
                scopes.push(scope);
            }
        }
    }

    // Pass 2 (Form 2): Pure SESE multi-block / loop regions with single live-out.
    for &entry_bb in &rpo_blocks {
        if in_loop[entry_bb.0 as usize]
            || claimed_blocks.contains(&entry_bb)
            || !can_reach_ret[entry_bb.0 as usize]
        {
            continue;
        }
        let mut cur_exit = ipdom[entry_bb];
        for _ in 0..64 {
            let Some(exit_bb) = cur_exit else {
                break;
            };
            cur_exit = ipdom[exit_bb];
            if in_loop[exit_bb.0 as usize]
                || !doms.dominates(entry_bb, exit_bb)
                || func.blocks[exit_bb].params.len() > 1
            {
                continue;
            }
            if let Some(np) = nested_plan {
                if !doms.dominates(exit_bb, np.list_call_block) {
                    continue;
                }
            }

            if let Some(scope) = plan_callee_form2_sese_scope(
                fn_name,
                func,
                interns,
                table,
                funcs,
                live,
                items,
                heap,
                facts,
                &du,
                &mut_info,
                doms,
                &in_loop,
                &can_reach_ret,
                &claimed_ops,
                &claimed_blocks,
                &scopes,
                nested_plan,
                entry_bb,
                exit_bb,
                total_non_zst_params,
            ) {
                if let KeyedSubScopeKind::SeseRegion {
                    ref region_blocks,
                    ref entry_keep_ops,
                    ..
                } = scope.kind
                {
                    for &rb in region_blocks {
                        if rb != entry_bb {
                            claimed_blocks.insert(rb);
                        }
                        let blk = &func.blocks[rb];
                        let m_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
                        for oi in 0..m_oi {
                            if rb == entry_bb && entry_keep_ops.contains(&oi) {
                                continue;
                            }
                            claimed_ops.insert((rb, oi));
                        }
                    }
                }
                scopes.push(scope);
                break;
            }
        }
    }

    scopes
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "plans a Form 1 call-anchored straight-line prop-subset scope inside a keyed callee"
)]
fn plan_callee_form1_scope(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    du: &DefsAndUses,
    mut_info: &FuncMutInfo,
    doms: &Dominators,
    in_loop: &[bool],
    claimed: &BTreeSet<(RBlockId, usize)>,
    prior_scopes: &[KeyedSubScope],
    bi: RBlockId,
    anchor_oi: usize,
    anchor_is_invoke: bool,
    out_val: ValueId,
    out_ty: TypeId,
    use_raw_js: bool,
    total_non_zst_params: usize,
) -> Option<KeyedSubScope> {
    let types = &interns.types;
    let anchor_op = func.blocks[bi].op(anchor_oi)?;
    let is_in_window = |b: RBlockId, o: usize| -> bool {
        b == bi && o < anchor_oi && !in_loop[b.0 as usize] && doms.is_reachable(b)
    };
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

    let mut slice_set: BTreeSet<(RBlockId, usize)> = BTreeSet::from([(bi, anchor_oi)]);
    let mut local_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut dep_set: BTreeSet<KeyedDep> = BTreeSet::new();
    let mut worklist: Vec<ValueId> = Vec::new();
    anchor_op.kind.for_each_use(|u| worklist.push(u));

    let mut visited: BTreeSet<ValueId> = BTreeSet::new();
    let mut deferred_multi: BTreeSet<ValueId> = BTreeSet::new();
    let mut finalized_ext: BTreeSet<ValueId> = BTreeSet::new();

    loop {
        while let Some(v) = worklist.pop() {
            if !visited.insert(v) {
                continue;
            }
            let v_ty = func.values[v].ty;
            if types.is_zst(v_ty) || is_zero_cost_leaf_val(func, interns, du, v) {
                continue;
            }
            if !mut_info.val_mut_locs[v].is_empty()
                && try_absorb_fresh_objlit_with_propsets(
                    v,
                    func,
                    interns,
                    du,
                    mut_info,
                    doms,
                    &is_in_window,
                    &is_noop_drop_loc,
                    claimed,
                    &BTreeSet::new(),
                    &mut slice_set,
                    &mut worklist,
                )
            {
                continue;
            }
            if mut_info.val_mut_locs[v]
                .iter()
                .all(|loc| slice_set.contains(loc))
            {
                if let Some((def_bi, def_oi)) = du.defs[v] {
                    if is_in_window(def_bi, def_oi) && !claimed.contains(&(def_bi, def_oi)) {
                        if let Some(def_op) = func.blocks[def_bi].op(def_oi) {
                            let single_use = !du.term_uses[v]
                                && du.uses[v]
                                    .iter()
                                    .filter(|&&(ub, _)| doms.is_reachable(ub))
                                    .all(|&(ub, uo)| {
                                        slice_set.contains(&(ub, uo)) || is_noop_drop_loc(ub, uo)
                                    });
                            let stop_here =
                                is_static_str_erase(func, interns, du, mut_info, heap, def_op)
                                    || is_dep_leaf_projection(
                                        func,
                                        interns,
                                        heap,
                                        du,
                                        mut_info,
                                        facts,
                                        &is_in_window,
                                        v_ty,
                                        def_op,
                                    );
                            let absorbable =
                                !stop_here && op_is_keyed_absorbable(def_op, func, interns, facts);
                            if absorbable && !single_use && !finalized_ext.contains(&v) {
                                deferred_multi.insert(v);
                                continue;
                            }
                            if single_use && absorbable {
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
                                        if !path.is_empty()
                                            || mut_info.cell_stores[*cell].len() != 1
                                        {
                                            return None;
                                        }
                                        let (sbi, soi, sv) = mut_info.cell_stores[*cell][0];
                                        if *mutable {
                                            if !is_in_window(sbi, soi)
                                                || claimed.contains(&(sbi, soi))
                                                || mut_info.cell_has_real_drop[*cell]
                                                || !mut_info.cell_uses[*cell].iter().all(|loc| {
                                                    *loc == (def_bi, def_oi)
                                                        || *loc == (sbi, soi)
                                                        || slice_set.contains(loc)
                                                })
                                            {
                                                return None;
                                            }
                                            slice_set.insert((def_bi, def_oi));
                                            slice_set.insert((sbi, soi));
                                            local_cells.insert(*cell);
                                            worklist.push(sv);
                                            continue;
                                        }
                                        if !mut_info.cell_mutated_in_place[*cell]
                                            && doms.dominates(sbi, bi)
                                            && (sbi != bi || soi < anchor_oi)
                                        {
                                            if eq_class_of(interns, heap, func.cells[*cell].ty)
                                                .is_comparable()
                                            {
                                                dep_set.insert(KeyedDep::CellLoad(
                                                    *cell,
                                                    func.cells[*cell].ty,
                                                ));
                                            } else {
                                                worklist.push(sv);
                                            }
                                            slice_set.insert((def_bi, def_oi));
                                            continue;
                                        }
                                        return None;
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
                                        if !path.is_empty()
                                            || du.term_uses[*base]
                                            || !du.uses[*base].iter().all(|loc| {
                                                *loc == (def_bi, def_oi) || slice_set.contains(loc)
                                            })
                                        {
                                            return None;
                                        }
                                        slice_set.insert((def_bi, def_oi));
                                        worklist.push(*base);
                                        continue;
                                    }
                                    OpKind::CellLoad(cell) => {
                                        if mut_info.cell_mutated_in_place[*cell]
                                            || mut_info.cell_stores[*cell].len() != 1
                                        {
                                            return None;
                                        }
                                        let (sbi, soi, sv) = mut_info.cell_stores[*cell][0];
                                        if !doms.dominates(sbi, bi)
                                            || (sbi == bi && soi >= anchor_oi)
                                        {
                                            return None;
                                        }
                                        if eq_class_of(interns, heap, func.cells[*cell].ty)
                                            .is_comparable()
                                        {
                                            dep_set.insert(KeyedDep::CellLoad(
                                                *cell,
                                                func.cells[*cell].ty,
                                            ));
                                        } else {
                                            worklist.push(sv);
                                        }
                                        slice_set.insert((def_bi, def_oi));
                                        continue;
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

            add_value_or_ref_dep(
                v,
                func,
                interns,
                heap,
                du,
                doms,
                bi,
                anchor_oi,
                &mut_info.cell_stores,
                &mut_info.cell_mutated_in_place,
                &mut_info.val_mut_locs,
                &mut dep_set,
                &mut worklist,
            )
            .ok()?;
        }

        let ready: Vec<ValueId> = deferred_multi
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
                deferred_multi.remove(&dv);
                visited.remove(&dv);
                worklist.push(dv);
            }
            continue;
        }
        if deferred_multi.is_empty() {
            break;
        }
        let rem: Vec<ValueId> = std::mem::take(&mut deferred_multi).into_iter().collect();
        for dv in rem {
            finalized_ext.insert(dv);
            visited.remove(&dv);
            worklist.push(dv);
        }
    }

    if dep_set.len() > MAX_KEYED_DEPS {
        return None;
    }

    // Safety checks: exclusive uses, no move-past, local cell exclusivity, dep dominance.
    let mut noop_drops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    for &(sb, so) in &slice_set {
        if (sb, so) == (bi, anchor_oi) {
            continue;
        }
        if let Some(res) = func.blocks[sb].op(so).and_then(|o| o.result) {
            if du.term_uses[res] {
                return None;
            }
            for &(ub, uo) in &du.uses[res] {
                if !doms.is_reachable(ub) || slice_set.contains(&(ub, uo)) {
                    continue;
                }
                if is_noop_drop_loc(ub, uo) {
                    noop_drops.insert((ub, uo));
                } else {
                    return None;
                }
            }
        }
        let mut bad_move = false;
        if let Some(sop) = func.blocks[sb].op(so) {
            sop.kind.for_each_use(|u| {
                for &(mb, mo) in &mut_info.move_locs[u] {
                    if !slice_set.contains(&(mb, mo))
                        && !(doms.dominates(bi, mb) && (mb != bi || mo > anchor_oi))
                    {
                        bad_move = true;
                    }
                }
            });
        }
        if bad_move {
            return None;
        }
    }
    for cell in &local_cells {
        if mut_info.cell_stores[*cell]
            .iter()
            .any(|&(sb, so, _)| !slice_set.contains(&(sb, so)))
        {
            return None;
        }
    }
    for dep in &dep_set {
        let v_opt = match *dep {
            KeyedDep::Val(v, _)
            | KeyedDep::RefDeref(v, _)
            | KeyedDep::ClosureUpvar { base: v, .. } => Some(v),
            KeyedDep::CellLoad(_, _) => None,
            KeyedDep::DiamondArmTag(_) | KeyedDep::GuardedCond(_) => return None,
        };
        if let Some(v) = v_opt {
            if let Some((db, do_)) = du.defs[v] {
                if slice_set.contains(&(db, do_))
                    || !doms.dominates(db, bi)
                    || (db == bi && do_ >= anchor_oi)
                {
                    return None;
                }
                let peeled = peel_copy_move_wrappers(func, interns, &du.defs, v);
                if let Some((pb, po)) = du.defs[peeled] {
                    if func.blocks[pb]
                        .op(po)
                        .is_some_and(|op| is_fresh_uncached_dep_op(op, interns))
                    {
                        return None;
                    }
                }
            } else if let Some(&(pb, _)) = mut_info.param_block.get(&v) {
                if !doms.dominates(pb, bi) {
                    return None;
                }
            } else {
                return None;
            }
        }
    }

    let deps: Vec<KeyedDep> = dep_set.into_iter().collect();
    let used_params =
        used_entry_params_of_deps(func, interns, du, mut_info, doms, &deps, prior_scopes);
    if used_params.len() >= total_non_zst_params {
        return None;
    }

    let mut slice_ops: Vec<(RBlockId, usize)> = slice_set.into_iter().collect();
    slice_ops.sort_by_key(|&(_, o)| o);

    Some(KeyedSubScope {
        kind: KeyedSubScopeKind::StraightLine {
            anchor_block: bi,
            anchor_oi,
            anchor_is_invoke,
            slice_ops,
            noop_drops_to_erase: noop_drops.into_iter().collect(),
        },
        out_val,
        out_ty,
        use_raw_js,
        deps,
        base_slot: 0,
    })
}

fn op_used_cell_in_keyed(kind: &OpKind) -> Option<CellId> {
    match kind {
        OpKind::CellLoad(c)
        | OpKind::CellStore { cell: c, .. }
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
        } => Some(*c),
        _ => None,
    }
}

fn is_freely_hoistable_in_entry(op: &Op, func: &Func, interns: &Interns) -> bool {
    let mut uses_ref_or_ptr = false;
    op.kind.for_each_use(|u| {
        if super::common::is_any_ref_or_ptr(&interns.types, func.values[u].ty) {
            uses_ref_or_ptr = true;
        }
    });
    if uses_ref_or_ptr {
        return false;
    }
    match &op.kind {
        OpKind::Const(_)
        | OpKind::CellAlloc(_)
        | OpKind::Copy(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::VtableEq { .. } => true,
        OpKind::Unary { op, .. } => matches!(op, UnaryOp::Not),
        OpKind::Binary { op, .. } => {
            !matches!(op, BinaryOp::Div | BinaryOp::Rem | BinaryOp::Offset)
        }
        OpKind::Cast { to, .. } => !is_mut_ref_or_mut_ptr(&interns.types, *to),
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

/// Partitions `entry_bb.plain_ops` into ops that MUST stay before the Form 2 cache check
/// (`entry_keep_ops`) vs ops that move into `region_entry_bb` (skipped on cache hit).
#[expect(
    clippy::too_many_arguments,
    reason = "computes dependency- and order-preserving entry_bb partition for Form 2 SESE memoization"
)]
fn partition_form2_entry_ops(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    mut_info: &FuncMutInfo,
    doms: &Dominators,
    region_blocks: &BTreeSet<RBlockId>,
    cold_owned: &BTreeSet<RBlockId>,
    claimed_ops: &BTreeSet<(RBlockId, usize)>,
    entry_bb: RBlockId,
    excluded_out: Option<ValueId>,
    has_external_use: &impl Fn(ValueId) -> bool,
) -> BTreeSet<usize> {
    let ops = &func.blocks[entry_bb].plain_ops;
    let n = ops.len();
    let in_r_or_cold_block = |b: RBlockId| region_blocks.contains(&b) || cold_owned.contains(&b);

    let cell_used_or_any_dropped_outside = |c: CellId| -> bool {
        mut_info.cell_uses[c]
            .iter()
            .any(|&(ub, _)| doms.is_reachable(ub) && !in_r_or_cold_block(ub))
            || mut_info.cell_drop_locs[c]
                .iter()
                .any(|&(ub, _, _)| doms.is_reachable(ub) && !in_r_or_cold_block(ub))
    };
    let cell_used_or_real_dropped_outside = |c: CellId| -> bool {
        mut_info.cell_uses[c]
            .iter()
            .any(|&(ub, _)| doms.is_reachable(ub) && !in_r_or_cold_block(ub))
            || mut_info.cell_drop_locs[c].iter().any(|&(ub, _, is_real)| {
                is_real && doms.is_reachable(ub) && !in_r_or_cold_block(ub)
            })
    };

    let mut keep: BTreeSet<usize> = BTreeSet::new();
    for (oi, op) in ops.iter().enumerate() {
        if claimed_ops.contains(&(entry_bb, oi)) {
            keep.insert(oi);
            continue;
        }
        if op
            .result
            .is_some_and(|r| Some(r) != excluded_out && has_external_use(r))
        {
            keep.insert(oi);
            continue;
        }
        match &op.kind {
            OpKind::CellAlloc(c) if cell_used_or_any_dropped_outside(*c) => {
                keep.insert(oi);
            }
            OpKind::CellStore { cell: c, .. }
            | OpKind::BorrowView {
                root: Root::Cell(c),
                mutable: true,
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                mutable: true,
                ..
            }
            | OpKind::Drop {
                root: Root::Cell(c),
                ..
            } if cell_used_or_real_dropped_outside(*c) => {
                keep.insert(oi);
            }
            OpKind::SetField { base: v, .. }
            | OpKind::SetDiscriminant { base: v, .. }
            | OpKind::BorrowView {
                root: Root::Value(v),
                mutable: true,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                mutable: true,
                ..
            } if Some(*v) != excluded_out
                && (du.defs[*v].is_none_or(|(db, _)| db != entry_bb) || has_external_use(*v)) =>
            {
                keep.insert(oi);
            }
            _ => {}
        }
    }

    // Close backward over SSA defs, cell alloc/writes, value mutations, and non-hoistable barriers.
    loop {
        let prev_len = keep.len();
        let snapshot: Vec<usize> = keep.iter().copied().collect();
        for oi in snapshot {
            let op = &ops[oi];
            op.kind.for_each_use(|u| {
                if let Some((db, do_)) = du.defs[u] {
                    if db == entry_bb && do_ < n {
                        keep.insert(do_);
                    }
                }
                for &(mb, mo) in &mut_info.val_mut_locs[u] {
                    if mb == entry_bb && mo < oi {
                        keep.insert(mo);
                    }
                }
            });
            if let Some(c) = op_used_cell_in_keyed(&op.kind) {
                for (prev_oi, prev_op) in ops.iter().enumerate().take(oi) {
                    let touches_c = matches!(
                        &prev_op.kind,
                        OpKind::CellAlloc(pc)
                            | OpKind::CellStore { cell: pc, .. }
                            | OpKind::BorrowView {
                                root: Root::Cell(pc),
                                mutable: true,
                                ..
                            }
                            | OpKind::RawView {
                                root: Root::Cell(pc),
                                mutable: true,
                                ..
                            }
                            | OpKind::Drop {
                                root: Root::Cell(pc),
                                ..
                            } if *pc == c
                    );
                    if touches_c {
                        keep.insert(prev_oi);
                    }
                }
            }
            if !is_freely_hoistable_in_entry(op, func, interns) {
                for prev_oi in 0..oi {
                    keep.insert(prev_oi);
                }
            }
        }
        if keep.len() == prev_len {
            break;
        }
    }

    keep
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "plans a Form 2 pure SESE multi-block / loop prop-subset scope inside a keyed callee"
)]
fn plan_callee_form2_sese_scope(
    fn_name: &JsName,
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    du: &DefsAndUses,
    mut_info: &FuncMutInfo,
    doms: &Dominators,
    in_loop: &[bool],
    can_reach_ret: &[bool],
    claimed_ops: &BTreeSet<(RBlockId, usize)>,
    claimed_blocks: &BTreeSet<RBlockId>,
    prior_scopes: &[KeyedSubScope],
    nested_plan: Option<&NestedListPlan>,
    entry_bb: RBlockId,
    exit_bb: RBlockId,
    total_non_zst_params: usize,
) -> Option<KeyedSubScope> {
    let types = &interns.types;

    // Collect `region_blocks` via normal-flow BFS from `entry_bb`, stopping at `exit_bb` and
    // skipping diverging cold (`!can_reach_ret`) branches (panic/OOM/bounds checks).
    let mut region_blocks: BTreeSet<RBlockId> = BTreeSet::from([entry_bb]);
    let mut work: Vec<RBlockId> = vec![entry_bb];
    while let Some(b) = work.pop() {
        if region_blocks.len() > 256 {
            return None;
        }
        match &func.blocks[b].term {
            RTerm::Goto(t) => {
                if !can_reach_ret[t.block.0 as usize] {
                    return None;
                }
                if t.block != exit_bb && region_blocks.insert(t.block) {
                    work.push(t.block);
                }
            }
            RTerm::Switch { cases, default, .. } => {
                for c in cases {
                    if can_reach_ret[c.target.block.0 as usize]
                        && c.target.block != exit_bb
                        && region_blocks.insert(c.target.block)
                    {
                        work.push(c.target.block);
                    }
                }
                if can_reach_ret[default.block.0 as usize]
                    && default.block != exit_bb
                    && region_blocks.insert(default.block)
                {
                    work.push(default.block);
                }
            }
            RTerm::Invoke { normal, unwind, .. } => {
                if can_reach_ret[unwind.block.0 as usize] || !can_reach_ret[normal.block.0 as usize]
                {
                    return None;
                }
                if normal.block != exit_bb && region_blocks.insert(normal.block) {
                    work.push(normal.block);
                }
            }
            RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => return None,
        }
    }

    if region_blocks.len() < 2 {
        return None;
    }

    // Verify SESE domination, single entry, single normal exit, and non-overlap.
    for &b in &region_blocks {
        if !doms.dominates(entry_bb, b) {
            return None;
        }
        if b != entry_bb && claimed_blocks.contains(&b) {
            return None;
        }
        if let Some(np) = nested_plan {
            if b == np.list_call_block {
                return None;
            }
        }
        if b != entry_bb {
            for &pred in &doms.preds[b] {
                if doms.is_reachable(pred) && !region_blocks.contains(&pred) {
                    return None;
                }
            }
        }
    }
    for &pred in &doms.preds[exit_bb] {
        if doms.is_reachable(pred) && !region_blocks.contains(&pred) {
            return None;
        }
    }

    // Collect diverging cold/unwind blocks strictly private to `region_blocks` (no reachable
    // predecessor outside `region_blocks ∪ cold_owned`). Uses inside `cold_owned` only run if `R`
    // executes and diverges, so they never escape on cache hits or normal completions.
    let mut cold_owned: BTreeSet<RBlockId> = BTreeSet::new();
    let mut cold_work: Vec<RBlockId> = Vec::new();
    for &b in &region_blocks {
        func.blocks[b].term.for_each_target(|t| {
            let tb = t.block;
            if doms.is_reachable(tb)
                && !can_reach_ret[tb.0 as usize]
                && tb != exit_bb
                && !region_blocks.contains(&tb)
                && cold_owned.insert(tb)
            {
                cold_work.push(tb);
            }
        });
    }
    while let Some(cb) = cold_work.pop() {
        func.blocks[cb].term.for_each_target(|t| {
            let tb = t.block;
            if doms.is_reachable(tb)
                && !can_reach_ret[tb.0 as usize]
                && tb != exit_bb
                && !region_blocks.contains(&tb)
                && cold_owned.insert(tb)
            {
                cold_work.push(tb);
            }
        });
    }
    loop {
        let prev = cold_owned.clone();
        cold_owned.retain(|&cb| {
            doms.preds[cb].iter().all(|&pred| {
                !doms.is_reachable(pred) || region_blocks.contains(&pred) || prev.contains(&pred)
            })
        });
        if cold_owned.len() == prev.len() {
            break;
        }
    }

    // Require `R` to contain a natural loop, a `nontrivial_fn` call, or a JSX op.
    let mut worthy = false;
    for &b in &region_blocks {
        if in_loop[b.0 as usize] {
            worthy = true;
            break;
        }
        for op in func.blocks[b].all_ops() {
            if op_produces_jsx(op, func, interns, &du.defs, items, facts) {
                worthy = true;
                break;
            }
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                semantic: CallSemantic::Ordinary,
                ..
            } = &op.kind
            {
                if interns
                    .str(*link_name)
                    .is_some_and(|c| facts.nontrivial_fn.contains(c))
                {
                    worthy = true;
                    break;
                }
            }
        }
        if worthy {
            break;
        }
    }
    if !worthy {
        return None;
    }

    let is_noop_drop_loc = |ub: RBlockId, uo: usize| -> bool {
        let Some(op) = func.blocks[ub].op(uo) else {
            return false;
        };
        matches!(
            &op.kind,
            OpKind::Drop { root, path, glue }
                if is_effectively_noop_drop(func, interns, funcs, Some(heap), *root, path, glue)
        )
    };
    let in_r_or_cold = |b: RBlockId| region_blocks.contains(&b) || cold_owned.contains(&b);
    let has_external_use = |v: ValueId| -> bool {
        let term_outside = du.term_uses[v]
            && func.blocks.iter_enumerated().any(|(tb, tblk)| {
                doms.is_reachable(tb) && !in_r_or_cold(tb) && {
                    let mut used = false;
                    tblk.term.for_each_use(|u| {
                        if u == v {
                            used = true;
                        }
                    });
                    used
                }
            });
        if term_outside {
            return true;
        }
        du.uses[v].iter().any(|&(ub, uo)| {
            doms.is_reachable(ub) && !in_r_or_cold(ub) && !is_noop_drop_loc(ub, uo)
        })
    };

    // Determine single live-out `out_val` and `entry_keep_ops` in `entry_bb`.
    let (out_val, out_is_exit_param, entry_keep_ops) = if func.blocks[exit_bb].params.len() == 1 {
        let ov = func.blocks[exit_bb].params[0];
        // No value defined inside `region_blocks \ {entry_bb}` may escape outside `R ∪ cold_owned`.
        for &b in &region_blocks {
            if b == entry_bb {
                continue;
            }
            for &p in &func.blocks[b].params {
                if has_external_use(p) {
                    return None;
                }
            }
            for op in func.blocks[b].all_ops() {
                if let Some(res) = op.result {
                    if has_external_use(res) {
                        return None;
                    }
                }
            }
        }
        if func.blocks[entry_bb]
            .invoke_op()
            .and_then(|o| o.result)
            .is_some_and(has_external_use)
        {
            return None;
        }
        let keep = partition_form2_entry_ops(
            func,
            interns,
            du,
            mut_info,
            doms,
            &region_blocks,
            &cold_owned,
            claimed_ops,
            entry_bb,
            None,
            &has_external_use,
        );
        (ov, true, keep)
    } else {
        // `exit_bb` has 0 params: find the unique value defined in `R` with live uses outside `R`.
        let mut strict_outs: BTreeSet<ValueId> = BTreeSet::new();
        for &b in &region_blocks {
            if b == entry_bb {
                continue;
            }
            for &p in &func.blocks[b].params {
                if has_external_use(p) {
                    strict_outs.insert(p);
                }
            }
            for op in func.blocks[b].all_ops() {
                if let Some(res) = op.result {
                    if has_external_use(res) {
                        strict_outs.insert(res);
                    }
                }
            }
        }
        // Any value allocated in `entry_bb` that is mutated inside `region_blocks` and used
        // outside `R ∪ cold_owned` (e.g. `let mut spans = Vec::new(); for ... { spans.push(...); }`)
        // MUST belong inside `R` and counts as a live-out!
        for (oi, op) in func.blocks[entry_bb].plain_ops.iter().enumerate() {
            let Some(res) = op.result else {
                continue;
            };
            if claimed_ops.contains(&(entry_bb, oi)) {
                continue;
            }
            let mutated_in_r = mut_info.val_mut_locs[res]
                .iter()
                .any(|&(mb, _)| region_blocks.contains(&mb));
            if mutated_in_r && has_external_use(res) {
                strict_outs.insert(res);
            }
        }
        if let Some(inv_res) = func.blocks[entry_bb].invoke_op().and_then(|o| o.result) {
            if has_external_use(inv_res) {
                strict_outs.insert(inv_res);
            }
        }
        if strict_outs.len() != 1 {
            return None;
        }
        let ov = *strict_outs.iter().next()?;
        let ov_def_bb = du.defs[ov]
            .map(|(db, _)| db)
            .or_else(|| mut_info.param_block.get(&ov).map(|&(pb, _)| pb))?;
        if !doms.dominates(ov_def_bb, exit_bb) {
            return None;
        }
        let keep = partition_form2_entry_ops(
            func,
            interns,
            du,
            mut_info,
            doms,
            &region_blocks,
            &cold_owned,
            claimed_ops,
            entry_bb,
            Some(ov),
            &has_external_use,
        );
        if let Some((db, do_)) = du.defs[ov] {
            if db == entry_bb && keep.contains(&do_) {
                return None;
            }
        }
        (ov, false, keep)
    };

    // Ensure no op inside `R` (excluding `entry_keep_ops` in `entry_bb`) overlaps `claimed_ops`.
    for &b in &region_blocks {
        let blk = &func.blocks[b];
        let m_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in 0..m_oi {
            if b == entry_bb && entry_keep_ops.contains(&oi) {
                continue;
            }
            if claimed_ops.contains(&(b, oi)) {
                return None;
            }
        }
    }

    // Verify region purity and collect external inputs.
    let (ext_vals, ext_cells) = check_region_pure_and_collect_inputs(
        func,
        interns,
        funcs,
        items,
        heap,
        facts,
        du,
        mut_info,
        doms,
        &region_blocks,
        &cold_owned,
        entry_bb,
        &entry_keep_ops,
        None,
        true,
    )?;

    // Resolve external inputs into comparable `KeyedDep`s dominating the `entry_bb` cache check.
    let anchor_oi = entry_keep_ops
        .iter()
        .next_back()
        .map_or(0, |&last| last + 1);
    let mut dep_set: BTreeSet<KeyedDep> = BTreeSet::new();
    let mut work: Vec<ValueId> = ext_vals;
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    for c in ext_cells {
        if eq_class_of(interns, heap, func.cells[c].ty).is_comparable() {
            dep_set.insert(KeyedDep::CellLoad(c, func.cells[c].ty));
        } else {
            let (_, _, sv) = mut_info.cell_stores[c].first().copied()?;
            work.push(sv);
        }
    }
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if types.is_zst(func.values[v].ty) || is_zero_cost_leaf_val(func, interns, du, v) {
            continue;
        }
        add_value_or_ref_dep(
            v,
            func,
            interns,
            heap,
            du,
            doms,
            entry_bb,
            anchor_oi,
            &mut_info.cell_stores,
            &mut_info.cell_mutated_in_place,
            &mut_info.val_mut_locs,
            &mut dep_set,
            &mut work,
        )
        .ok()?;
    }
    if dep_set.len() > MAX_KEYED_DEPS {
        return None;
    }

    for dep in &dep_set {
        let v_opt = match *dep {
            KeyedDep::Val(v, _)
            | KeyedDep::RefDeref(v, _)
            | KeyedDep::ClosureUpvar { base: v, .. } => Some(v),
            KeyedDep::CellLoad(_, _) => None,
            KeyedDep::DiamondArmTag(_) | KeyedDep::GuardedCond(_) => return None,
        };
        if let Some(v) = v_opt {
            if let Some((db, do_)) = du.defs[v] {
                if !doms.dominates(db, entry_bb)
                    || (db == entry_bb && !entry_keep_ops.contains(&do_))
                {
                    return None;
                }
                let peeled = peel_copy_move_wrappers(func, interns, &du.defs, v);
                if let Some((pb, po)) = du.defs[peeled] {
                    if func.blocks[pb]
                        .op(po)
                        .is_some_and(|op| is_fresh_uncached_dep_op(op, interns))
                    {
                        return None;
                    }
                }
            } else if let Some(&(pb, _)) = mut_info.param_block.get(&v) {
                if !doms.dominates(pb, entry_bb) {
                    return None;
                }
            } else {
                return None;
            }
        }
    }

    let out_ty = func.values[out_val].ty;
    let use_raw_js = if is_cacheable_result_ty(types, out_ty) {
        if is_host_handle_like(types, out_ty) {
            if mut_info.val_mut_locs[out_val]
                .iter()
                .any(|&(mb, _)| doms.is_reachable(mb) && !in_r_or_cold(mb))
            {
                return None;
            }
            let peeled_out = peel_copy_move_wrappers(func, interns, &du.defs, out_val);
            if let Some((pb, po)) = du.defs[peeled_out] {
                if func.blocks[pb].op(po).is_some_and(|op| {
                    matches!(
                        call_host_intrinsic(op, interns),
                        Some(HostIntrinsic::VecArr | HostIntrinsic::ArrLit)
                    )
                }) {
                    let mut du_cache = BTreeMap::new();
                    if !super::read_only::is_read_only_vec_arr_js(
                        table,
                        funcs,
                        live,
                        items,
                        &mut du_cache,
                        Some(heap),
                        fn_name,
                        out_val,
                    ) {
                        return None;
                    }
                }
            }
        }
        !is_direct_strict_eq_slot_ty(types, out_ty)
    } else if is_raw_js_slot_storable(types, heap, out_ty) {
        let mut ignored_ops: BTreeSet<(JsName, RBlockId, usize)> = BTreeSet::new();
        for &b in &region_blocks {
            let blk = &func.blocks[b];
            let m_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
            for oi in 0..m_oi {
                if b == entry_bb && entry_keep_ops.contains(&oi) {
                    continue;
                }
                ignored_ops.insert((fn_name.clone(), b, oi));
            }
        }
        for &cb in &cold_owned {
            let blk = &func.blocks[cb];
            let m_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
            for oi in 0..m_oi {
                ignored_ops.insert((fn_name.clone(), cb, oi));
            }
        }
        if !are_read_only_gc_values(
            table,
            funcs,
            live,
            items,
            &facts.render_pure,
            Some(heap),
            &[(fn_name.clone(), out_val, false)],
            &ignored_ops,
        ) {
            return None;
        }
        true
    } else {
        return None;
    };

    let deps: Vec<KeyedDep> = dep_set.into_iter().collect();
    let used_params =
        used_entry_params_of_deps(func, interns, du, mut_info, doms, &deps, prior_scopes);
    if used_params.len() >= total_non_zst_params {
        return None;
    }

    Some(KeyedSubScope {
        kind: KeyedSubScopeKind::SeseRegion {
            entry_bb,
            entry_keep_ops,
            exit_bb,
            region_blocks,
            out_is_exit_param,
        },
        out_val,
        out_ty,
        use_raw_js,
        deps,
        base_slot: 0,
    })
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
    reason = "plans per-key backward slice, integer key unstringification, diamond arm-tag narrowing, guarded loop sinking, and safety checks"
)]
fn plan_keyed_site(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    callee_slot_box_len: &BTreeMap<JsName, u32>,
    claimed: &BTreeSet<(RBlockId, usize)>,
    claimed_sunk_blocks: &BTreeSet<RBlockId>,
    site: RawKeyedSite,
) -> Result<PlannedKeyedSite, &'static str> {
    let types = &interns.types;
    let cfg = Cfg::of(func);
    let doms = &cfg.doms;
    let in_loop = cfg.looping_blocks();
    let du = build_defs_and_uses(func);
    let mut_info = build_func_mut_info(func, interns, funcs, heap, &du, doms);
    let can_reach_ret = can_reach_return(func);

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
            Some((_hdr, lset)) => {
                if !lset.contains(&b) {
                    return false;
                }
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

    // Task A2: If `site.key_val` is defined by stringifying a small integer scalar
    // (`i8 | u8 | i16 | u16 | i32 | u32`) via `"" + raw_int` / `IntToString`, protect `raw_int`
    // instead of `site.key_val` so the stringification ops absorb into `miss_bb` and `Map` hashes
    // directly on the SMI integer!
    let unstringified_int_key = find_unstringified_small_int_key(
        func,
        interns,
        table,
        funcs,
        &du,
        &mut_info,
        doms,
        &is_in_slice_window,
        claimed,
        bi,
        anchor_oi,
        site.key_val,
    );
    let protected_key_root = unstringified_int_key.unwrap_or(site.key_val);

    // Mark ops defining `protected_key_root` as off-limits for slicing so the Map key stays live
    // before the cache lookup!
    let mut key_protected: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    {
        let mut kw = vec![protected_key_root];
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
    let mut diamond_arm_tags: Vec<PlannedDiamondArmTag> = Vec::new();
    let mut diamond_tag_index: BTreeMap<(RBlockId, usize), usize> = BTreeMap::new();
    let mut sunk_regions: Vec<SunkGuardedRegion> = Vec::new();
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
        // If `site.key_val` was unstringified to a small integer, push `site.key_val` so the
        // stringification op(s) absorb into `miss_bb` (stopping at `protected_key_root`).
        if unstringified_int_key.is_some() {
            worklist.push(site.key_val);
        }
    } else {
        anchor_op.kind.for_each_use(|u| worklist.push(u));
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

            // Skip zero-cost constant / hoisted leaves (`Const`, `Undefined`, `Null`, `Init`,
            // `Once`, and single-constant `Erase(Const(Str))`).
            if is_zero_cost_leaf_val(func, interns, &du, v) {
                continue;
            }

            // Never absorb `protected_key_root` or its defining ops into `miss_bb`.
            if v == protected_key_root {
                add_value_or_ref_dep(
                    v,
                    func,
                    interns,
                    heap,
                    &du,
                    doms,
                    bi,
                    anchor_oi,
                    &mut_info.cell_stores,
                    &mut_info.cell_mutated_in_place,
                    &mut_info.val_mut_locs,
                    &mut dep_set,
                    &mut worklist,
                )?;
                continue;
            }

            // Task B3: Condition-narrowed guarded SESE loop sinking for local empty containers
            // (`Vec::new()` / `ArrLit([])` / `new Array()`) populated inside a guarded region.
            if !mut_info.val_mut_locs[v].is_empty()
                && !mut_info.val_mut_locs[v]
                    .iter()
                    .all(|loc| slice_set.contains(loc))
            {
                if let Some((_lhdr, ref loop_blocks)) = enclosing_loop {
                    if let Some((region, ext_vals, ext_cells)) = try_plan_sunk_guarded_region(
                        func,
                        interns,
                        funcs,
                        items,
                        heap,
                        facts,
                        &cfg,
                        &du,
                        &mut_info,
                        &can_reach_ret,
                        loop_blocks,
                        &is_in_slice_window,
                        claimed,
                        claimed_sunk_blocks,
                        &key_protected,
                        &slice_set,
                        &sunk_regions,
                        bi,
                        v,
                    ) {
                        let r_idx = sunk_regions.len();
                        sunk_regions.push(region);
                        dep_set.insert(KeyedDep::GuardedCond(r_idx));
                        for u in ext_vals {
                            worklist.push(u);
                        }
                        for c in ext_cells {
                            if eq_class_of(interns, heap, func.cells[c].ty).is_comparable() {
                                dep_set.insert(KeyedDep::CellLoad(c, func.cells[c].ty));
                            } else if let Some(&(_, _, sv)) = mut_info.cell_stores[c].first() {
                                worklist.push(sv);
                            } else {
                                return Err("sunk-region-ext-cell-unbacked");
                            }
                        }
                        continue;
                    }
                }
            }

            // Absorb a fresh `ObjLit` together with its in-window `PropSet` initializers (e.g.
            // `extern_components!` props builders `let p = {}; p.id = ...; p.label = ...;`).
            if !mut_info.val_mut_locs[v].is_empty()
                && try_absorb_fresh_objlit_with_propsets(
                    v,
                    func,
                    interns,
                    &du,
                    &mut_info,
                    doms,
                    &is_in_slice_window,
                    &is_noop_drop_loc,
                    claimed,
                    &key_protected,
                    &mut slice_set,
                    &mut worklist,
                )
            {
                continue;
            }

            // Decide whether `v`'s defining op should be absorbed into `miss_bb` or treated as an
            // external dep boundary.
            if mut_info.val_mut_locs[v]
                .iter()
                .all(|loc| slice_set.contains(loc))
            {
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
                                let stop_at_dep_leaf = is_static_str_erase(
                                    func, interns, &du, &mut_info, heap, def_op,
                                ) || is_dep_leaf_projection(
                                    func,
                                    interns,
                                    heap,
                                    &du,
                                    &mut_info,
                                    facts,
                                    &is_in_slice_window,
                                    v_ty,
                                    def_op,
                                );

                                let absorbable_candidate = !stop_at_dep_leaf
                                    && op_is_keyed_absorbable(def_op, func, interns, facts);
                                if absorbable_candidate
                                    && !single_scope_use
                                    && !finalized_external.contains(&v)
                                {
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
                                            let stores = &mut_info.cell_stores[*cell];
                                            if stores.len() == 1 {
                                                let (sbi, soi, stored_v) = stores[0];
                                                if *mutable {
                                                    if !is_in_slice_window(sbi, soi)
                                                        || claimed.contains(&(sbi, soi))
                                                        || mut_info.cell_has_real_drop[*cell]
                                                    {
                                                        return Err("mut-cell-unsafe");
                                                    }
                                                    let exclusive = mut_info.cell_uses[*cell]
                                                        .iter()
                                                        .all(|loc| {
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
                                                if !mut_info.cell_mutated_in_place[*cell]
                                                    && doms.dominates(sbi, bi)
                                                    && (sbi != bi || soi < anchor_oi)
                                                {
                                                    let cell_exclusive =
                                                        is_in_slice_window(sbi, soi)
                                                            && !claimed.contains(&(sbi, soi))
                                                            && !key_protected.contains(&(sbi, soi))
                                                            && !mut_info.cell_has_real_drop[*cell]
                                                            && mut_info.cell_uses[*cell]
                                                                .iter()
                                                                .all(|loc| {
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
                                            if mut_info.cell_mutated_in_place[*cell] {
                                                return Err("cell-load-mutated-in-place");
                                            }
                                            let stores = &mut_info.cell_stores[*cell];
                                            if stores.len() == 1 {
                                                let (sbi, soi, stored_v) = stores[0];
                                                if !mut_info.cell_mutated_in_place[*cell]
                                                    && doms.dominates(sbi, bi)
                                                    && (sbi != bi || soi < anchor_oi)
                                                {
                                                    let cell_exclusive =
                                                        is_in_slice_window(sbi, soi)
                                                            && !claimed.contains(&(sbi, soi))
                                                            && !key_protected.contains(&(sbi, soi))
                                                            && !mut_info.cell_has_real_drop[*cell]
                                                            && mut_info.cell_uses[*cell]
                                                                .iter()
                                                                .all(|loc| {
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

            // External dependency: try pure Switch diamond peeling (with constant-leaf arm-tag
            // narrowing!) for non-entry block params first, then comparable / `&T` / closure peel.
            if let Some(&(pbi, ppos)) = mut_info.param_block.get(&v) {
                if pbi != RBlockId(0) && !eq_class_of(interns, heap, v_ty).is_comparable() {
                    if let Some(peeled) = peel_pure_switch_diamond(
                        func,
                        interns,
                        doms,
                        &in_loop,
                        &du,
                        &mut_info.param_block,
                        facts,
                        bi,
                        pbi,
                        ppos,
                    ) {
                        match peeled {
                            DiamondPeelResult::SingleConst => {
                                continue;
                            }
                            DiamondPeelResult::ArmTag(tag_plan) => {
                                let idx = *diamond_tag_index
                                    .entry((tag_plan.join_bb, tag_plan.param_pos))
                                    .or_insert_with(|| {
                                        let i = diamond_arm_tags.len();
                                        diamond_arm_tags.push(tag_plan);
                                        i
                                    });
                                dep_set.insert(KeyedDep::DiamondArmTag(idx));
                                continue;
                            }
                            DiamondPeelResult::FreeDeps(diamond_deps) => {
                                for dd in diamond_deps {
                                    worklist.push(dd);
                                }
                                continue;
                            }
                        }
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
                &mut_info.cell_stores,
                &mut_info.cell_mutated_in_place,
                &mut_info.val_mut_locs,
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

    // Determine final `map_key_val`: use `unstringified_int_key` only if `site.key_val`'s
    // stringification op was actually absorbed into `slice_set` (i.e. no external uses!).
    let map_key_val = match unstringified_int_key {
        Some(raw_int) if du.defs[site.key_val].is_some_and(|loc| slice_set.contains(&loc)) => {
            raw_int
        }
        _ => site.key_val,
    };

    // Safety check 1: every op in `slice_set` (except anchor, and `el_val` def for InlinePropSet)
    // must have ALL non-noop-drop uses strictly inside `slice_set`. Also erase any proven no-op
    // drops of sunk guarded containers whose allocation moves into `miss_bb`.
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
    for sr in &sunk_regions {
        if du.term_uses[sr.container_val] {
            let outside_term = func.blocks.iter_enumerated().any(|(tb, tblk)| {
                doms.is_reachable(tb) && !sr.body_blocks.contains(&tb) && {
                    let mut used = false;
                    tblk.term.for_each_use(|u| {
                        if u == sr.container_val {
                            used = true;
                        }
                    });
                    used
                }
            });
            if outside_term {
                return Err("safety-sunk-container-term-use");
            }
        }
        for &(ub, uo) in &du.uses[sr.container_val] {
            if !doms.is_reachable(ub)
                || slice_set.contains(&(ub, uo))
                || sr.body_blocks.contains(&ub)
            {
                continue;
            }
            if is_noop_drop_loc(ub, uo) {
                noop_drops_to_erase.insert((ub, uo));
            } else {
                return Err("safety-sunk-container-use-outside");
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
                for &(mb, mo) in &mut_info.move_locs[u] {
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
    // external dep & `map_key_val` is defined outside `slice_set` and dominates `(bi, anchor_oi)`
    // (including block-parameter dominance!).
    for cell in &local_cells_in_slice {
        if mut_info.cell_stores[*cell]
            .iter()
            .any(|&(sb, so, _)| !slice_set.contains(&(sb, so)))
        {
            return Err("safety-local-cell-external-store");
        }
    }
    let check_dom_outside = |v: ValueId| -> Result<(), &'static str> {
        if let Some((db, do_)) = du.defs[v] {
            if slice_set.contains(&(db, do_))
                || sunk_regions.iter().any(|sr| sr.alloc_op == (db, do_))
            {
                return Err("safety-dep-inside-slice");
            }
            if !doms.dominates(db, bi) || (db == bi && do_ >= anchor_oi) {
                return Err("safety-dep-no-dom");
            }
        } else if let Some(&(pb, _)) = mut_info.param_block.get(&v) {
            if !doms.dominates(pb, bi) {
                return Err("safety-dep-param-no-dom");
            }
        } else {
            return Err("safety-dep-undef");
        }
        Ok(())
    };
    check_dom_outside(map_key_val)?;
    for dep in &dep_set {
        match *dep {
            KeyedDep::Val(v, _)
            | KeyedDep::RefDeref(v, _)
            | KeyedDep::ClosureUpvar { base: v, .. } => check_dom_outside(v)?,
            KeyedDep::CellLoad(_, _) | KeyedDep::DiamondArmTag(_) | KeyedDep::GuardedCond(_) => {}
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

    let mut slot_box_len = match &site.kind {
        KeyedSiteKind::WrapperCall(wname) => {
            keyed_wrappers.get(wname).map_or(0, |w| w.slot_box_len)
        }
        _ => 0,
    };
    if !callee_slot_box_len.is_empty() {
        for &(sb, so) in &slice_ops {
            if let Some(op) = func.blocks[sb].op(so) {
                if let Some(cname) = op_direct_or_boxref_callee(op, func, interns, items) {
                    if let Some(&len) = callee_slot_box_len.get(&cname) {
                        slot_box_len = slot_box_len.max(len);
                    }
                }
            }
        }
        for sr in &sunk_regions {
            for &b in &sr.body_blocks {
                for op in func.blocks[b].all_ops() {
                    if let Some(cname) = op_direct_or_boxref_callee(op, func, interns, items) {
                        if let Some(&len) = callee_slot_box_len.get(&cname) {
                            slot_box_len = slot_box_len.max(len);
                        }
                    }
                }
            }
        }
    }

    Ok(PlannedKeyedSite {
        anchor_block: bi,
        anchor_oi,
        anchor_is_invoke: site.is_invoke,
        kind: site.kind,
        out_val: site.out_val,
        out_ty: site.out_ty,
        map_key_val,
        slice_ops,
        noop_drops_to_erase: noop_drops_to_erase.into_iter().collect(),
        deps: dep_set.into_iter().collect(),
        diamond_arm_tags,
        sunk_regions,
        slot_box_len,
    })
}

fn is_plain_small_int_scalar(types: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = types.get(ty) else {
        return false;
    };
    desc.js.transparent.is_none()
        && desc.layout.is_sized()
        && !desc.layout.is_zst()
        && !desc.layout.needs_drop()
        && !desc.js.needs_clone
        && !desc.js.is_indirect
        && desc.js.pointer_form.is_none()
        && matches!(
            desc.kind,
            TypeKind::Integer {
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                ..
            }
        )
}

fn is_static_empty_str(func: &Func, interns: &Interns, du: &DefsAndUses, mut v: ValueId) -> bool {
    let types = &interns.types;
    for _ in 0..8 {
        if static_str_of(func, interns, &du.defs, v).as_deref() == Some("") {
            return true;
        }
        let Some((bi, oi)) = du.defs[v] else {
            return false;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Aggregate { fields, .. } => {
                let Some((fi, _)) = single_non_zst_field(types, func.values[v].ty) else {
                    return false;
                };
                let Some(&f) = fields.get(fi as usize) else {
                    return false;
                };
                v = f;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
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
            _ => return false,
        }
    }
    false
}

#[expect(
    clippy::too_many_arguments,
    reason = "absorbs a private fresh ObjLit together with all its in-window PropSet initializers"
)]
fn try_absorb_fresh_objlit_with_propsets(
    v: ValueId,
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    mut_info: &FuncMutInfo,
    doms: &Dominators,
    is_in_window: &impl Fn(RBlockId, usize) -> bool,
    is_noop_drop_loc: &impl Fn(RBlockId, usize) -> bool,
    claimed: &BTreeSet<(RBlockId, usize)>,
    key_protected: &BTreeSet<(RBlockId, usize)>,
    slice_set: &mut BTreeSet<(RBlockId, usize)>,
    worklist: &mut Vec<ValueId>,
) -> bool {
    if du.term_uses[v] {
        return false;
    }
    let Some((def_bi, def_oi)) = du.defs[v] else {
        return false;
    };
    if !is_in_window(def_bi, def_oi)
        || claimed.contains(&(def_bi, def_oi))
        || key_protected.contains(&(def_bi, def_oi))
        || def_oi == func.blocks[def_bi].plain_ops.len()
    {
        return false;
    }
    let Some(def_op) = func.blocks[def_bi].op(def_oi) else {
        return false;
    };
    if call_host_intrinsic(def_op, interns) != Some(HostIntrinsic::ObjLit) {
        return false;
    }

    let mut mut_locs_set: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut prop_args: Vec<ValueId> = Vec::new();
    for &(mb, mo) in &mut_info.val_mut_locs[v] {
        if !doms.is_reachable(mb) {
            continue;
        }
        if slice_set.contains(&(mb, mo)) {
            continue;
        }
        if !is_in_window(mb, mo)
            || claimed.contains(&(mb, mo))
            || key_protected.contains(&(mb, mo))
            || mo == func.blocks[mb].plain_ops.len()
        {
            return false;
        }
        let Some(mop) = func.blocks[mb].op(mo) else {
            return false;
        };
        if call_host_intrinsic(mop, interns) != Some(HostIntrinsic::PropSet) || mop.result.is_some()
        {
            return false;
        }
        let OpKind::Call { args, .. } = &mop.kind else {
            return false;
        };
        if args.len() != 3 || peel_copy_move_wrappers(func, interns, &du.defs, args[0]) != v {
            return false;
        }
        mut_locs_set.insert((mb, mo));
        prop_args.push(args[1]);
        prop_args.push(args[2]);
    }
    if mut_locs_set.is_empty() {
        return false;
    }

    let mut alias_locs: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    for &(ub, uo) in &du.uses[v] {
        if !doms.is_reachable(ub)
            || slice_set.contains(&(ub, uo))
            || mut_locs_set.contains(&(ub, uo))
            || is_noop_drop_loc(ub, uo)
        {
            continue;
        }
        if !is_in_window(ub, uo)
            || claimed.contains(&(ub, uo))
            || key_protected.contains(&(ub, uo))
            || uo == func.blocks[ub].plain_ops.len()
        {
            return false;
        }
        let Some(uop) = func.blocks[ub].op(uo) else {
            return false;
        };
        if !matches!(uop.kind, OpKind::Copy(_) | OpKind::Move(_)) {
            return false;
        }
        let Some(ures) = uop.result else {
            return false;
        };
        if du.term_uses[ures]
            || !du.uses[ures].iter().all(|&(ab, ao)| {
                !doms.is_reachable(ab)
                    || slice_set.contains(&(ab, ao))
                    || mut_locs_set.contains(&(ab, ao))
                    || is_noop_drop_loc(ab, ao)
            })
        {
            return false;
        }
        alias_locs.insert((ub, uo));
    }

    slice_set.insert((def_bi, def_oi));
    for loc in mut_locs_set {
        slice_set.insert(loc);
    }
    for loc in alias_locs {
        slice_set.insert(loc);
    }
    def_op.kind.for_each_use(|u| worklist.push(u));
    worklist.extend(prop_args);
    true
}

/// Inspects a straight-line pure direct callee (such as `JsValue::add` or `JsString::from_host`)
/// to see if it performs `HostIntrinsic::Add(p0, p1)` or `IntToString(p0)` / `String(p0)` on its
/// params. Walks reachable `Goto` / `Invoke.normal` chains (ignoring dead unwind blocks) and up to
/// 3 thin wrapper hops.
#[expect(
    clippy::too_many_arguments,
    reason = "recursively inspects thin stringification wrapper callees across caller/callee arenas"
)]
fn callee_small_int_stringify_arg(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    du: &DefsAndUses,
    callee_name: &str,
    args: &[ValueId],
    depth: u8,
) -> Option<ValueId> {
    if depth >= 3 {
        return None;
    }
    let cname = JsName::new(callee_name.to_owned());
    let cfunc = funcs.get(&cname)?.as_ref().ok()?;
    let cinterns = table.get(&cname)?.jir.interns()?;
    let mut cur_bb = RBlockId(0);
    let mut visited_bbs: BTreeSet<RBlockId> = BTreeSet::new();
    let ret_v = loop {
        if !visited_bbs.insert(cur_bb) || visited_bbs.len() > 16 {
            return None;
        }
        match &cfunc.blocks[cur_bb].term {
            RTerm::Return(Some(rv)) => break *rv,
            RTerm::Goto(t) if t.args.is_empty() && cfunc.blocks[t.block].params.is_empty() => {
                cur_bb = t.block;
            }
            RTerm::Invoke { normal, .. }
                if normal.args.is_empty() && cfunc.blocks[normal.block].params.is_empty() =>
            {
                cur_bb = normal.block;
            }
            _ => return None,
        }
    };
    let cdu = build_defs_and_uses(cfunc);
    let params = &cfunc.blocks[RBlockId(0)].params;
    let param_idx_of = |mut v: ValueId| -> Option<usize> {
        for _ in 0..8 {
            if let Some(pos) = params.iter().position(|&p| p == v) {
                return Some(pos);
            }
            let (db, do_) = cdu.defs[v]?;
            let dop = cfunc.blocks[db].op(do_)?;
            match &dop.kind {
                OpKind::Copy(s) | OpKind::Move(s) => v = *s,
                OpKind::Aggregate { fields, .. } => {
                    let (fi, _) = single_non_zst_field(&cinterns.types, cfunc.values[v].ty)?;
                    v = *fields.get(fi as usize)?;
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if single_non_zst_field(&cinterns.types, cfunc.values[*base].ty)
                    .map(|(f, _)| f)
                    == Some(*field) =>
                {
                    v = *base;
                }
                OpKind::Call { args: cargs, .. }
                    if cargs.len() == 1
                        && matches!(
                            call_host_intrinsic(dop, cinterns),
                            Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                        ) =>
                {
                    v = cargs[0];
                }
                _ => return None,
            }
        }
        None
    };

    let mut cur = ret_v;
    for _ in 0..8 {
        let (db, do_) = cdu.defs[cur]?;
        let dop = cfunc.blocks[db].op(do_)?;
        match &dop.kind {
            OpKind::Copy(s) | OpKind::Move(s) => cur = *s,
            OpKind::Aggregate { fields, .. } => {
                let (fi, _) = single_non_zst_field(&cinterns.types, cfunc.values[cur].ty)?;
                cur = *fields.get(fi as usize)?;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(&cinterns.types, cfunc.values[*base].ty).map(|(f, _)| f)
                == Some(*field) =>
            {
                cur = *base;
            }
            OpKind::Call {
                callee: inner_callee,
                args: cargs,
                semantic,
                ..
            } => {
                if let Some(intr) = call_host_intrinsic(dop, cinterns) {
                    match intr {
                        HostIntrinsic::Erase | HostIntrinsic::Read if cargs.len() == 1 => {
                            cur = cargs[0];
                        }
                        HostIntrinsic::Add if cargs.len() == 2 => {
                            if is_static_empty_str(cfunc, cinterns, &cdu, cargs[0]) {
                                let idx = param_idx_of(cargs[1])?;
                                return args.get(idx).copied();
                            }
                            if is_static_empty_str(cfunc, cinterns, &cdu, cargs[1]) {
                                let idx = param_idx_of(cargs[0])?;
                                return args.get(idx).copied();
                            }
                            let i0 = param_idx_of(cargs[0])?;
                            let i1 = param_idx_of(cargs[1])?;
                            let a0 = *args.get(i0)?;
                            let a1 = *args.get(i1)?;
                            if is_static_empty_str(func, interns, du, a0) {
                                return Some(a1);
                            }
                            if is_static_empty_str(func, interns, du, a1) {
                                return Some(a0);
                            }
                            return None;
                        }
                        _ => return None,
                    }
                } else if cargs.len() == 1
                    && (matches!(
                        semantic,
                        CallSemantic::Standard(StandardOperation::IntToString)
                    ) || super::common::decode_extern_desc(dop, cinterns).is_some_and(|d| {
                        matches!(
                            d.op,
                            JsOp::Call {
                                root: BindingRoot::Global,
                                ..
                            }
                        ) && d.name == "String"
                    }))
                {
                    let idx = param_idx_of(cargs[0])?;
                    return args.get(idx).copied();
                } else if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                    (semantic, inner_callee)
                {
                    let inner_name = cinterns.str(*link_name)?;
                    let inner_arg = callee_small_int_stringify_arg(
                        cfunc,
                        cinterns,
                        table,
                        funcs,
                        &cdu,
                        inner_name,
                        cargs,
                        depth + 1,
                    )?;
                    let idx = param_idx_of(inner_arg)?;
                    return args.get(idx).copied();
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

/// Traces `key_val` backward through pure stringification (`"" + raw_int` / `IntToString`) to
/// find an underlying small integer (`i8 | u8 | i16 | u16 | i32 | u32`) dominating `(bi, anchor_oi)`.
#[expect(
    clippy::too_many_arguments,
    reason = "verifies stringification ops sit in the slice window and trace to a dominating small integer scalar"
)]
fn find_unstringified_small_int_key(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    du: &DefsAndUses,
    mut_info: &FuncMutInfo,
    doms: &Dominators,
    is_in_slice_window: &impl Fn(RBlockId, usize) -> bool,
    claimed: &BTreeSet<(RBlockId, usize)>,
    bi: RBlockId,
    anchor_oi: usize,
    key_val: ValueId,
) -> Option<ValueId> {
    let types = &interns.types;
    let mut cur = key_val;
    let mut saw_stringify = false;
    for _ in 0..16 {
        if saw_stringify && is_plain_small_int_scalar(types, func.values[cur].ty) {
            let doms_ok = if let Some((db, do_)) = du.defs[cur] {
                doms.dominates(db, bi) && (db != bi || do_ < anchor_oi)
            } else if let Some(&(pb, _)) = mut_info.param_block.get(&cur) {
                doms.dominates(pb, bi)
            } else {
                false
            };
            if doms_ok && mut_info.val_mut_locs[cur].is_empty() {
                return Some(cur);
            }
            return None;
        }
        let (db, do_) = du.defs[cur]?;
        if !is_in_slice_window(db, do_)
            || claimed.contains(&(db, do_))
            || !mut_info.val_mut_locs[cur].is_empty()
        {
            return None;
        }
        let op = func.blocks[db].op(do_)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => cur = *s,
            OpKind::Aggregate { fields, .. } => {
                let (fi, _) = single_non_zst_field(types, func.values[cur].ty)?;
                cur = *fields.get(fi as usize)?;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
                == Some(*field) =>
            {
                cur = *base;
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
                cur = *base;
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                if let Some(intr) = call_host_intrinsic(op, interns) {
                    match intr {
                        HostIntrinsic::Erase | HostIntrinsic::Read if args.len() == 1 => {
                            cur = args[0];
                        }
                        HostIntrinsic::Add if args.len() == 2 => {
                            if is_static_empty_str(func, interns, du, args[0]) {
                                saw_stringify = true;
                                cur = args[1];
                            } else if is_static_empty_str(func, interns, du, args[1]) {
                                saw_stringify = true;
                                cur = args[0];
                            } else {
                                return None;
                            }
                        }
                        _ => return None,
                    }
                } else if matches!(
                    semantic,
                    CallSemantic::Standard(StandardOperation::IntToString)
                ) && args.len() == 1
                {
                    saw_stringify = true;
                    cur = args[0];
                } else if matches!(
                    semantic,
                    CallSemantic::Standard(
                        StandardOperation::StringAsStr | StandardOperation::NativeStrAsStr
                    )
                ) && args.len() == 1
                {
                    cur = args[0];
                } else if super::common::decode_extern_desc(op, interns).is_some_and(|d| {
                    matches!(
                        d.op,
                        JsOp::Call {
                            root: BindingRoot::Global,
                            ..
                        }
                    ) && d.name == "String"
                }) && args.len() == 1
                {
                    saw_stringify = true;
                    cur = args[0];
                } else if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                    (semantic, callee)
                {
                    let cname = interns.str(*link_name)?;
                    let next_arg = callee_small_int_stringify_arg(
                        func, interns, table, funcs, du, cname, args, 0,
                    )?;
                    saw_stringify = true;
                    cur = next_arg;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

/// Returns `true` iff `def_op` is `HostIntrinsic::Erase(src)` (yielding `HandleStrictEq` `JsValue`)
/// where every reaching definition of `src` (through `Copy`/`Move`/block-param incoming edges) is
/// a compile-time static string (`ConstTree::Str` or `ConstTree::Reference(Str)`).
fn is_static_str_erase(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    mut_info: &FuncMutInfo,
    heap: &HeapPlan,
    def_op: &Op,
) -> bool {
    if call_host_intrinsic(def_op, interns) != Some(HostIntrinsic::Erase) {
        return false;
    }
    let Some(res) = def_op.result else {
        return false;
    };
    if eq_class_of(interns, heap, func.values[res].ty) != EqClass::HandleStrictEq {
        return false;
    }
    let OpKind::Call { args, .. } = &def_op.kind else {
        return false;
    };
    if args.len() != 1 {
        return false;
    }
    let mut work = vec![args[0]];
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    let mut saw_str = false;
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if seen.len() > 64 {
            return false;
        }
        if let Some((bi, oi)) = du.defs[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Const(ConstTree::Str(_)) => saw_str = true,
                OpKind::Const(ConstTree::Reference(inner))
                    if matches!(inner.as_ref(), ConstTree::Str(_)) =>
                {
                    saw_str = true;
                }
                OpKind::Copy(s) | OpKind::Move(s) => work.push(*s),
                OpKind::Call { args, .. }
                    if args.len() == 1
                        && matches!(
                            call_host_intrinsic(op, interns),
                            Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                        ) =>
                {
                    work.push(args[0]);
                }
                _ => return false,
            }
        } else if let Some(&(pbi, ppos)) = mut_info.param_block.get(&v) {
            if pbi == RBlockId(0) {
                return false;
            }
            let Some(in_args) = mut_info.incoming.get(&(pbi, ppos)) else {
                return false;
            };
            if in_args.is_empty() {
                return false;
            }
            for &a in in_args {
                if a != v {
                    work.push(a);
                }
            }
        } else {
            return false;
        }
    }
    saw_str
}

/// Checks if `def_op` is a cheap comparison, slice-taking pure call, or comparable field/deref
/// leaf where backward slicing should stop to avoid widening dependencies.
#[expect(
    clippy::too_many_arguments,
    reason = "shared stop-boundary classifier for plan_keyed_site and Form 1 callee scopes"
)]
fn is_dep_leaf_projection(
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    du: &DefsAndUses,
    mut_info: &FuncMutInfo,
    facts: &ProgramReactFacts,
    is_in_slice_window: &impl Fn(RBlockId, usize) -> bool,
    v_ty: TypeId,
    def_op: &Op,
) -> bool {
    let types = &interns.types;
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
    if is_cheap_predicate {
        return true;
    }

    let is_comparable_call_on_slice = eq_class_of(interns, heap, v_ty).is_comparable()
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
    if is_comparable_call_on_slice {
        return true;
    }

    let is_dep_leaf_ty = eq_class_of(interns, heap, v_ty).is_comparable()
        || matches!(
            types.get(types.peeled(v_ty)).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. })
                if eq_class_of(interns, heap, *pointee).is_comparable()
        );
    if !is_dep_leaf_ty {
        return false;
    }

    match &def_op.kind {
        OpKind::Deref(ptr) => {
            du.defs[*ptr].is_none_or(|(pb, po)| !is_in_slice_window(pb, po))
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
                .is_some_and(|bop| matches!(bop.kind, OpKind::Aggregate { .. }));
            !base_is_local_agg
        }
        OpKind::Field { base, .. } => {
            let base_is_local_decomposable = |mut cur: ValueId| -> bool {
                for _ in 0..16 {
                    let Some((bb, bo)) = du.defs[cur] else {
                        return false;
                    };
                    if !is_in_slice_window(bb, bo) {
                        return false;
                    }
                    let Some(bop) = func.blocks[bb].op(bo) else {
                        return false;
                    };
                    match &bop.kind {
                        OpKind::Copy(s) | OpKind::Move(s) => cur = *s,
                        OpKind::Field {
                            base: inner,
                            variant: None,
                            ..
                        } if single_non_zst_field(types, func.values[cur].ty).is_some() => {
                            cur = *inner;
                        }
                        OpKind::Aggregate { .. } => return true,
                        OpKind::Call { .. } => {
                            return op_is_keyed_absorbable(bop, func, interns, facts);
                        }
                        OpKind::CellLoad(cell)
                            if !mut_info.cell_mutated_in_place[*cell]
                                && mut_info.cell_stores[*cell].len() == 1
                                && is_in_slice_window(
                                    mut_info.cell_stores[*cell][0].0,
                                    mut_info.cell_stores[*cell][0].1,
                                ) =>
                        {
                            cur = mut_info.cell_stores[*cell][0].2;
                        }
                        _ => return false,
                    }
                }
                false
            };
            !base_is_local_decomposable(*base)
        }
        _ => false,
    }
}

fn is_empty_container_alloc(
    op: &Op,
    func: &Func,
    interns: &Interns,
    heap: &HeapPlan,
    du: &DefsAndUses,
    facts: &ProgramReactFacts,
) -> bool {
    let types = &interns.types;
    let Some(res) = op.result else {
        return false;
    };
    let res_ty = func.values[res].ty;
    if ty_effectively_needs_drop(
        types,
        res_ty,
        heap.native_string_enabled,
        heap.native_vec_enabled && !heap.non_rc_raw_alloc_reachable,
    ) {
        return false;
    }
    match &op.kind {
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if call_host_intrinsic(op, interns) == Some(HostIntrinsic::ArrLit) && args.is_empty() {
                return true;
            }
            if let Some(desc) = super::common::decode_extern_desc(op, interns) {
                if matches!(
                    desc.op,
                    JsOp::New {
                        root: BindingRoot::Global | BindingRoot::ExplicitGlobal,
                        ..
                    }
                ) && desc.name == "Array"
                    && args.is_empty()
                {
                    return true;
                }
            }
            match semantic {
                CallSemantic::Standard(
                    StandardOperation::VecNew | StandardOperation::NativeVecNew,
                ) => args.iter().all(|&a| types.is_zst(func.values[a].ty)),
                CallSemantic::Standard(
                    StandardOperation::VecWithCapacity | StandardOperation::NativeVecWithCapacity,
                ) => args.len() == 1 && const_u32_val(func, types, &du.defs, args[0]) == Some(0),
                CallSemantic::Ordinary => {
                    if let RCallee::Direct { link_name, .. } = callee {
                        args.iter().all(|&a| types.is_zst(func.values[a].ty))
                            && interns
                                .str(*link_name)
                                .is_some_and(|c| facts.render_pure.contains(c))
                            && types.get(types.peeled(res_ty)).is_some_and(|d| {
                                d.candidate()
                                    == mires_object::jir::types::RepresentationCandidate::Vec
                            })
                    } else {
                        false
                    }
                }
                _ => false,
            }
        }
        OpKind::Aggregate { fields, .. } => {
            types.get(types.peeled(res_ty)).is_some_and(|d| {
                d.candidate() == mires_object::jir::types::RepresentationCandidate::Vec
            }) && fields.iter().all(|&f| {
                types.is_zst(func.values[f].ty) || is_zero_cost_leaf_val(func, interns, du, f)
            })
        }
        _ => false,
    }
}

/// Task B3: Attempts to recognize a guarded SESE region `(guard_entry, body_entry, merge_bb)`
/// populating a local empty container `v` (`Vec::new()` / `ArrLit([])` / `new Array()`) inside
/// `enclosing_loop`, sinking `alloc_op` + `body_blocks` into `miss_bb` behind a 1-bit `bool`
/// condition dep without leaking `guard_blocks`'s inputs (e.g. `expanded`).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "verifies pure loop-free guard DAG and region-pure SESE body for guarded container sinking"
)]
fn try_plan_sunk_guarded_region(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    heap: &HeapPlan,
    facts: &ProgramReactFacts,
    cfg: &Cfg,
    du: &DefsAndUses,
    mut_info: &FuncMutInfo,
    can_reach_ret: &[bool],
    loop_blocks: &BTreeSet<RBlockId>,
    is_in_slice_window: &impl Fn(RBlockId, usize) -> bool,
    claimed: &BTreeSet<(RBlockId, usize)>,
    claimed_sunk_blocks: &BTreeSet<RBlockId>,
    key_protected: &BTreeSet<(RBlockId, usize)>,
    slice_set: &BTreeSet<(RBlockId, usize)>,
    existing_sunk: &[SunkGuardedRegion],
    bi: RBlockId,
    v: ValueId,
) -> Option<(SunkGuardedRegion, Vec<ValueId>, Vec<CellId>)> {
    let doms = &cfg.doms;
    let (alloc_bb, alloc_oi) = du.defs[v]?;
    if !is_in_slice_window(alloc_bb, alloc_oi)
        || claimed.contains(&(alloc_bb, alloc_oi))
        || key_protected.contains(&(alloc_bb, alloc_oi))
        || existing_sunk
            .iter()
            .any(|sr| sr.alloc_op == (alloc_bb, alloc_oi))
    {
        return None;
    }
    if alloc_oi == func.blocks[alloc_bb].plain_ops.len()
        && !matches!(
            &func.blocks[alloc_bb].term,
            RTerm::Invoke { normal, unwind, .. } if normal.args.is_empty() && unwind.args.is_empty()
        )
    {
        return None;
    }
    let alloc_op = func.blocks[alloc_bb].op(alloc_oi)?;
    if !is_empty_container_alloc(alloc_op, func, interns, heap, du, facts) {
        return None;
    }

    let is_noop_drop_loc = |ub: RBlockId, uo: usize| -> bool {
        let Some(op) = func.blocks[ub].op(uo) else {
            return false;
        };
        matches!(
            &op.kind,
            OpKind::Drop { root, path, glue }
                if is_effectively_noop_drop(func, interns, funcs, Some(heap), *root, path, glue)
        )
    };

    // Collect all blocks with non-slice, non-noop-drop uses of `v`.
    let mut mut_blocks: BTreeSet<RBlockId> = BTreeSet::new();
    for &(ub, uo) in &du.uses[v] {
        if !doms.is_reachable(ub) || slice_set.contains(&(ub, uo)) || is_noop_drop_loc(ub, uo) {
            continue;
        }
        if !loop_blocks.contains(&ub) || doms.dominates(ub, bi) || !doms.dominates(alloc_bb, ub) {
            return None;
        }
        mut_blocks.insert(ub);
    }
    if mut_blocks.is_empty() {
        return None;
    }

    // Compute LCA of `mut_blocks` in dominator tree and try candidate `body_entry` blocks walking
    // upward while strictly inside `loop_blocks` and NOT dominating `bi`.
    let mut lca = *mut_blocks.iter().next()?;
    for &b in mut_blocks.iter().skip(1) {
        lca = cfg.dom_lca(lca, b)?;
    }

    let mut cand_body_opt = Some(lca);
    for _ in 0..16 {
        let Some(body_entry) = cand_body_opt else {
            break;
        };
        cand_body_opt = doms.idom[body_entry];
        if !loop_blocks.contains(&body_entry)
            || doms.dominates(body_entry, bi)
            || !func.blocks[body_entry].params.is_empty()
            || claimed_sunk_blocks.contains(&body_entry)
        {
            continue;
        }

        // Walk candidate `merge_bb` upward from `bi` along `idom` inside `loop_blocks`.
        let mut cand_merge_opt = Some(bi);
        for _ in 0..16 {
            let Some(merge_bb) = cand_merge_opt else {
                break;
            };
            cand_merge_opt = doms.idom[merge_bb];
            if !loop_blocks.contains(&merge_bb) || merge_bb == alloc_bb {
                break;
            }
            if !func.blocks[merge_bb].params.is_empty()
                || claimed_sunk_blocks.contains(&merge_bb)
                || existing_sunk.iter().any(|sr| {
                    sr.merge_bb == merge_bb
                        || sr.guard_blocks.contains(&merge_bb)
                        || sr.body_blocks.contains(&merge_bb)
                })
            {
                continue;
            }
            let Some(guard_entry) = doms.idom[merge_bb] else {
                continue;
            };
            if guard_entry == merge_bb
                || guard_entry == body_entry
                || !loop_blocks.contains(&guard_entry)
                || !doms.dominates(alloc_bb, guard_entry)
                || !doms.dominates(guard_entry, body_entry)
            {
                continue;
            }

            // Collect `body_blocks` via normal-flow BFS from `body_entry` stopping at `merge_bb`.
            let mut body_blocks: BTreeSet<RBlockId> = BTreeSet::from([body_entry]);
            let mut bwork = vec![body_entry];
            let mut body_ok = true;
            while let Some(b) = bwork.pop() {
                if body_blocks.len() > 64
                    || !loop_blocks.contains(&b)
                    || !doms.dominates(body_entry, b)
                {
                    body_ok = false;
                    break;
                }
                if b == bi
                    || b == guard_entry
                    || claimed_sunk_blocks.contains(&b)
                    || existing_sunk.iter().any(|sr| {
                        sr.guard_blocks.contains(&b)
                            || sr.body_blocks.contains(&b)
                            || sr.merge_bb == b
                    })
                {
                    body_ok = false;
                    break;
                }
                match &func.blocks[b].term {
                    RTerm::Goto(t) => {
                        if t.block != merge_bb && body_blocks.insert(t.block) {
                            bwork.push(t.block);
                        }
                    }
                    RTerm::Switch { cases, default, .. } => {
                        for c in cases {
                            if c.target.block != merge_bb && body_blocks.insert(c.target.block) {
                                bwork.push(c.target.block);
                            }
                        }
                        if default.block != merge_bb && body_blocks.insert(default.block) {
                            bwork.push(default.block);
                        }
                    }
                    RTerm::Invoke { normal, unwind, .. } => {
                        if can_reach_ret[unwind.block.0 as usize] {
                            body_ok = false;
                            break;
                        }
                        if normal.block != merge_bb && body_blocks.insert(normal.block) {
                            bwork.push(normal.block);
                        }
                    }
                    RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {
                        body_ok = false;
                        break;
                    }
                }
            }
            if !body_ok || !mut_blocks.is_subset(&body_blocks) {
                continue;
            }
            // Verify single-entry into `body_blocks` (except `body_entry`) and no overlap with
            // `slice_set`, `claimed`, or `key_protected`.
            let mut body_sese_ok = true;
            for &b in &body_blocks {
                if b != body_entry
                    && doms.preds[b]
                        .iter()
                        .any(|&p| doms.is_reachable(p) && !body_blocks.contains(&p))
                {
                    body_sese_ok = false;
                    break;
                }
                let blk = &func.blocks[b];
                let max_o = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
                for oi in 0..max_o {
                    if slice_set.contains(&(b, oi))
                        || claimed.contains(&(b, oi))
                        || key_protected.contains(&(b, oi))
                    {
                        body_sese_ok = false;
                        break;
                    }
                }
                if !body_sese_ok {
                    break;
                }
            }
            if !body_sese_ok {
                continue;
            }

            // Collect `guard_blocks` via BFS from `guard_entry` stopping at `{body_entry, merge_bb}`.
            let mut guard_blocks: BTreeSet<RBlockId> = BTreeSet::from([guard_entry]);
            let mut gwork = vec![guard_entry];
            let mut guard_ok = true;
            let mut saw_to_body = false;
            let mut saw_to_merge = false;
            while let Some(g) = gwork.pop() {
                if guard_blocks.len() > 8
                    || !loop_blocks.contains(&g)
                    || !doms.dominates(guard_entry, g)
                    || body_blocks.contains(&g)
                    || claimed_sunk_blocks.contains(&g)
                    || existing_sunk
                        .iter()
                        .any(|sr| sr.guard_blocks.contains(&g) || sr.body_blocks.contains(&g))
                {
                    guard_ok = false;
                    break;
                }
                match &func.blocks[g].term {
                    RTerm::Goto(t) => {
                        if t.block == body_entry {
                            if !t.args.is_empty() {
                                guard_ok = false;
                                break;
                            }
                            saw_to_body = true;
                        } else if t.block == merge_bb {
                            if !t.args.is_empty() {
                                guard_ok = false;
                                break;
                            }
                            saw_to_merge = true;
                        } else if guard_blocks.insert(t.block) {
                            gwork.push(t.block);
                        }
                    }
                    RTerm::Switch { cases, default, .. } => {
                        for c in cases {
                            if c.target.block == body_entry {
                                if !c.target.args.is_empty() {
                                    guard_ok = false;
                                }
                                saw_to_body = true;
                            } else if c.target.block == merge_bb {
                                if !c.target.args.is_empty() {
                                    guard_ok = false;
                                }
                                saw_to_merge = true;
                            } else if guard_blocks.insert(c.target.block) {
                                gwork.push(c.target.block);
                            }
                        }
                        if default.block == body_entry {
                            if !default.args.is_empty() {
                                guard_ok = false;
                            }
                            saw_to_body = true;
                        } else if default.block == merge_bb {
                            if !default.args.is_empty() {
                                guard_ok = false;
                            }
                            saw_to_merge = true;
                        } else if guard_blocks.insert(default.block) {
                            gwork.push(default.block);
                        }
                        if !guard_ok {
                            break;
                        }
                    }
                    _ => {
                        guard_ok = false;
                        break;
                    }
                }
            }
            if !guard_ok || !saw_to_body || !saw_to_merge {
                continue;
            }

            // Verify `guard_blocks` is a loop-free DAG (topological sort check).
            {
                let mut indeg: BTreeMap<RBlockId, usize> =
                    guard_blocks.iter().map(|&g| (g, 0)).collect();
                for &g in &guard_blocks {
                    func.blocks[g].term.for_each_succ(|s| {
                        if let Some(d) = indeg.get_mut(&s) {
                            *d += 1;
                        }
                    });
                }
                let mut q: Vec<RBlockId> = indeg
                    .iter()
                    .filter(|&(_, &d)| d == 0)
                    .map(|(&g, _)| g)
                    .collect();
                let mut visited_dag = 0usize;
                while let Some(u) = q.pop() {
                    visited_dag += 1;
                    func.blocks[u].term.for_each_succ(|s| {
                        if let Some(d) = indeg.get_mut(&s) {
                            *d -= 1;
                            if *d == 0 {
                                q.push(s);
                            }
                        }
                    });
                }
                if visited_dag != guard_blocks.len() {
                    continue;
                }
            }

            // Verify every reachable predecessor of `body_entry` is in `guard_blocks`, and every
            // reachable predecessor of `merge_bb` is in `guard_blocks ∪ body_blocks`.
            if doms.preds[body_entry]
                .iter()
                .any(|&p| doms.is_reachable(p) && !guard_blocks.contains(&p))
            {
                continue;
            }
            if doms.preds[merge_bb].iter().any(|&p| {
                doms.is_reachable(p) && !guard_blocks.contains(&p) && !body_blocks.contains(&p)
            }) {
                continue;
            }

            // Verify `guard_blocks` never uses `v`, and non-entry guard blocks contain only pure
            // non-calling/non-allocating/non-mutating ops whose outputs do not escape `guard_blocks`.
            let mut guard_ops_ok = true;
            for &g in &guard_blocks {
                let mut uses_v = false;
                for op in func.blocks[g].all_ops() {
                    op.kind.for_each_use(|u| {
                        if u == v {
                            uses_v = true;
                        }
                    });
                }
                func.blocks[g].term.for_each_use(|u| {
                    if u == v {
                        uses_v = true;
                    }
                });
                if uses_v {
                    guard_ops_ok = false;
                    break;
                }
                if g != guard_entry {
                    for op in &func.blocks[g].plain_ops {
                        let disallowed_call = matches!(op.kind, OpKind::Call { .. })
                            && !matches!(
                                call_host_intrinsic(op, interns),
                                Some(
                                    HostIntrinsic::StrictEq
                                        | HostIntrinsic::IsUndefined
                                        | HostIntrinsic::IsNull
                                        | HostIntrinsic::Truthy
                                        | HostIntrinsic::PropGet
                                        | HostIntrinsic::SlotGet
                                        | HostIntrinsic::Read
                                        | HostIntrinsic::Erase
                                )
                            );
                        if !op_is_keyed_absorbable(op, func, interns, facts)
                            || disallowed_call
                            || matches!(
                                op.kind,
                                OpKind::CellAlloc(_)
                                    | OpKind::CellStore { .. }
                                    | OpKind::SetField { .. }
                                    | OpKind::SetDiscriminant { .. }
                                    | OpKind::StoreThrough { .. }
                            )
                        {
                            guard_ops_ok = false;
                            break;
                        }
                        if let Some(res) = op.result {
                            if du.uses[res].iter().any(|&(ub, _)| {
                                doms.is_reachable(ub) && !guard_blocks.contains(&ub)
                            }) {
                                guard_ops_ok = false;
                                break;
                            }
                        }
                    }
                }
                if !guard_ops_ok {
                    break;
                }
            }
            if !guard_ops_ok {
                continue;
            }

            // Verify NO value defined inside `body_blocks` has any reachable non-noop-drop use
            // outside `body_blocks`.
            let mut no_live_out = true;
            for &b in &body_blocks {
                for &p in &func.blocks[b].params {
                    if du.uses[p].iter().any(|&(ub, uo)| {
                        doms.is_reachable(ub)
                            && !body_blocks.contains(&ub)
                            && !is_noop_drop_loc(ub, uo)
                    }) || (du.term_uses[p]
                        && func.blocks.iter_enumerated().any(|(tb, tblk)| {
                            doms.is_reachable(tb) && !body_blocks.contains(&tb) && {
                                let mut used = false;
                                tblk.term.for_each_use(|u| {
                                    if u == p {
                                        used = true;
                                    }
                                });
                                used
                            }
                        }))
                    {
                        no_live_out = false;
                        break;
                    }
                }
                if !no_live_out {
                    break;
                }
                for op in func.blocks[b].all_ops() {
                    if let Some(res) = op.result {
                        if du.uses[res].iter().any(|&(ub, uo)| {
                            doms.is_reachable(ub)
                                && !body_blocks.contains(&ub)
                                && !is_noop_drop_loc(ub, uo)
                        }) || (du.term_uses[res]
                            && func.blocks.iter_enumerated().any(|(tb, tblk)| {
                                doms.is_reachable(tb) && !body_blocks.contains(&tb) && {
                                    let mut used = false;
                                    tblk.term.for_each_use(|u| {
                                        if u == res {
                                            used = true;
                                        }
                                    });
                                    used
                                }
                            }))
                        {
                            no_live_out = false;
                            break;
                        }
                    }
                }
                if !no_live_out {
                    break;
                }
            }
            if !no_live_out {
                continue;
            }

            // Verify `body_blocks` is strictly region-pure (allowing mutations of `v`) and collect
            // its external inputs (all of which MUST dominate `guard_entry`!).
            let empty_cold = BTreeSet::new();
            let empty_keep = BTreeSet::new();
            let Some((ext_vals, ext_cells)) = check_region_pure_and_collect_inputs(
                func,
                interns,
                funcs,
                items,
                heap,
                facts,
                du,
                mut_info,
                doms,
                &body_blocks,
                &empty_cold,
                body_entry,
                &empty_keep,
                Some(v),
                false,
            ) else {
                continue;
            };

            let all_ext_dom_guard = ext_vals.iter().all(|&u| {
                if let Some((db, _)) = du.defs[u] {
                    doms.dominates(db, guard_entry)
                } else if let Some(&(pb, _)) = mut_info.param_block.get(&u) {
                    doms.dominates(pb, guard_entry)
                } else {
                    false
                }
            });
            if !all_ext_dom_guard {
                continue;
            }

            return Some((
                SunkGuardedRegion {
                    container_val: v,
                    alloc_op: (alloc_bb, alloc_oi),
                    guard_blocks,
                    body_entry,
                    body_blocks,
                    merge_bb,
                },
                ext_vals,
                ext_cells,
            ));
        }
    }

    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "resolves an external keyed-site dependency into Val, CellLoad, RefDeref, ClosureUpvar, or peeled sub-values"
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
                        StandardOperation::VecAsSlice
                            | StandardOperation::NativeVecAsSlice
                            | StandardOperation::StringAsStr
                            | StandardOperation::NativeStrAsStr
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

    // Single non-ZST upvar `Closure` capturing a comparable `T` or immutable `&T` / `*const T`
    // where `T` is comparable: project `Field(v, field_idx)` (and `Deref` if ref).
    if let Some(TypeKind::Closure { upvars, .. }) = types.get(types.peeled(v_ty)).map(|d| &d.kind) {
        let mut single: Option<(u32, TypeId)> = None;
        let mut multi = false;
        for (idx, &uty) in upvars.iter().enumerate() {
            if types.is_zst(uty) {
                continue;
            }
            if single.is_some() {
                multi = true;
                break;
            }
            single = Some((idx as u32, uty));
        }
        if !multi {
            if let Some((field, field_ty)) = single {
                if eq_class_of(interns, heap, field_ty).is_comparable() {
                    dep_set.insert(KeyedDep::ClosureUpvar {
                        base: v,
                        field,
                        field_ty,
                        deref_ty: None,
                    });
                    return Ok(());
                }
                if let Some(
                    TypeKind::Reference {
                        pointee,
                        mutable: false,
                    }
                    | TypeKind::RawPointer {
                        pointee,
                        mutable: false,
                    },
                ) = types.get(types.peeled(field_ty)).map(|d| &d.kind)
                {
                    if eq_class_of(interns, heap, *pointee).is_comparable() {
                        dep_set.insert(KeyedDep::ClosureUpvar {
                            base: v,
                            field,
                            field_ty,
                            deref_ty: Some(*pointee),
                        });
                        return Ok(());
                    }
                }
            }
        }
    }

    Err("ext-dep-incomparable")
}

enum DiamondPeelResult {
    SingleConst,
    ArmTag(PlannedDiamondArmTag),
    FreeDeps(Vec<ValueId>),
}

fn const_leaf_key(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<ConstLeafKey> {
    for _ in 0..8 {
        let (bi, oi) = defs[v]?;
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Const(ConstTree::Str(sid)) => {
                return interns.str(*sid).map(|s| ConstLeafKey::Str(s.to_owned()));
            }
            OpKind::Const(ConstTree::Reference(inner)) => match inner.as_ref() {
                ConstTree::Str(sid) => {
                    return interns.str(*sid).map(|s| ConstLeafKey::Str(s.to_owned()));
                }
                ConstTree::Scalar { bits, bytes } => {
                    return Some(ConstLeafKey::Scalar {
                        bits: *bits,
                        bytes: *bytes,
                    });
                }
                _ => return None,
            },
            OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                return Some(ConstLeafKey::Scalar {
                    bits: *bits,
                    bytes: *bytes,
                });
            }
            OpKind::Const(ConstTree::Variant { variant, fields }) if fields.is_empty() => {
                return Some(ConstLeafKey::UnitVariant(*variant));
            }
            OpKind::Const(ConstTree::Unit) => return Some(ConstLeafKey::Unit),
            OpKind::Call { .. } => match call_host_intrinsic(op, interns) {
                Some(HostIntrinsic::Null) => return Some(ConstLeafKey::Null),
                Some(HostIntrinsic::Undefined) => return Some(ConstLeafKey::Undefined),
                _ => return None,
            },
            _ => return None,
        }
    }
    None
}

/// Checks if block parameter `(join_bb, param_pos)` is the output of a pure `Switch` diamond
/// (`split_bb = idom[join_bb] -> { pure arms } -> join_bb`). When every incoming arm passes a
/// compile-time constant, narrows to a compact scalar arm tag on `join_bb` instead of leaking
/// free diamond inputs; otherwise returns the `Switch` scrutinee plus non-constant free values
/// (rejecting any value defined as a block param inside `diamond_blocks`).
#[expect(
    clippy::too_many_arguments,
    reason = "verifies SESE pure Switch diamond and supports constant-leaf arm-tag narrowing"
)]
fn peel_pure_switch_diamond(
    func: &Func,
    interns: &Interns,
    doms: &Dominators,
    in_loop: &[bool],
    du: &DefsAndUses,
    param_block: &BTreeMap<ValueId, (RBlockId, usize)>,
    facts: &ProgramReactFacts,
    anchor_bb: RBlockId,
    join_bb: RBlockId,
    param_pos: usize,
) -> Option<DiamondPeelResult> {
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

    // Arm-tag narrowing: if `join_bb` dominates `anchor_bb`, no predecessor (reachable or
    // unreachable) targets `join_bb` via `Invoke`, and EVERY reachable edge into `join_bb` passes
    // a compile-time constant for `param_pos`, narrow to a compact scalar arm tag!
    if doms.dominates(join_bb, anchor_bb) {
        let any_invoke_pred = func.blocks.iter().any(|blk| {
            matches!(
                &blk.term,
                RTerm::Invoke { normal, unwind, .. }
                    if normal.block == join_bb || unwind.block == join_bb
            )
        });
        if !any_invoke_pred {
            let mut edge_keys: BTreeMap<(RBlockId, usize), ConstLeafKey> = BTreeMap::new();
            let mut distinct_keys: BTreeSet<ConstLeafKey> = BTreeSet::new();
            let mut all_const = true;
            for &pred in &doms.preds[join_bb] {
                if !doms.is_reachable(pred) {
                    continue;
                }
                let mut edge_ord = 0usize;
                func.blocks[pred].term.for_each_target(|t| {
                    if t.block == join_bb {
                        if let Some(key) = t
                            .args
                            .get(param_pos)
                            .and_then(|&a| const_leaf_key(func, interns, &du.defs, a))
                        {
                            distinct_keys.insert(key.clone());
                            edge_keys.insert((pred, edge_ord), key);
                        } else {
                            all_const = false;
                        }
                        edge_ord += 1;
                    }
                });
            }
            if all_const && !edge_keys.is_empty() {
                if distinct_keys.len() <= 1 {
                    return Some(DiamondPeelResult::SingleConst);
                }
                let key_to_tag: BTreeMap<ConstLeafKey, u32> = distinct_keys
                    .into_iter()
                    .enumerate()
                    .map(|(i, k)| (k, i as u32))
                    .collect();
                let edge_tags: BTreeMap<(RBlockId, usize), u32> = edge_keys
                    .into_iter()
                    .map(|(e, k)| (e, key_to_tag[&k]))
                    .collect();
                return Some(DiamondPeelResult::ArmTag(PlannedDiamondArmTag {
                    join_bb,
                    param_pos,
                    edge_tags,
                }));
            }
        }
    }

    let is_param_inside_diamond = |u: ValueId| -> bool {
        param_block
            .get(&u)
            .is_some_and(|&(pb, _)| diamond_blocks.contains(&pb))
    };

    // Verify all ops inside `diamond_blocks` are pure and collect external values flowing into
    // `join_bb.params[param_pos]` or nested switches.
    let mut free_deps: Vec<ValueId> = vec![*scrut];
    for &b in &diamond_blocks {
        for op in &func.blocks[b].plain_ops {
            if !op_is_keyed_absorbable(op, func, interns, facts) {
                return None;
            }
            let mut bad_param = false;
            op.kind.for_each_use(|u| {
                if is_param_inside_diamond(u) {
                    bad_param = true;
                    return;
                }
                let inside = du.defs[u].is_some_and(|(ub, _)| diamond_blocks.contains(&ub));
                if !inside && !is_const_or_leaf(func, interns, du, u) {
                    free_deps.push(u);
                }
            });
            if bad_param {
                return None;
            }
        }
        if let RTerm::Switch { scrut: s2, .. } = &func.blocks[b].term {
            if is_param_inside_diamond(*s2) {
                return None;
            }
            let inside = du.defs[*s2].is_some_and(|(ub, _)| diamond_blocks.contains(&ub));
            if !inside && !is_const_or_leaf(func, interns, du, *s2) {
                free_deps.push(*s2);
            }
        }
        let mut bad_edge_param = false;
        func.blocks[b].term.for_each_target(|t| {
            if t.block == join_bb {
                if let Some(&arg) = t.args.get(param_pos) {
                    if is_param_inside_diamond(arg) {
                        bad_edge_param = true;
                        return;
                    }
                    let inside = du.defs[arg].is_some_and(|(ub, _)| diamond_blocks.contains(&ub));
                    if !inside && !is_const_or_leaf(func, interns, du, arg) {
                        free_deps.push(arg);
                    }
                }
            }
        });
        if bad_edge_param {
            return None;
        }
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

    Some(DiamondPeelResult::FreeDeps(free_deps))
}

fn is_const_or_leaf(func: &Func, interns: &Interns, du: &DefsAndUses, v: ValueId) -> bool {
    is_zero_cost_leaf_val(func, interns, du, v)
}

fn is_zero_cost_leaf_val(func: &Func, interns: &Interns, du: &DefsAndUses, v: ValueId) -> bool {
    let Some((b, o)) = du.defs[v] else {
        return false;
    };
    let Some(op) = func.blocks[b].op(o) else {
        return false;
    };
    if is_zero_cost_leaf_op(op, interns) {
        return true;
    }
    if call_host_intrinsic(op, interns) == Some(HostIntrinsic::Erase) {
        if let OpKind::Call { args, .. } = &op.kind {
            if args.len() == 1 && static_str_of(func, interns, &du.defs, args[0]).is_some() {
                return true;
            }
        }
    }
    false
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

#[expect(
    clippy::too_many_lines,
    reason = "applies diamond arm tags, guarded SESE cond_join blocks, op extraction, and per-key site CFG emission"
)]
fn apply_planned_keyed_sites(
    candidate: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    sites: &[PlannedKeyedSite],
) -> Option<()> {
    // 1. Apply constant-leaf diamond arm-tag block parameters BEFORE computing `orig_plain_len`
    //    (all predecessors of `join_bb` are `Goto`/`Switch`, so appending `Const(tag)` at the end
    //    of `pred.plain_ops` never shifts any existing op index!).
    let mut diamond_tag_cache: BTreeMap<(RBlockId, usize), ValueId> = BTreeMap::new();
    let mut site_diamond_tags: Vec<Vec<ValueId>> = Vec::with_capacity(sites.len());
    for site in sites {
        let mut tags = Vec::with_capacity(site.diamond_arm_tags.len());
        for dplan in &site.diamond_arm_tags {
            let key = (dplan.join_bb, dplan.param_pos);
            let tag_val = if let Some(&existing) = diamond_tag_cache.get(&key) {
                existing
            } else {
                let origin = candidate.blocks[dplan.join_bb]
                    .plain_ops
                    .first()
                    .map_or(OriginId(0), |o| o.origin);
                let tag_param = candidate.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
                candidate.blocks[dplan.join_bb].params.push(tag_param);
                let n_blocks = candidate.blocks.len();
                for pred_i in 0..n_blocks {
                    let pred_bi = RBlockId(pred_i as u32);
                    let mut edge_count = 0usize;
                    candidate.blocks[pred_bi].term.for_each_target(|t| {
                        if t.block == dplan.join_bb {
                            edge_count += 1;
                        }
                    });
                    if edge_count == 0 {
                        continue;
                    }
                    let mut tag_consts: BTreeMap<u32, ValueId> = BTreeMap::new();
                    for ord in 0..edge_count {
                        let tag = dplan.edge_tags.get(&(pred_bi, ord)).copied().unwrap_or(0);
                        tag_consts.entry(tag).or_insert_with(|| {
                            emit_const_u32(candidate, pred_bi, ids, tag, origin)
                        });
                    }
                    let mut edge_ord = 0usize;
                    candidate.blocks[pred_bi].term.for_each_target_mut(|t| {
                        if t.block == dplan.join_bb {
                            let tag = dplan
                                .edge_tags
                                .get(&(pred_bi, edge_ord))
                                .copied()
                                .unwrap_or(0);
                            t.args.push(tag_consts[&tag]);
                            edge_ord += 1;
                        }
                    });
                }
                diamond_tag_cache.insert(key, tag_param);
                tag_param
            };
            tags.push(tag_val);
        }
        site_diamond_tags.push(tags);
    }

    // 2. Insert `cond_join_bb(cond_val: bool)` before each sunk guarded region's `merge_bb` and
    //    redirect `guard_blocks` edges to `cond_join_bb(true/false)` (before `orig_plain_len`!).
    let mut site_sunk_conds: Vec<Vec<ValueId>> = Vec::with_capacity(sites.len());
    for site in sites {
        let mut conds = Vec::with_capacity(site.sunk_regions.len());
        for sr in &site.sunk_regions {
            let origin = candidate.blocks[sr.merge_bb]
                .plain_ops
                .first()
                .map_or(OriginId(0), |o| o.origin);
            let cond_join_bb = push_empty_block(candidate);
            let cond_val = candidate.push_value(ids.base.bool_ty, Carrier::Baseline, origin);
            candidate.blocks[cond_join_bb].params.push(cond_val);
            candidate.blocks[cond_join_bb].term = RTerm::Goto(BlockTarget::bare(sr.merge_bb));
            for &g in &sr.guard_blocks {
                let mut needs_true = false;
                let mut needs_false = false;
                candidate.blocks[g].term.for_each_target(|t| {
                    if t.block == sr.body_entry {
                        needs_true = true;
                    } else if t.block == sr.merge_bb {
                        needs_false = true;
                    }
                });
                let t_val = needs_true.then(|| emit_const_bool(candidate, g, ids, true, origin));
                let f_val = needs_false.then(|| emit_const_bool(candidate, g, ids, false, origin));
                candidate.blocks[g].term.for_each_target_mut(|t| {
                    if t.block == sr.body_entry {
                        t.block = cond_join_bb;
                        t.args.push(t_val.expect("needs_true checked"));
                    } else if t.block == sr.merge_bb {
                        t.block = cond_join_bb;
                        t.args.push(f_val.expect("needs_false checked"));
                    }
                });
            }
            conds.push(cond_val);
        }
        site_sunk_conds.push(conds);
    }

    let orig_plain_len: IndexVec<RBlockId, usize> =
        candidate.blocks.iter().map(|b| b.plain_ops.len()).collect();

    // Remove every absorbed op (including sunk guarded container `alloc_op`s) from its original
    // block and store in `extracted`.
    let mut removed_by_block: BTreeMap<RBlockId, BTreeSet<usize>> = BTreeMap::new();
    let mut anchor_by_block: BTreeMap<RBlockId, Vec<usize>> = BTreeMap::new();
    for (idx, s) in sites.iter().enumerate() {
        for &(sb, so) in &s.slice_ops {
            removed_by_block.entry(sb).or_default().insert(so);
        }
        for sr in &s.sunk_regions {
            removed_by_block
                .entry(sr.alloc_op.0)
                .or_default()
                .insert(sr.alloc_op.1);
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

            let mut sunk_allocs: Vec<(ExtractedOp, ValueId, &SunkGuardedRegion)> =
                Vec::with_capacity(site.sunk_regions.len());
            for (r_idx, sr) in site.sunk_regions.iter().enumerate() {
                let alloc_op = extracted.remove(&sr.alloc_op)?;
                sunk_allocs.push((alloc_op, site_sunk_conds[s_idx][r_idx], sr));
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
                candidate,
                interns,
                heap,
                ids,
                cur_bb,
                site,
                &site_diamond_tags[s_idx],
                &site_sunk_conds[s_idx],
                sunk_allocs,
                memo_ops,
                join_goto,
                origin,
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
#[expect(
    clippy::too_many_arguments,
    reason = "materializes Val/CellLoad/RefDeref/ClosureUpvar/DiamondArmTag/GuardedCond into typed SSA values"
)]
fn materialize_keyed_dep(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    bb: RBlockId,
    dep: &KeyedDep,
    diamond_tags: &[ValueId],
    sunk_conds: &[ValueId],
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
        KeyedDep::ClosureUpvar {
            base,
            field,
            field_ty,
            deref_ty,
        } => {
            let f_val = func.push_value(field_ty, Carrier::Baseline, origin);
            func.blocks[bb].plain_ops.push(Op {
                result: Some(f_val),
                origin,
                kind: OpKind::Field {
                    base,
                    variant: None,
                    field,
                },
            });
            if let Some(pty) = deref_ty {
                let d_val = func.push_value(pty, Carrier::Baseline, origin);
                func.blocks[bb].plain_ops.push(Op {
                    result: Some(d_val),
                    origin,
                    kind: OpKind::Deref(f_val),
                });
                (d_val, pty)
            } else {
                (f_val, field_ty)
            }
        }
        KeyedDep::DiamondArmTag(idx) => {
            let tag_v = *diamond_tags.get(idx)?;
            return Some((tag_v, ids.base.u32_ty));
        }
        KeyedDep::GuardedCond(idx) => {
            let cond_v = *sunk_conds.get(idx)?;
            return Some((cond_v, ids.base.bool_ty));
        }
    };

    // Project `NativeString` to its immutable JS string field `.s` so slot storage never retains
    // the mutable `{ s, cap }` wrapper and comparisons compile to a single JS `===`.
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
        let raw_js = emit_raw_to_js(func, bb, ids, raw_v, origin);
        let s_val = emit_prop_get_str(func, bb, ids, raw_js, ids.s_s, origin);
        return Some((s_val, ids.base.js_val_ty));
    }

    Some((raw_v, raw_ty))
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "emits persistent generation-stamped Map lookup, zero-alloc hit stamping, in-place miss update, guarded SESE sinking, and packed slot_box handoff"
)]
fn emit_keyed_site_cfg(
    func: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    cur_bb: RBlockId,
    site: &PlannedKeyedSite,
    diamond_tags: &[ValueId],
    sunk_conds: &[ValueId],
    sunk_allocs: Vec<(ExtractedOp, ValueId, &SunkGuardedRegion)>,
    memo_ops: Vec<ExtractedOp>,
    join_goto: Option<BlockTarget>,
    origin: OriginId,
) -> Option<(RBlockId, ValueId, Vec<RBlockId>)> {
    let types = &interns.types;

    // 1. Materialize primitive Map key & all deps in `cur_bb` before checking active cache frame.
    let map_key = emit_map_key(func, interns, heap, cur_bb, site.map_key_val, origin)?;
    let mut mat_deps: Vec<(ValueId, TypeId)> = Vec::with_capacity(site.deps.len());
    for dep in &site.deps {
        mat_deps.push(materialize_keyed_dep(
            func,
            interns,
            heap,
            ids,
            cur_bb,
            dep,
            diamond_tags,
            sunk_conds,
            origin,
        )?);
    }

    let needs_slot_box = site.slot_box_len > 0;
    let inner_slot_idx = 1 + mat_deps.len() as u32;
    let gen_slot = inner_slot_idx + u32::from(needs_slot_box);
    let expected_entry_len = gen_slot + 1;

    // 2. Read active persistent cache frame `state = $kc[0]` (`[map, gen, touched]` or `undefined`).
    let kc_cell = emit_keyed_stack_cell(func, cur_bb, ids, origin);
    let state = emit_slot_get(func, cur_bb, ids, kc_cell, 0, origin);
    let no_frame = emit_is_undefined(func, cur_bb, ids, state, origin);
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
        cases: vec![crate::jir::repr::SwitchCase {
            value: 1,
            target: BlockTarget {
                block: miss_bb,
                args: vec![undef_entry],
            },
        }],
        default: BlockTarget::bare(lookup_bb),
    };

    // 3. In `lookup_bb`: read `map = state[0]`, `gen = state[1]`, `prev_entry = map.get(map_key)`.
    let map = emit_slot_get(func, lookup_bb, ids, state, 0, origin);
    let gen = emit_slot_get(func, lookup_bb, ids, state, 1, origin);
    let prev_entry = emit_map_get(func, lookup_bb, ids, map, map_key, origin);
    let entry_undef = emit_is_undefined(func, lookup_bb, ids, prev_entry, origin);
    let len_chk_bb = push_empty_block(func);
    func.blocks[lookup_bb].term = RTerm::Switch {
        scrut: entry_undef,
        scrut_ty: ids.base.bool_ty,
        cases: vec![crate::jir::repr::SwitchCase {
            value: 1,
            target: BlockTarget {
                block: miss_bb,
                args: vec![undef_entry],
            },
        }],
        default: BlockTarget::bare(len_chk_bb),
    };

    // Verify `prev_entry.length === expected_entry_len` so peer sites in the same frame with
    // different dep counts (e.g. `$iH` + `$b1` in `list-filter-map`) cleanly allocate a fresh
    // shaped entry rather than misreading or mis-sizing an entry from another site. If the
    // replaced entry was ALREADY stamped in the current generation (duplicate key across peer
    // sites), decrement `state[2]` so `brand_new_bb`'s `+ 1` keeps `state[2]` exact!
    let prev_len_raw = emit_prop_get_str(func, len_chk_bb, ids, prev_entry, ids.s_length, origin);
    let exp_len_v = emit_const_u32(func, len_chk_bb, ids, expected_entry_len, origin);
    let len_ok = emit_strict_eq(func, len_chk_bb, ids, prev_len_raw, exp_len_v, origin);
    let first_cmp_bb = if mat_deps.is_empty() {
        hit_bb
    } else {
        push_empty_block(func)
    };
    let mismatch_len_bb = push_empty_block(func);
    let mismatch_dec_bb = push_empty_block(func);
    emit_branch_bool(func, len_chk_bb, ids, len_ok, first_cmp_bb, mismatch_len_bb);

    let prev_len_u32 = emit_read_typed(
        func,
        mismatch_len_bb,
        ids,
        prev_len_raw,
        ids.base.u32_ty,
        origin,
    );
    let one_u32 = emit_const_u32(func, mismatch_len_bb, ids, 1, origin);
    let prev_last_idx = func.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
    func.blocks[mismatch_len_bb].plain_ops.push(Op {
        result: Some(prev_last_idx),
        origin,
        kind: OpKind::Binary {
            op: BinaryOp::Sub,
            l: prev_len_u32,
            r: one_u32,
            ty: ids.base.u32_ty,
        },
    });
    let prev_m_gen = super::eq_synth::emit_slot_get_val(
        func,
        mismatch_len_bb,
        ids,
        prev_entry,
        prev_last_idx,
        origin,
    );
    let prev_m_same_gen = emit_strict_eq(func, mismatch_len_bb, ids, prev_m_gen, gen, origin);
    func.blocks[mismatch_len_bb].term = RTerm::Switch {
        scrut: prev_m_same_gen,
        scrut_ty: ids.base.bool_ty,
        cases: vec![crate::jir::repr::SwitchCase {
            value: 1,
            target: BlockTarget::bare(mismatch_dec_bb),
        }],
        default: BlockTarget {
            block: miss_bb,
            args: vec![undef_entry],
        },
    };
    let mm_t_raw = emit_slot_get(func, mismatch_dec_bb, ids, state, 2, origin);
    let mm_t_f64 = emit_read_typed(func, mismatch_dec_bb, ids, mm_t_raw, ids.f64_ty, origin);
    let one_f64 = emit_const_f64(func, mismatch_dec_bb, ids, 1.0, origin);
    let mm_t_prev = func.push_value(ids.f64_ty, Carrier::Baseline, origin);
    func.blocks[mismatch_dec_bb].plain_ops.push(Op {
        result: Some(mm_t_prev),
        origin,
        kind: OpKind::Binary {
            op: BinaryOp::Sub,
            l: mm_t_f64,
            r: one_f64,
            ty: ids.f64_ty,
        },
    });
    emit_slot_set(func, mismatch_dec_bb, ids, state, 2, mm_t_prev, origin);
    func.blocks[mismatch_dec_bb].term = RTerm::Goto(BlockTarget {
        block: miss_bb,
        args: vec![undef_entry],
    });

    // 4. Compare each dep against `prev_entry[1 + j]`. On mismatch, jump to `miss_bb(prev_entry)`
    //    so miss mutates `prev_entry` IN PLACE (zero array alloc, zero `Map.set`, and preserves
    //    `prev_entry[inner_slot_idx]` when `needs_slot_box`)!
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

    // 5. `hit_bb`: reuse `prev_entry[0]`, stamp `prev_entry[gen_slot] = gen` & increment
    //    `state[2]` once per distinct key (ZERO `Map.set`, ZERO allocations!).
    let cached_raw = emit_slot_get(func, hit_bb, ids, prev_entry, 0, origin);
    let cached_el = emit_read_typed(func, hit_bb, ids, cached_raw, site.out_ty, origin);
    let prev_gen = emit_slot_get(func, hit_bb, ids, prev_entry, gen_slot, origin);
    let same_gen = emit_strict_eq(func, hit_bb, ids, prev_gen, gen, origin);
    let hit_stamp_bb = push_empty_block(func);
    func.blocks[hit_bb].term = RTerm::Switch {
        scrut: same_gen,
        scrut_ty: ids.base.bool_ty,
        cases: vec![crate::jir::repr::SwitchCase {
            value: 1,
            target: BlockTarget {
                block: join_bb,
                args: vec![cached_el],
            },
        }],
        default: BlockTarget::bare(hit_stamp_bb),
    };
    emit_slot_set(func, hit_stamp_bb, ids, prev_entry, gen_slot, gen, origin);
    let hit_t_raw = emit_slot_get(func, hit_stamp_bb, ids, state, 2, origin);
    let hit_t_f64 = emit_read_typed(func, hit_stamp_bb, ids, hit_t_raw, ids.f64_ty, origin);
    let hit_t_next = emit_f64_inc(func, hit_stamp_bb, ids, hit_t_f64, origin);
    emit_slot_set(func, hit_stamp_bb, ids, state, 2, hit_t_next, origin);
    func.blocks[hit_stamp_bb].term = RTerm::Goto(BlockTarget {
        block: join_bb,
        args: vec![cached_el],
    });

    // 6. `miss_bb(prev_entry_param)`: save key & all deps BEFORE running `memo_ops` so any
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

    // For keyed sites invoking a callee with a `KeyedCalleeCachePlan`, extract or allocate packed
    // `inner_slot_box = [u0; slot_box_len]`, isolate `$kc[0] = undefined`, and pass via `$kc[1]`.
    let (run_bb, nested_ctx) = if needs_slot_box {
        let pe_is_undef = emit_is_undefined(func, miss_bb, ids, prev_entry_param, origin);
        let alloc_box_bb = push_empty_block(func);
        let reuse_box_bb = push_empty_block(func);
        let run_nested_bb = push_empty_block(func);
        let inner_box_param = func.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
        func.blocks[run_nested_bb].params.push(inner_box_param);
        miss_blocks.extend([alloc_box_bb, reuse_box_bb, run_nested_bb]);
        emit_branch_bool(func, miss_bb, ids, pe_is_undef, alloc_box_bb, reuse_box_bb);

        let u0 = emit_undefined(func, alloc_box_bb, ids, origin);
        let fresh_box = emit_arr_lit(
            func,
            alloc_box_bb,
            ids,
            vec![u0; site.slot_box_len as usize],
            origin,
        );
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

    // 7A. Emit any sunk guarded SESE empty-container regions BEFORE remaining `memo_ops`:
    //     `alloc_op` -> `Switch(cond_val): 1 -> body_entry, default -> after_body_bb`.
    let mut cur_run = run_bb;
    for (alloc_op, cond_val, sr) in sunk_allocs {
        match alloc_op {
            ExtractedOp::Plain(op) => {
                func.blocks[cur_run].plain_ops.push(op);
            }
            ExtractedOp::Invoke { op, unwind } => {
                let next_bb = push_empty_block(func);
                miss_blocks.push(next_bb);
                let eff_unwind = if let Some((_, saved_kc1)) = nested_ctx {
                    let tramp = push_empty_block(func);
                    miss_blocks.push(tramp);
                    emit_slot_set(func, tramp, ids, kc_cell, 0, state, origin);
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
        let after_body_bb = push_empty_block(func);
        miss_blocks.push(after_body_bb);
        emit_branch_bool(func, cur_run, ids, cond_val, sr.body_entry, after_body_bb);

        for &bb in &sr.body_blocks {
            miss_blocks.push(bb);
            match &mut func.blocks[bb].term {
                RTerm::Invoke { normal, unwind, .. } => {
                    if normal.block == sr.merge_bb {
                        normal.block = after_body_bb;
                    }
                    if let Some((_, saved_kc1)) = nested_ctx {
                        if !sr.body_blocks.contains(&unwind.block) {
                            let orig_unwind = unwind.clone();
                            let tramp = push_empty_block(func);
                            miss_blocks.push(tramp);
                            emit_slot_set(func, tramp, ids, kc_cell, 0, state, origin);
                            emit_slot_set(func, tramp, ids, kc_cell, 1, saved_kc1, origin);
                            func.blocks[tramp].term = RTerm::Goto(orig_unwind);
                            if let RTerm::Invoke { unwind: u_mut, .. } = &mut func.blocks[bb].term {
                                *u_mut = BlockTarget::bare(tramp);
                            }
                        }
                    }
                }
                term => {
                    term.for_each_target_mut(|t| {
                        if t.block == sr.merge_bb {
                            t.block = after_body_bb;
                        }
                    });
                }
            }
        }
        cur_run = after_body_bb;
    }

    // 7B. Emit remaining `memo_ops` chain; if `nested_ctx.is_some()`, restore `$kc[0]`/`$kc[1]`
    //     on every unwind!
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
                    emit_slot_set(func, tramp, ids, kc_cell, 0, state, origin);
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
        emit_slot_set(func, cur_run, ids, kc_cell, 0, state, origin);
        emit_slot_set(func, cur_run, ids, kc_cell, 1, saved_kc1, origin);
    }

    // Copy output value before updating the persistent `Map` (only when `state !== undefined`).
    let fresh_out = func.push_value(site.out_ty, Carrier::Baseline, origin);
    func.blocks[cur_run].plain_ops.push(Op {
        result: Some(fresh_out),
        origin,
        kind: OpKind::Copy(site.out_val),
    });

    let write_bb = push_empty_block(func);
    let skip_write_bb = push_empty_block(func);
    let brand_new_bb = push_empty_block(func);
    let update_inplace_bb = push_empty_block(func);
    let stamp_inplace_bb = push_empty_block(func);
    miss_blocks.extend([
        write_bb,
        skip_write_bb,
        brand_new_bb,
        update_inplace_bb,
        stamp_inplace_bb,
    ]);
    emit_branch_bool(func, cur_run, ids, no_frame, skip_write_bb, write_bb);

    func.blocks[skip_write_bb].term = RTerm::Goto(BlockTarget {
        block: join_bb,
        args: vec![fresh_out],
    });

    let gen_w = emit_slot_get(func, write_bb, ids, state, 1, origin);
    let pe_undef_w = emit_is_undefined(func, write_bb, ids, prev_entry_param, origin);
    emit_branch_bool(
        func,
        write_bb,
        ids,
        pe_undef_w,
        brand_new_bb,
        update_inplace_bb,
    );

    // Brand-new key (`prev_entry === undefined`): allocate packed entry array, `map.set`, `touched++`.
    let mut entry_elems: Vec<ValueId> =
        Vec::with_capacity(2 + saved_deps.len() + usize::from(nested_ctx.is_some()));
    entry_elems.push(fresh_out);
    entry_elems.extend(saved_deps.iter().copied());
    if let Some((inner_box, _)) = nested_ctx {
        entry_elems.push(inner_box);
    }
    entry_elems.push(gen_w);
    let new_entry = emit_arr_lit(func, brand_new_bb, ids, entry_elems, origin);
    let map_w = emit_slot_get(func, brand_new_bb, ids, state, 0, origin);
    emit_map_set(func, brand_new_bb, ids, map_w, saved_key, new_entry, origin);
    let bn_t_raw = emit_slot_get(func, brand_new_bb, ids, state, 2, origin);
    let bn_t_f64 = emit_read_typed(func, brand_new_bb, ids, bn_t_raw, ids.f64_ty, origin);
    let bn_t_next = emit_f64_inc(func, brand_new_bb, ids, bn_t_f64, origin);
    emit_slot_set(func, brand_new_bb, ids, state, 2, bn_t_next, origin);
    func.blocks[brand_new_bb].term = RTerm::Goto(BlockTarget {
        block: join_bb,
        args: vec![fresh_out],
    });

    // Existing key miss (`prev_entry !== undefined`): mutate `prev_entry` IN PLACE (zero alloc,
    // zero `map.set`!).
    emit_slot_set(
        func,
        update_inplace_bb,
        ids,
        prev_entry_param,
        0,
        fresh_out,
        origin,
    );
    for (j, &sd) in saved_deps.iter().enumerate() {
        emit_slot_set(
            func,
            update_inplace_bb,
            ids,
            prev_entry_param,
            1 + j as u32,
            sd,
            origin,
        );
    }
    let prev_gen_w = emit_slot_get(
        func,
        update_inplace_bb,
        ids,
        prev_entry_param,
        gen_slot,
        origin,
    );
    let same_gen_w = emit_strict_eq(func, update_inplace_bb, ids, prev_gen_w, gen_w, origin);
    func.blocks[update_inplace_bb].term = RTerm::Switch {
        scrut: same_gen_w,
        scrut_ty: ids.base.bool_ty,
        cases: vec![crate::jir::repr::SwitchCase {
            value: 1,
            target: BlockTarget {
                block: join_bb,
                args: vec![fresh_out],
            },
        }],
        default: BlockTarget::bare(stamp_inplace_bb),
    };
    emit_slot_set(
        func,
        stamp_inplace_bb,
        ids,
        prev_entry_param,
        gen_slot,
        gen_w,
        origin,
    );
    let ip_t_raw = emit_slot_get(func, stamp_inplace_bb, ids, state, 2, origin);
    let ip_t_f64 = emit_read_typed(func, stamp_inplace_bb, ids, ip_t_raw, ids.f64_ty, origin);
    let ip_t_next = emit_f64_inc(func, stamp_inplace_bb, ids, ip_t_f64, origin);
    emit_slot_set(func, stamp_inplace_bb, ids, state, 2, ip_t_next, origin);
    func.blocks[stamp_inplace_bb].term = RTerm::Goto(BlockTarget {
        block: join_bb,
        args: vec![fresh_out],
    });

    Some((join_bb, join_param, miss_blocks))
}

// =================================================================================================
// Phase 4: Keyed Callee Cache Instrumentation (`Group`, `SheetRow`, `Line`)
// =================================================================================================

fn apply_keyed_callee_cache(
    candidate: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    plan: &KeyedCalleeCachePlan,
) -> Option<()> {
    let origin = plan
        .nested
        .as_ref()
        .and_then(|np| {
            candidate.blocks[np.list_call_block]
                .op(np.list_call_oi)
                .map(|o| o.origin)
        })
        .or_else(|| {
            candidate.blocks[RBlockId(0)]
                .plain_ops
                .first()
                .map(|o| o.origin)
        })
        .unwrap_or(OriginId(0));

    // Compute RPO ranks on the original CFG before any splits so Form 2 regions apply cleanly in
    // reverse RPO order.
    let orig_doms = Dominators::of(candidate);
    let mut orig_rpo_rank: IndexVec<RBlockId, usize> =
        IndexVec::from_elem(usize::MAX, candidate.blocks.len());
    for (rank, &b_id) in orig_doms.rpo.iter().enumerate() {
        orig_rpo_rank[b_id] = rank;
    }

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

    // 2. If `plan.nested` is present, wrap `list_call` FIRST (all `sub_scopes` strictly precede
    //    `list_call`, so their block IDs and op indices remain completely unchanged!).
    if let Some(ref np) = plan.nested {
        apply_nested_list_inner(
            candidate,
            interns,
            heap,
            ids,
            np,
            kc_cell,
            slot_box,
            has_no_box,
            entry_prefix_len,
            origin,
        )?;
    }

    // 3. Apply Form 2 (`SeseRegion`) sub-scopes in DESCENDING `rpo_rank[entry_bb]` order,
    //    tracking `block_remap` (`exit_bb -> post_exit_bb`), `op_remap` (kept `entry_bb` ops),
    //    and `val_subst` for any Form 1 scopes that follow.
    let mut form2_indices: Vec<usize> = plan
        .sub_scopes
        .iter()
        .enumerate()
        .filter_map(|(i, s)| matches!(s.kind, KeyedSubScopeKind::SeseRegion { .. }).then_some(i))
        .collect();
    form2_indices.sort_by_key(|&i| match &plan.sub_scopes[i].kind {
        KeyedSubScopeKind::SeseRegion { entry_bb, .. } => {
            std::cmp::Reverse(orig_rpo_rank[*entry_bb])
        }
        KeyedSubScopeKind::StraightLine { .. } => unreachable!(),
    });

    let mut block_remap: BTreeMap<RBlockId, RBlockId> = BTreeMap::new();
    let mut op_remap: BTreeMap<(RBlockId, usize), usize> = BTreeMap::new();
    let mut val_subst: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let resolve_block = |mut b: RBlockId, remap: &BTreeMap<RBlockId, RBlockId>| -> RBlockId {
        while let Some(&nxt) = remap.get(&b) {
            b = nxt;
        }
        b
    };

    for idx in form2_indices {
        let scope = &plan.sub_scopes[idx];
        let KeyedSubScopeKind::SeseRegion {
            entry_bb,
            ref entry_keep_ops,
            exit_bb,
            ref region_blocks,
            out_is_exit_param,
        } = scope.kind
        else {
            continue;
        };
        let prefix_len = if entry_bb == RBlockId(0) {
            entry_prefix_len
        } else {
            0
        };
        let eff_exit = resolve_block(exit_bb, &block_remap);
        let (post_exit_bb, new_out_opt) = apply_callee_form2_sese(
            candidate,
            interns,
            heap,
            ids,
            scope,
            entry_bb,
            prefix_len,
            entry_keep_ops,
            eff_exit,
            region_blocks,
            out_is_exit_param,
            slot_box,
            has_no_box,
            &val_subst,
            &mut op_remap,
            origin,
        )?;
        block_remap.insert(eff_exit, post_exit_bb);
        if let Some((old_v, new_v)) = new_out_opt {
            val_subst.insert(old_v, new_v);
        }
    }

    // 4. Apply Form 1 (`StraightLine`) sub-scopes.
    let form1_indices: Vec<usize> = plan
        .sub_scopes
        .iter()
        .enumerate()
        .filter_map(|(i, s)| matches!(s.kind, KeyedSubScopeKind::StraightLine { .. }).then_some(i))
        .collect();
    if !form1_indices.is_empty() {
        apply_callee_form1_batch(
            candidate,
            interns,
            heap,
            ids,
            &plan.sub_scopes,
            &form1_indices,
            slot_box,
            has_no_box,
            entry_prefix_len,
            &block_remap,
            &op_remap,
            &val_subst,
        )?;
    }

    Some(())
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "emits persistent generation-stamped inner Map push/pop/sweep and Vec<Element> + Element retention"
)]
fn apply_nested_list_inner(
    candidate: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    plan: &NestedListPlan,
    kc_cell: ValueId,
    slot_box: ValueId,
    has_no_box: ValueId,
    entry_prefix_len: usize,
    origin: OriginId,
) -> Option<()> {
    let ret_ty = candidate.sig.result;
    let lc_bb = plan.list_call_block;
    let lc_oi = if lc_bb == RBlockId(0) {
        plan.list_call_oi + entry_prefix_len
    } else {
        plan.list_call_oi
    };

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
    let cold_bb = push_empty_block(candidate);
    let ready_bb = push_empty_block(candidate);
    let state_ready_param = candidate.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    candidate.blocks[ready_bb].params.push(state_ready_param);

    let run_bb = push_empty_block(candidate);
    let run_state_param = candidate.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    let run_gen_param = candidate.push_value(ids.f64_ty, Carrier::Baseline, origin);
    candidate.blocks[run_bb].params.push(run_state_param);
    candidate.blocks[run_bb].params.push(run_gen_param);

    let u_nostate = emit_undefined(candidate, lc_bb, ids, origin);
    let z_nogen = emit_const_f64(candidate, lc_bb, ids, 0.0, origin);
    candidate.blocks[lc_bb].term = RTerm::Switch {
        scrut: has_no_box,
        scrut_ty: ids.base.bool_ty,
        cases: vec![crate::jir::repr::SwitchCase {
            value: 1,
            target: BlockTarget {
                block: run_bb,
                args: vec![u_nostate, z_nogen],
            },
        }],
        default: BlockTarget::bare(push_bb),
    };

    // Cold/warm init of persistent `state = [new Map(), 0, 0]` stored in `slot_box[0]`.
    let raw_state = emit_slot_get(candidate, push_bb, ids, slot_box, 0, origin);
    let no_state = emit_is_undefined(candidate, push_bb, ids, raw_state, origin);
    candidate.blocks[push_bb].term = RTerm::Switch {
        scrut: no_state,
        scrut_ty: ids.base.bool_ty,
        cases: vec![crate::jir::repr::SwitchCase {
            value: 1,
            target: BlockTarget::bare(cold_bb),
        }],
        default: BlockTarget {
            block: ready_bb,
            args: vec![raw_state],
        },
    };

    let fresh_map = emit_map_new(candidate, cold_bb, ids, origin);
    let z0 = emit_const_f64(candidate, cold_bb, ids, 0.0, origin);
    let fresh_state = emit_arr_lit(candidate, cold_bb, ids, vec![fresh_map, z0, z0], origin);
    emit_slot_set(candidate, cold_bb, ids, slot_box, 0, fresh_state, origin);
    candidate.blocks[cold_bb].term = RTerm::Goto(BlockTarget {
        block: ready_bb,
        args: vec![fresh_state],
    });

    let prev_gen_raw = emit_slot_get(candidate, ready_bb, ids, state_ready_param, 1, origin);
    let prev_gen_f64 = emit_read_typed(candidate, ready_bb, ids, prev_gen_raw, ids.f64_ty, origin);
    let next_gen = emit_f64_inc(candidate, ready_bb, ids, prev_gen_f64, origin);
    emit_slot_set(
        candidate,
        ready_bb,
        ids,
        state_ready_param,
        1,
        next_gen,
        origin,
    );
    let z_touched = emit_const_f64(candidate, ready_bb, ids, 0.0, origin);
    emit_slot_set(
        candidate,
        ready_bb,
        ids,
        state_ready_param,
        2,
        z_touched,
        origin,
    );
    emit_slot_set(
        candidate,
        ready_bb,
        ids,
        kc_cell,
        0,
        state_ready_param,
        origin,
    );
    candidate.blocks[ready_bb].term = RTerm::Goto(BlockTarget {
        block: run_bb,
        args: vec![state_ready_param, next_gen],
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

    // Restore `$kc[0] = saved_kc0`, sweep stale entries (O(1) size check), then compare `Vec`.
    emit_slot_set(candidate, post_lc_bb, ids, kc_cell, 0, saved_kc0, origin);
    let sweep_bb = push_empty_block(candidate);
    let check_bb = push_empty_block(candidate);
    let cont_bb = push_empty_block(candidate);
    emit_branch_bool(candidate, post_lc_bb, ids, has_no_box, cont_bb, sweep_bb);
    emit_sweep_stale_map_entries(
        candidate,
        ids,
        sweep_bb,
        run_state_param,
        run_gen_param,
        check_bb,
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

    let cached_ret = emit_read_typed(candidate, fast_ret_bb, ids, prev_el_raw, ret_ty, origin);
    candidate.blocks[fast_ret_bb].term = RTerm::Return(Some(cached_ret));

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

    candidate.blocks[cont_bb].plain_ops = after_ops;
    candidate.blocks[cont_bb].term = orig_term;

    // Intercept every reachable `Return(Some(rv))` (excluding `fast_ret_bb`) to store
    // `slot_box[2] = rv` when `!has_no_box`.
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

fn subst_dep(dep: &KeyedDep, subst: &BTreeMap<ValueId, ValueId>) -> KeyedDep {
    let map_v = |v: ValueId| subst.get(&v).copied().unwrap_or(v);
    match *dep {
        KeyedDep::Val(v, ty) => KeyedDep::Val(map_v(v), ty),
        KeyedDep::CellLoad(c, ty) => KeyedDep::CellLoad(c, ty),
        KeyedDep::RefDeref(v, ty) => KeyedDep::RefDeref(map_v(v), ty),
        KeyedDep::ClosureUpvar {
            base,
            field,
            field_ty,
            deref_ty,
        } => KeyedDep::ClosureUpvar {
            base: map_v(base),
            field,
            field_ty,
            deref_ty,
        },
        KeyedDep::DiamondArmTag(i) => KeyedDep::DiamondArmTag(i),
        KeyedDep::GuardedCond(i) => KeyedDep::GuardedCond(i),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "emits Form 2 SESE region cache check/bypass/store using per-key slot_box without cloning blocks"
)]
fn apply_callee_form2_sese(
    candidate: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    scope: &KeyedSubScope,
    entry_bb: RBlockId,
    prefix_len: usize,
    entry_keep_ops: &BTreeSet<usize>,
    exit_bb: RBlockId,
    _region_blocks: &BTreeSet<RBlockId>,
    out_is_exit_param: bool,
    slot_box: ValueId,
    has_no_box: ValueId,
    val_subst: &BTreeMap<ValueId, ValueId>,
    op_remap: &mut BTreeMap<(RBlockId, usize), usize>,
    origin: OriginId,
) -> Option<(RBlockId, Option<(ValueId, ValueId)>)> {
    let types = &interns.types;

    // Partition `entry_bb.plain_ops`: keep entry prefix + `entry_keep_ops` before the cache check,
    // move remaining ops + `entry_bb.term` into `region_entry_bb`.
    let orig_entry_ops = std::mem::take(&mut candidate.blocks[entry_bb].plain_ops);
    let mut kept_entry_ops = Vec::with_capacity(prefix_len + entry_keep_ops.len());
    let mut region_entry_ops = Vec::with_capacity(orig_entry_ops.len());
    for (i, op) in orig_entry_ops.into_iter().enumerate() {
        if i < prefix_len {
            kept_entry_ops.push(op);
        } else {
            let orig_oi = i - prefix_len;
            if entry_keep_ops.contains(&orig_oi) {
                op_remap.insert((entry_bb, orig_oi), kept_entry_ops.len());
                kept_entry_ops.push(op);
            } else {
                region_entry_ops.push(op);
            }
        }
    }
    let entry_orig_term =
        std::mem::replace(&mut candidate.blocks[entry_bb].term, RTerm::Unreachable);
    candidate.blocks[entry_bb].plain_ops = kept_entry_ops;

    let region_entry_bb = push_empty_block(candidate);
    candidate.blocks[region_entry_bb].plain_ops = region_entry_ops;
    candidate.blocks[region_entry_bb].term = entry_orig_term;

    // Move `exit_bb`'s original ops & term into `post_exit_bb`.
    let exit_orig_ops = std::mem::take(&mut candidate.blocks[exit_bb].plain_ops);
    let exit_orig_term = std::mem::replace(&mut candidate.blocks[exit_bb].term, RTerm::Unreachable);
    let post_exit_bb = push_empty_block(candidate);
    candidate.blocks[post_exit_bb].plain_ops = exit_orig_ops;
    candidate.blocks[post_exit_bb].term = exit_orig_term;

    let (miss_out_val, new_out_opt) = if out_is_exit_param {
        let orig_param = candidate.blocks[exit_bb].params.pop()?;
        let miss_p = candidate.push_value(scope.out_ty, Carrier::Baseline, origin);
        candidate.blocks[exit_bb].params.push(miss_p);
        candidate.blocks[post_exit_bb].params.push(orig_param);
        (miss_p, None)
    } else {
        let join_out = candidate.push_value(scope.out_ty, Carrier::Baseline, origin);
        candidate.blocks[post_exit_bb].params.push(join_out);
        let eff_out = val_subst
            .get(&scope.out_val)
            .copied()
            .unwrap_or(scope.out_val);
        (eff_out, Some((eff_out, join_out)))
    };

    // Materialize deps in `entry_bb`.
    let mut mat_deps: Vec<(ValueId, TypeId)> = Vec::with_capacity(scope.deps.len());
    for dep in &scope.deps {
        let eff_dep = subst_dep(dep, val_subst);
        mat_deps.push(materialize_keyed_dep(
            candidate,
            interns,
            heap,
            ids,
            entry_bb,
            &eff_dep,
            &[],
            &[],
            origin,
        )?);
    }

    let out_slot = scope.base_slot + mat_deps.len() as u32;
    let chk_out_bb = push_empty_block(candidate);
    let hit_bb = push_empty_block(candidate);
    let miss_prep_bb = push_empty_block(candidate);
    emit_branch_bool(
        candidate,
        entry_bb,
        ids,
        has_no_box,
        miss_prep_bb,
        chk_out_bb,
    );

    // Check `slot_box[out_slot] !== undefined` and every dep `slot_box[base_slot + j]`.
    let cached_out_raw = emit_slot_get(candidate, chk_out_bb, ids, slot_box, out_slot, origin);
    let out_undef = emit_is_undefined(candidate, chk_out_bb, ids, cached_out_raw, origin);
    let first_cmp_bb = if mat_deps.is_empty() {
        hit_bb
    } else {
        push_empty_block(candidate)
    };
    emit_branch_bool(
        candidate,
        chk_out_bb,
        ids,
        out_undef,
        miss_prep_bb,
        first_cmp_bb,
    );

    if !mat_deps.is_empty() {
        let mut chk_bb = first_cmp_bb;
        for (j, &(dv, dty)) in mat_deps.iter().enumerate() {
            let next_ok = if j + 1 < mat_deps.len() {
                push_empty_block(candidate)
            } else {
                hit_bb
            };
            let prev_d_raw = emit_slot_get(
                candidate,
                chk_bb,
                ids,
                slot_box,
                scope.base_slot + j as u32,
                origin,
            );
            if is_direct_strict_eq_slot_ty(types, dty) {
                let eq = emit_strict_eq(candidate, chk_bb, ids, prev_d_raw, dv, origin);
                emit_branch_bool(candidate, chk_bb, ids, eq, next_ok, miss_prep_bb);
            } else {
                let prev_d = emit_raw_from_js(candidate, chk_bb, ids, prev_d_raw, dty, origin);
                if !emit_structural_eq(
                    candidate,
                    interns,
                    heap,
                    ids,
                    chk_bb,
                    dty,
                    prev_d,
                    dv,
                    next_ok,
                    miss_prep_bb,
                    origin,
                ) {
                    return None;
                }
            }
            chk_bb = next_ok;
        }
    }

    // `hit_bb`: unpack cached result and jump directly to `post_exit_bb` bypassing `R`!
    let cached_out = if scope.use_raw_js {
        emit_raw_from_js(candidate, hit_bb, ids, cached_out_raw, scope.out_ty, origin)
    } else {
        emit_read_typed(candidate, hit_bb, ids, cached_out_raw, scope.out_ty, origin)
    };
    candidate.blocks[hit_bb].term = RTerm::Goto(BlockTarget {
        block: post_exit_bb,
        args: vec![cached_out],
    });

    // `miss_prep_bb`: snapshot deps BEFORE entering `region_entry_bb` (Move-safe!).
    let mut saved_deps: Vec<ValueId> = Vec::with_capacity(mat_deps.len());
    for &(dv, dty) in &mat_deps {
        let sv = if is_direct_strict_eq_slot_ty(types, dty) {
            let c = candidate.push_value(dty, Carrier::Baseline, origin);
            candidate.blocks[miss_prep_bb].plain_ops.push(Op {
                result: Some(c),
                origin,
                kind: OpKind::Copy(dv),
            });
            c
        } else {
            emit_raw_to_js(candidate, miss_prep_bb, ids, dv, origin)
        };
        saved_deps.push(sv);
    }
    candidate.blocks[miss_prep_bb].term = RTerm::Goto(BlockTarget::bare(region_entry_bb));

    // `exit_bb` (miss completion, dominated by `miss_prep_bb` -> `region_entry_bb`): store deps &
    // `fresh_out` when `!has_no_box`, then jump to `post_exit_bb(fresh_out)`.
    let store_bb = push_empty_block(candidate);
    let done_miss_bb = push_empty_block(candidate);
    emit_branch_bool(candidate, exit_bb, ids, has_no_box, done_miss_bb, store_bb);

    for (j, &sd) in saved_deps.iter().enumerate() {
        emit_slot_set(
            candidate,
            store_bb,
            ids,
            slot_box,
            scope.base_slot + j as u32,
            sd,
            origin,
        );
    }
    let packed_out = if scope.use_raw_js {
        emit_raw_to_js(candidate, store_bb, ids, miss_out_val, origin)
    } else {
        let c = candidate.push_value(scope.out_ty, Carrier::Baseline, origin);
        candidate.blocks[store_bb].plain_ops.push(Op {
            result: Some(c),
            origin,
            kind: OpKind::Copy(miss_out_val),
        });
        c
    };
    emit_slot_set(
        candidate, store_bb, ids, slot_box, out_slot, packed_out, origin,
    );
    candidate.blocks[store_bb].term = RTerm::Goto(BlockTarget::bare(done_miss_bb));
    candidate.blocks[done_miss_bb].term = RTerm::Goto(BlockTarget {
        block: post_exit_bb,
        args: vec![miss_out_val],
    });

    // When `!out_is_exit_param`, rewrite all uses of `old_out` in blocks dominated by
    // `post_exit_bb` to `join_out`.
    if let Some((old_v, new_v)) = new_out_opt {
        let doms = Dominators::of(candidate);
        for (bi, blk) in candidate.blocks.iter_enumerated_mut() {
            if !doms.is_reachable(bi) || !doms.dominates(post_exit_bb, bi) {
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

    Some((post_exit_bb, new_out_opt))
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "extracts and emits Form 1 straight-line derived scopes backed by per-key slot_box"
)]
fn apply_callee_form1_batch(
    candidate: &mut Func,
    interns: &Interns,
    heap: &HeapPlan,
    ids: &SynthIds,
    all_scopes: &[KeyedSubScope],
    form1_indices: &[usize],
    slot_box: ValueId,
    has_no_box: ValueId,
    entry_prefix_len: usize,
    block_remap: &BTreeMap<RBlockId, RBlockId>,
    op_remap: &BTreeMap<(RBlockId, usize), usize>,
    val_subst: &BTreeMap<ValueId, ValueId>,
) -> Option<()> {
    let types = &interns.types;
    let resolve_loc = |(b, o): (RBlockId, usize)| -> (RBlockId, usize) {
        let mut cur = b;
        while let Some(&nxt) = block_remap.get(&cur) {
            cur = nxt;
        }
        let adj_o = if let Some(&mapped) = op_remap.get(&(b, o)) {
            mapped
        } else if b == RBlockId(0) && cur == RBlockId(0) {
            o + entry_prefix_len
        } else {
            o
        };
        (cur, adj_o)
    };

    let orig_plain_len: IndexVec<RBlockId, usize> =
        candidate.blocks.iter().map(|b| b.plain_ops.len()).collect();
    let mut removed_by_block: BTreeMap<RBlockId, BTreeSet<usize>> = BTreeMap::new();
    let mut anchor_by_block: BTreeMap<RBlockId, Vec<(usize, usize)>> = BTreeMap::new();

    for &s_idx in form1_indices {
        let KeyedSubScopeKind::StraightLine {
            anchor_block,
            anchor_oi,
            ref slice_ops,
            ref noop_drops_to_erase,
            ..
        } = all_scopes[s_idx].kind
        else {
            continue;
        };
        let (ab, aoi) = resolve_loc((anchor_block, anchor_oi));
        for &loc in slice_ops {
            let (sb, so) = resolve_loc(loc);
            removed_by_block.entry(sb).or_default().insert(so);
        }
        for &loc in noop_drops_to_erase {
            let (db, do_) = resolve_loc(loc);
            removed_by_block.entry(db).or_default().insert(do_);
        }
        anchor_by_block.entry(ab).or_default().push((aoi, s_idx));
    }
    for list in anchor_by_block.values_mut() {
        list.sort_by_key(|&(aoi, _)| aoi);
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

    let mut global_val_subst: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut protected_miss_blocks: BTreeSet<RBlockId> = BTreeSet::new();

    for (orig_bb, anchors) in anchor_by_block {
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
        let last_s_idx = anchors.last()?.1;
        for &(anchor_oi, s_idx) in &anchors {
            let scope = &all_scopes[s_idx];
            let KeyedSubScopeKind::StraightLine {
                anchor_is_invoke,
                ref slice_ops,
                ..
            } = scope.kind
            else {
                continue;
            };
            while kept_cursor < kept_with_orig_oi.len()
                && kept_with_orig_oi[kept_cursor].0 < anchor_oi
            {
                candidate.blocks[cur_bb]
                    .plain_ops
                    .push(kept_with_orig_oi[kept_cursor].1.clone());
                kept_cursor += 1;
            }

            let mut memo_ops: Vec<ExtractedOp> = Vec::with_capacity(slice_ops.len());
            for &loc in slice_ops {
                memo_ops.push(extracted.remove(&resolve_loc(loc))?);
            }
            let origin = memo_ops.last().map_or(OriginId(0), ExtractedOp::origin);
            let join_goto = if anchor_is_invoke && s_idx == last_s_idx {
                match &orig_term {
                    RTerm::Goto(t) => Some(t.clone()),
                    _ => return None,
                }
            } else {
                None
            };

            // Emit Form 1 `slot_box` check/hit/miss/store CFG.
            let mut mat_deps: Vec<(ValueId, TypeId)> = Vec::with_capacity(scope.deps.len());
            for dep in &scope.deps {
                let eff_dep = subst_dep(dep, val_subst);
                mat_deps.push(materialize_keyed_dep(
                    candidate,
                    interns,
                    heap,
                    ids,
                    cur_bb,
                    &eff_dep,
                    &[],
                    &[],
                    origin,
                )?);
            }
            let out_slot = scope.base_slot + mat_deps.len() as u32;
            let chk_out_bb = push_empty_block(candidate);
            let hit_bb = push_empty_block(candidate);
            let miss_bb = push_empty_block(candidate);
            let join_bb = push_empty_block(candidate);
            let join_param = candidate.push_value(scope.out_ty, Carrier::Baseline, origin);
            candidate.blocks[join_bb].params.push(join_param);
            if let Some(target) = join_goto {
                candidate.blocks[join_bb].term = RTerm::Goto(target);
            }

            emit_branch_bool(candidate, cur_bb, ids, has_no_box, miss_bb, chk_out_bb);

            let cached_out_raw =
                emit_slot_get(candidate, chk_out_bb, ids, slot_box, out_slot, origin);
            let out_undef = emit_is_undefined(candidate, chk_out_bb, ids, cached_out_raw, origin);
            let first_cmp_bb = if mat_deps.is_empty() {
                hit_bb
            } else {
                push_empty_block(candidate)
            };
            emit_branch_bool(candidate, chk_out_bb, ids, out_undef, miss_bb, first_cmp_bb);

            if !mat_deps.is_empty() {
                let mut chk_bb = first_cmp_bb;
                for (j, &(dv, dty)) in mat_deps.iter().enumerate() {
                    let next_ok = if j + 1 < mat_deps.len() {
                        push_empty_block(candidate)
                    } else {
                        hit_bb
                    };
                    let prev_d_raw = emit_slot_get(
                        candidate,
                        chk_bb,
                        ids,
                        slot_box,
                        scope.base_slot + j as u32,
                        origin,
                    );
                    if is_direct_strict_eq_slot_ty(types, dty) {
                        let eq = emit_strict_eq(candidate, chk_bb, ids, prev_d_raw, dv, origin);
                        emit_branch_bool(candidate, chk_bb, ids, eq, next_ok, miss_bb);
                    } else {
                        let prev_d =
                            emit_raw_from_js(candidate, chk_bb, ids, prev_d_raw, dty, origin);
                        if !emit_structural_eq(
                            candidate, interns, heap, ids, chk_bb, dty, prev_d, dv, next_ok,
                            miss_bb, origin,
                        ) {
                            return None;
                        }
                    }
                    chk_bb = next_ok;
                }
            }

            let cached_out = if scope.use_raw_js {
                emit_raw_from_js(candidate, hit_bb, ids, cached_out_raw, scope.out_ty, origin)
            } else {
                emit_read_typed(candidate, hit_bb, ids, cached_out_raw, scope.out_ty, origin)
            };
            candidate.blocks[hit_bb].term = RTerm::Goto(BlockTarget {
                block: join_bb,
                args: vec![cached_out],
            });

            protected_miss_blocks.insert(miss_bb);
            let mut saved_deps: Vec<ValueId> = Vec::with_capacity(mat_deps.len());
            for &(dv, dty) in &mat_deps {
                let sv = if is_direct_strict_eq_slot_ty(types, dty) {
                    let c = candidate.push_value(dty, Carrier::Baseline, origin);
                    candidate.blocks[miss_bb].plain_ops.push(Op {
                        result: Some(c),
                        origin,
                        kind: OpKind::Copy(dv),
                    });
                    c
                } else {
                    emit_raw_to_js(candidate, miss_bb, ids, dv, origin)
                };
                saved_deps.push(sv);
            }

            let mut cur_run = miss_bb;
            for item in memo_ops {
                match item {
                    ExtractedOp::Plain(op) => candidate.blocks[cur_run].plain_ops.push(op),
                    ExtractedOp::Invoke { op, unwind } => {
                        let next_bb = push_empty_block(candidate);
                        protected_miss_blocks.insert(next_bb);
                        candidate.blocks[cur_run].term = RTerm::Invoke {
                            op,
                            normal: BlockTarget::bare(next_bb),
                            unwind,
                        };
                        cur_run = next_bb;
                    }
                }
            }

            let eff_out = val_subst
                .get(&scope.out_val)
                .copied()
                .unwrap_or(scope.out_val);
            let fresh_out = candidate.push_value(scope.out_ty, Carrier::Baseline, origin);
            candidate.blocks[cur_run].plain_ops.push(Op {
                result: Some(fresh_out),
                origin,
                kind: OpKind::Copy(eff_out),
            });

            let write_bb = push_empty_block(candidate);
            let skip_write_bb = push_empty_block(candidate);
            protected_miss_blocks.extend([write_bb, skip_write_bb]);
            emit_branch_bool(candidate, cur_run, ids, has_no_box, skip_write_bb, write_bb);
            candidate.blocks[skip_write_bb].term = RTerm::Goto(BlockTarget {
                block: join_bb,
                args: vec![fresh_out],
            });
            for (j, &sd) in saved_deps.iter().enumerate() {
                emit_slot_set(
                    candidate,
                    write_bb,
                    ids,
                    slot_box,
                    scope.base_slot + j as u32,
                    sd,
                    origin,
                );
            }
            let packed_out = if scope.use_raw_js {
                emit_raw_to_js(candidate, write_bb, ids, fresh_out, origin)
            } else {
                let c = candidate.push_value(scope.out_ty, Carrier::Baseline, origin);
                candidate.blocks[write_bb].plain_ops.push(Op {
                    result: Some(c),
                    origin,
                    kind: OpKind::Copy(fresh_out),
                });
                c
            };
            emit_slot_set(
                candidate, write_bb, ids, slot_box, out_slot, packed_out, origin,
            );
            candidate.blocks[write_bb].term = RTerm::Goto(BlockTarget {
                block: join_bb,
                args: vec![fresh_out],
            });

            global_val_subst.insert(eff_out, join_param);
            cur_bb = join_bb;
        }

        while kept_cursor < kept_with_orig_oi.len() {
            candidate.blocks[cur_bb]
                .plain_ops
                .push(kept_with_orig_oi[kept_cursor].1.clone());
            kept_cursor += 1;
        }
        let last_was_invoke = matches!(
            all_scopes[last_s_idx].kind,
            KeyedSubScopeKind::StraightLine {
                anchor_is_invoke: true,
                ..
            }
        );
        if !last_was_invoke {
            candidate.blocks[cur_bb].term = orig_term;
        }
    }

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

            let (kc_cell, saved_frame, state_val, gen_val, call_bb) =
                emit_push_keyed_frame(candidate, ids, bi, cache_arr, sentinel, map_slot, origin);

            let after_bb = push_empty_block(candidate);
            let cont_bb = push_empty_block(candidate);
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
            emit_sweep_stale_map_entries(
                candidate, ids, after_bb, state_val, gen_val, cont_bb, origin,
            );
            candidate.blocks[cont_bb].plain_ops.extend(after_ops);
            candidate.blocks[cont_bb].term = orig_term;
        }
    }

    // 2. Wrap `InlineLoop` sites: insert a dedicated preheader block pushing `$kc[0]` on all
    //    outside edges into `header`, and restore/sweep (plus optional output-array retention) on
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

        let outside_preds: Vec<RBlockId> = cfg
            .reachable_preds(header)
            .filter(|p| !loop_blocks.contains(p))
            .collect();
        if outside_preds.is_empty() {
            continue;
        }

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

        let (kc_cell, saved_frame, state_val, gen_val, pre_end_bb) = emit_push_keyed_frame(
            candidate, ids, pre_bb, cache_arr, sentinel, map_slot, origin,
        );
        candidate.blocks[pre_end_bb].term = RTerm::Goto(BlockTarget {
            block: header,
            args: pre_params,
        });

        // Redirect every edge leaving `loop_blocks` to an exit trampoline that restores `$kc[0]`
        // and sweeps stale entries on normal exits (unwind exits restore `$kc[0]` only!).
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

        let normal_exit_blocks: BTreeSet<RBlockId> = exit_targets
            .iter()
            .filter(|&&(_, _, is_u)| !is_u)
            .map(|&(_, tb, _)| tb)
            .collect();
        let can_retain_accum =
            accum.is_some() && out_slot.is_some() && normal_exit_blocks.len() == 1 && {
                let tb = *normal_exit_blocks.iter().next().unwrap();
                cfg.reachable_preds(tb).all(|p| loop_blocks.contains(&p))
            };

        let mut tramp_map: BTreeMap<(RBlockId, bool), RBlockId> = BTreeMap::new();
        for &(lb, tb, is_u) in &exit_targets {
            let tramp = *tramp_map.entry((tb, is_u)).or_insert_with(|| {
                let tr = push_empty_block(candidate);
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
                if is_u {
                    candidate.blocks[tr].term = RTerm::Goto(BlockTarget {
                        block: tb,
                        args: tparams,
                    });
                } else {
                    let done_tr = push_empty_block(candidate);
                    candidate.blocks[done_tr].term = RTerm::Goto(BlockTarget {
                        block: tb,
                        args: tparams,
                    });
                    emit_sweep_stale_map_entries(
                        candidate, ids, tr, state_val, gen_val, done_tr, origin,
                    );
                }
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

/// Lazily initializes persistent `state = [new Map(), 0, 0]` in `cache_arr[map_slot]`, bumps
/// `gen = state[1] + 1; state[1] = gen; state[2] = 0`, pushes `$kc[0] = state`, and returns
/// `(kc_cell, saved_frame, state, gen, ready_bb)`.
fn emit_push_keyed_frame(
    func: &mut Func,
    ids: &SynthIds,
    bb: RBlockId,
    cache_arr: ValueId,
    sentinel: ValueId,
    map_slot: u32,
    origin: OriginId,
) -> (ValueId, ValueId, ValueId, ValueId, RBlockId) {
    let kc_cell = emit_keyed_stack_cell(func, bb, ids, origin);
    let saved_frame = emit_slot_get(func, bb, ids, kc_cell, 0, origin);
    let raw_state = emit_slot_get(func, bb, ids, cache_arr, map_slot, origin);
    let is_sent = emit_strict_eq(func, bb, ids, raw_state, sentinel, origin);

    let cold_bb = push_empty_block(func);
    let ready_bb = push_empty_block(func);
    let state_param = func.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    func.blocks[ready_bb].params.push(state_param);

    func.blocks[bb].term = RTerm::Switch {
        scrut: is_sent,
        scrut_ty: ids.base.bool_ty,
        cases: vec![crate::jir::repr::SwitchCase {
            value: 1,
            target: BlockTarget::bare(cold_bb),
        }],
        default: BlockTarget {
            block: ready_bb,
            args: vec![raw_state],
        },
    };

    // Cold first render: allocate `[new Map(), 0, 0]` once and store in `cache_arr[map_slot]`.
    let fresh_map = emit_map_new(func, cold_bb, ids, origin);
    let z0 = emit_const_f64(func, cold_bb, ids, 0.0, origin);
    let fresh_state = emit_arr_lit(func, cold_bb, ids, vec![fresh_map, z0, z0], origin);
    emit_slot_set(func, cold_bb, ids, cache_arr, map_slot, fresh_state, origin);
    func.blocks[cold_bb].term = RTerm::Goto(BlockTarget {
        block: ready_bb,
        args: vec![fresh_state],
    });

    // Every render: zero-allocation `gen = state[1] + 1; state[1] = gen; state[2] = 0; $kc[0] = state`.
    let prev_gen_raw = emit_slot_get(func, ready_bb, ids, state_param, 1, origin);
    let prev_gen_f64 = emit_read_typed(func, ready_bb, ids, prev_gen_raw, ids.f64_ty, origin);
    let gen = emit_f64_inc(func, ready_bb, ids, prev_gen_f64, origin);
    emit_slot_set(func, ready_bb, ids, state_param, 1, gen, origin);
    let z_touched = emit_const_f64(func, ready_bb, ids, 0.0, origin);
    emit_slot_set(func, ready_bb, ids, state_param, 2, z_touched, origin);
    emit_slot_set(func, ready_bb, ids, kc_cell, 0, state_param, origin);

    (kc_cell, saved_frame, state_param, gen, ready_bb)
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
