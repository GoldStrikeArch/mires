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

mod callee_scopes;
mod discover;
mod plan;
mod rewrite;
mod slice;

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;
use mires_object::jir::hash::Hasher128;
use mires_object::jir::semantic::TypeId;

use crate::analysis::heap::HeapPlan;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{BlockTarget, CellId, Func, Op, PreAbi, RBlockId, ValueId, VerifiedFunc};
use crate::lower::js::host::ItemIndex;
use crate::opt::cfg::Cfg;
use crate::opt::tx::{try_rewrite_func_with_interns, Evidence, TxOutcome};

use super::analysis::ProgramReactFacts;
use super::eq_synth::ensure_synth_interns;
use super::mutable_box::MutableBoxAnalysis;

use callee_scopes::discover_callee_sub_scopes;
use discover::{
    collect_keyed_site_callees, collect_reachable_from_set, detect_nested_inline_loop_plan_post_r1,
    direct_and_boxref_callees, discover_component_list_owners,
    discover_component_list_owners_post_site_rewrite, discover_keyed_wrappers,
    discover_nested_list_components, discover_raw_keyed_sites, find_cache_alloc_in_func,
    op_calls_reaches_keyed, op_direct_or_boxref_callee, peer_keyed_site_callees,
    propagate_callers_of, propagate_reaches_keyed_site, propagate_reaches_keyed_site_stopping_at,
    propagate_slot_box_lens, propagate_strict_callers_of, PeerSiteCalleeCtx,
};
use plan::{plan_keyed_site, SitePlanInputs};
use rewrite::{
    apply_keyed_callee_cache, apply_list_owners_to_component, apply_planned_keyed_sites,
};
use slice::find_innermost_loop_containing;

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
    clear_kc0_on_miss: bool,
    /// Deterministic non-zero 31-bit identifier unique across all instrumented keyed sites in the
    /// program, stored at slot `1` of each `Map` entry so two sites sharing a frame and key
    /// (e.g. `if`/`else` branches, chained iterators, or dual-list loops) never alias each
    /// other's cached element or nested `slot_box`.
    site_id: u32,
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
    ExitParam(usize),
}

enum NestedListKind {
    /// A single non-loop call (`map::fold`, `Vec::from_iter`, etc.) reaching an inner keyed site.
    CalleeCall {
        block: RBlockId,
        op_idx: usize,
        is_invoke: bool,
    },
    /// A single outermost natural loop directly inside the component (`for` in `rsx!`, imperative
    /// `Vec::push`, or an inlined `items.iter().map(...).collect()` loop) containing a keyed site
    /// or calling a helper that reaches a keyed site.
    InlineLoop {
        header: RBlockId,
        loop_blocks: BTreeSet<RBlockId>,
        exit_bb: RBlockId,
    },
}

struct NestedListPlan {
    kind: NestedListKind,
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

struct FuncMutInfo {
    cell_stores: IndexVec<CellId, Vec<(RBlockId, usize, ValueId)>>,
    cell_uses: IndexVec<CellId, Vec<(RBlockId, usize)>>,
    cell_drop_locs: IndexVec<CellId, Vec<(RBlockId, usize, bool)>>,
    cell_mutated_in_place: IndexVec<CellId, bool>,
    cell_mut_locs: IndexVec<CellId, Vec<(RBlockId, usize)>>,
    val_mut_locs: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    val_mut_fields: BTreeMap<ValueId, BTreeSet<u32>>,
    mutable_box: MutableBoxAnalysis,
    cell_has_real_drop: IndexVec<CellId, bool>,
    move_locs: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    param_block: BTreeMap<ValueId, (RBlockId, usize)>,
    incoming: BTreeMap<(RBlockId, usize), Vec<ValueId>>,
}

#[derive(Clone, Copy)]
struct KeyedProgramEnv<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &'a BTreeSet<JsName>,
    items: &'a ItemIndex,
    heap: &'a HeapPlan,
    facts: &'a ProgramReactFacts,
}

/// Runs whole-program SSA keyed-list discovery and per-key `Map` cache lowering, returning both
/// the set of modified functions and per-owner-component keyed list counts.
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
    let state = KeyedPassState {
        table,
        funcs,
        live,
        items,
        heap,
        facts,
        touched: BTreeSet::new(),
        owner_counts: BTreeMap::new(),
    };
    state.run()
}

/// Mutable cross-round tracking state for keyed-site instrumentation and atomic inner-site
/// rollback.
#[derive(Default)]
struct KeyedRoundState {
    instrumented_site_fns: BTreeSet<JsName>,
    committed_outer_with_box: BTreeSet<JsName>,
    /// Pre-Round-1 snapshots for every Round-1 keyed site function not directly reachable from a
    /// top-level `c0` list owner without crossing `cand_nested_names` (both self-instrumented
    /// `InlineLoop` components and separate inner helpers called by `InlineLoop`/`CalleeCall`).
    r1_inner_site_snapshots: BTreeMap<JsName, (VerifiedFunc<PreAbi>, Interns, bool)>,
    /// 3-level `InlineLoop` functions deferred by `strict_calls_cand_nested_after` whose
    /// `InlineLoop` nested frame plan was pruned; they must NOT be instrumented unframed in
    /// Round 2 and must block `$kc[1]` `slot_box` propagation / reachability descent into their
    /// unframed loop bodies.
    blocked_r2_inline_nested: BTreeSet<JsName>,
    /// Allocated 31-bit keyed-site identifiers across the program (guarantees zero hash
    /// collisions across all functions and sites).
    used_site_ids: BTreeSet<u32>,
}

fn allocate_keyed_site_id(fn_name: &JsName, site_ordinal: usize, used: &mut BTreeSet<u32>) -> u32 {
    let mut salt = 0u32;
    loop {
        let mut h = Hasher128::new();
        h.write(b"mires.react.keyed_site_id.v1\0");
        h.write(fn_name.as_str().as_bytes());
        h.write(&[0]);
        h.write(&(site_ordinal as u64).to_le_bytes());
        h.write(&salt.to_le_bytes());
        let bytes = h.finish().to_bytes();
        let raw = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) & 0x7FFF_FFFF;
        let candidate = if raw == 0 { 1 } else { raw };
        if used.insert(candidate) {
            return candidate;
        }
        salt = salt.wrapping_add(1);
    }
}

struct KeyedPassState<'a> {
    table: &'a mut BTreeMap<JsName, LinkItem>,
    funcs: &'a mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &'a BTreeSet<JsName>,
    items: &'a ItemIndex,
    heap: &'a HeapPlan,
    facts: &'a ProgramReactFacts,
    touched: BTreeSet<JsName>,
    owner_counts: BTreeMap<JsName, u32>,
}

impl<'a> KeyedPassState<'a> {
    fn env(&self) -> KeyedProgramEnv<'_> {
        KeyedProgramEnv {
            table: self.table,
            funcs: self.funcs,
            live: self.live,
            items: self.items,
            heap: self.heap,
            facts: self.facts,
        }
    }

    fn run(mut self) -> (BTreeSet<JsName>, BTreeMap<JsName, u32>) {
        // 1. Discover keyed element wrapper functions (`__mires_render_keyed`, `direct_element`, etc.).
        let mut keyed_wrappers = discover_keyed_wrappers(&self.env());

        // 2. Discover candidate functions containing raw keyed sites (excluding wrappers themselves).
        //    Clean dead unreachable unwind blocks & trivial params on non-c0 callees before planning.
        let raw_site_fns = self.discover_raw_site_fns(&keyed_wrappers);
        if raw_site_fns.is_empty() {
            return (self.touched, self.owner_counts);
        }
        self.cleanup_non_c0_fns(&raw_site_fns, None);

        // 3. Propagate `reaches_keyed_site` bottom-up through non-c0 pure callees (direct calls &
        //    `BoxRef` closures).
        let reaches_keyed_site = propagate_reaches_keyed_site(&self.env(), &raw_site_fns);

        // 4A. Discover candidate nested list components (`Group`, `SheetRow`, etc.).
        let cand_nested_plans =
            discover_nested_list_components(&self.env(), &keyed_wrappers, &reaches_keyed_site);
        let calls_cand_nested = self.propagate_nested_callers(cand_nested_plans.keys());

        // 5. Find `c(N)` list owners and collect all active non-c0 keyed site functions (including
        //    peer element-producer callees like `SpecFromIterNested`'s peeled 0th `Iterator::next`).
        let (comp_owner_plans, comp_has_inline_loop) =
            self.collect_comp_owner_plans(&keyed_wrappers, &reaches_keyed_site);
        let active_site_fns = self.collect_active_site_fns(
            &comp_owner_plans,
            &raw_site_fns,
            &PeerSiteCalleeCtx {
                keyed_wrappers: &keyed_wrappers,
                nested_plans: &cand_nested_plans,
                calls_nested: &calls_cand_nested,
                reaches_keyed_site: &reaches_keyed_site,
            },
        );
        let all_site_targets: BTreeSet<JsName> = active_site_fns
            .iter()
            .chain(comp_has_inline_loop.iter())
            .cloned()
            .collect();
        if all_site_targets.is_empty() {
            return (self.touched, self.owner_counts);
        }

        // 4B. Discover eligible outer-keyed-site callees and plan prop-subset derived sub-scopes
        //     (Form 1 straight-line calls and Form 2 pure SESE multi-block / loop regions).
        let reachable_site_callees =
            collect_keyed_site_callees(&self.env(), &keyed_wrappers, &all_site_targets);
        self.cleanup_non_c0_fns(&reachable_site_callees, Some(&raw_site_fns));

        // Re-discover `cand_nested_plans` after callee cleanup so `NestedListPlan` locations are exact.
        let cand_callee_plans = self.build_cand_callee_plans(
            &reachable_site_callees,
            &keyed_wrappers,
            &reaches_keyed_site,
        );
        // Defer strictly outer callers of candidate nested components to Round 2 so Round 1
        // instruments inner sites first — including `InlineLoop` nested components themselves
        // when they do not call another candidate nested component.
        let cand_nested_names: BTreeSet<JsName> = cand_callee_plans
            .iter()
            .filter(|(_, p)| p.nested.is_some())
            .map(|(k, _)| k.clone())
            .collect();
        let cand_inline_nested_names: BTreeSet<JsName> = cand_callee_plans
            .iter()
            .filter(|(_, p)| {
                matches!(
                    p.nested,
                    Some(NestedListPlan {
                        kind: NestedListKind::InlineLoop { .. },
                        ..
                    })
                )
            })
            .map(|(k, _)| k.clone())
            .collect();
        let strict_calls_cand_nested_after =
            propagate_strict_callers_of(&self.env(), &cand_nested_names);

        // Callees with ONLY `sub_scopes` (no `nested` inner list) already have final `slot_box_len`
        // before Round 1, enabling 3-level nesting (`Outer -> Mid(nested) -> Inner -> Leaf(sub_scopes)`).
        let r1_slot_box_len = self.compute_r1_slot_box_lens(&cand_callee_plans);
        for (wname, winfo) in &mut keyed_wrappers {
            if let Some(&len) = r1_slot_box_len.get(wname) {
                winfo.slot_box_len = winfo.slot_box_len.max(len);
            }
        }

        // Snapshot pre-Round-1 IR for every Round-1 site function that is NOT directly reachable
        // from a top-level `c0` list owner without crossing `cand_nested_names` (including both
        // self-instrumented `InlineLoop` components and separate inner helpers like `RenderLeaf`).
        // If no enclosing nested component commits a `$kc[0]` frame push in Step 7, we roll these
        // inner sites back atomically so they never collide on an ambient `$kc[0]` frame or
        // trigger bogus top-level wrapping in Step 8.
        let c0_owners: BTreeSet<JsName> = comp_owner_plans.keys().cloned().collect();
        let mut direct_top_level_sites =
            collect_reachable_from_set(&self.env(), &c0_owners, &cand_nested_names);
        for n in &cand_nested_names {
            direct_top_level_sites.remove(n);
        }
        direct_top_level_sites.extend(comp_has_inline_loop.iter().cloned());

        let mut round_state = KeyedRoundState::default();
        for fname in &all_site_targets {
            if strict_calls_cand_nested_after.contains(fname)
                || direct_top_level_sites.contains(fname)
            {
                continue;
            }
            if let (Some(Ok(vf)), Some(interns)) = (
                self.funcs.get(fname),
                self.table.get(fname).and_then(|it| it.jir.interns()),
            ) {
                round_state.r1_inner_site_snapshots.insert(
                    fname.clone(),
                    (vf.clone(), interns.clone(), self.touched.contains(fname)),
                );
            }
        }

        // 6A. Round 1: Instrument inner/leaf keyed site functions (those NOT strictly calling any
        //     candidate `NestedListPlan`) FIRST so we know which nested list targets succeeded.
        let r1_reaches_sites = propagate_reaches_keyed_site(&self.env(), &all_site_targets);
        let mut attempted_site_fns = BTreeSet::new();
        for fn_name in &all_site_targets {
            if strict_calls_cand_nested_after.contains(fn_name) {
                continue;
            }
            attempted_site_fns.insert(fn_name.clone());
            self.instrument_and_record(
                fn_name,
                &keyed_wrappers,
                &r1_slot_box_len,
                &r1_reaches_sites,
                &mut round_state,
            );
        }

        // Compute `reaches_instrumented` bottom-up from Round 1 sites and PRUNE any candidate
        // `NestedListPlan` whose inner list did NOT reach an instrumented inner site so we never
        // emit empty nested-Map frames! Also refresh post-Round-1 `InlineLoop` block sets.
        let callee_cache_plans = self.prune_and_layout_callee_plans(
            cand_callee_plans,
            &reachable_site_callees,
            &keyed_wrappers,
            &strict_calls_cand_nested_after,
            &mut round_state,
        );

        // Every surviving callee cache plan consumes and clears `$kc[1]` on entry, and blocked
        // 3-level `InlineLoop` functions must not forward `$kc[1]` through their unframed loops.
        // Use this shared barrier for both Round-2 `slot_box_len` propagation and Step-7 active
        // consumer reachability.
        let mut slot_box_stop_set = round_state.blocked_r2_inline_nested.clone();
        slot_box_stop_set.extend(
            callee_cache_plans
                .iter()
                .filter(|(_, p)| p.slot_box_len > 0)
                .map(|(k, _)| k.clone()),
        );

        // Propagate exact `slot_box_len` bottom-up from surviving `callee_cache_plans` to wrappers
        // and intermediate callers before instrumenting outer keyed sites in Round 2.
        let initial_callee_lens: BTreeMap<JsName, u32> = callee_cache_plans
            .iter()
            .filter(|(_, p)| p.slot_box_len > 0)
            .map(|(k, p)| (k.clone(), p.slot_box_len))
            .collect();
        let callee_slot_box_len =
            propagate_slot_box_lens(&self.env(), initial_callee_lens, &slot_box_stop_set);
        for (wname, winfo) in &mut keyed_wrappers {
            winfo.slot_box_len = callee_slot_box_len.get(wname).copied().unwrap_or(0);
        }

        // 6B. Round 2: Instrument remaining (outer) keyed site functions with exact `slot_box_len`,
        //     skipping pruned 3-level `InlineLoop` functions so they never emit unframed `$kc[0]`.
        let mut r2_possible_sites = round_state.instrumented_site_fns.clone();
        for fn_name in &all_site_targets {
            if !attempted_site_fns.contains(fn_name)
                && !round_state.blocked_r2_inline_nested.contains(fn_name)
            {
                r2_possible_sites.insert(fn_name.clone());
            }
        }
        let r2_reaches_sites = propagate_reaches_keyed_site(&self.env(), &r2_possible_sites);
        for fn_name in &all_site_targets {
            if attempted_site_fns.contains(fn_name)
                || round_state.blocked_r2_inline_nested.contains(fn_name)
            {
                continue;
            }
            self.instrument_and_record(
                fn_name,
                &keyed_wrappers,
                &callee_slot_box_len,
                &r2_reaches_sites,
                &mut round_state,
            );
        }

        // 7. Commit nested callee cache plans (`InlineLoop` then `CalleeCall`), atomically roll
        //    back any unframed Round-1 inner site functions, then apply remaining `sub_scopes`.
        self.apply_step7_callee_caches_and_rollbacks(
            callee_cache_plans,
            &cand_nested_names,
            &cand_inline_nested_names,
            &slot_box_stop_set,
            &mut round_state,
        );

        if round_state.instrumented_site_fns.is_empty() {
            return (self.touched, self.owner_counts);
        }

        // Compute `reaches_instrumented` AFTER Step 7 and all rollbacks, stopping at
        // `cand_nested_names` so an unkeyed `c0` loop calling an unapplied nested component that
        // shares a top-level inner helper never wraps that unkeyed loop in a colliding `$kc[0]`
        // frame.
        let reaches_instrumented = propagate_reaches_keyed_site_stopping_at(
            &self.env(),
            &round_state.instrumented_site_fns,
            &cand_nested_names,
        );

        // 8. Wrap list owner sites inside each `c(N)` component, pruned strictly to owners that
        //    actually reach `instrumented_site_fns` (never emit empty `new Map()` frames!).
        self.wrap_component_list_owners(
            comp_owner_plans,
            &comp_has_inline_loop,
            &keyed_wrappers,
            &reaches_instrumented,
        );

        (self.touched, self.owner_counts)
    }

    fn discover_raw_site_fns(
        &self,
        keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
    ) -> BTreeSet<JsName> {
        let work: Vec<(&JsName, &Func, &Interns, bool)> = self
            .live
            .iter()
            .filter_map(|fn_name| {
                if keyed_wrappers.contains_key(fn_name) {
                    return None;
                }
                let is_c0 = self.facts.c0_anchors.contains_key(fn_name);
                if !is_c0 && self.facts.calls_react_hook.contains(fn_name) {
                    return None;
                }
                let (Some(Ok(func)), Some(interns)) = (
                    self.funcs.get(fn_name),
                    self.table.get(fn_name).and_then(|it| it.jir.interns()),
                ) else {
                    return None;
                };
                Some((fn_name, func.as_func(), interns, is_c0))
            })
            .collect();
        let check_one = |&(fn_name, func, interns, is_c0): &(&JsName, &Func, &Interns, bool)| {
            (!discover_raw_keyed_sites(func, interns, keyed_wrappers, is_c0).is_empty())
                .then(|| fn_name.clone())
        };
        if work.len() >= 16 && crate::par::num_threads() > 1 {
            crate::par::map(&work, check_one)
                .into_iter()
                .flatten()
                .collect()
        } else {
            work.iter().filter_map(check_one).collect()
        }
    }

    fn cleanup_non_c0_fns(
        &mut self,
        targets: &BTreeSet<JsName>,
        already_cleaned: Option<&BTreeSet<JsName>>,
    ) {
        for fn_name in targets {
            if already_cleaned.is_some_and(|s| s.contains(fn_name))
                || self.facts.c0_anchors.contains_key(fn_name)
            {
                continue;
            }
            let Some(interns) = self.table.get(fn_name).and_then(|it| it.jir.interns()) else {
                continue;
            };
            let Some(Ok(func_mut)) = self.funcs.get_mut(fn_name) else {
                continue;
            };
            let heap = self.heap;
            let committed_rcfree = &self.facts.committed_rcfree;
            let outcome = try_rewrite_func_with_interns(func_mut, interns, |candidate| {
                let c1 = super::scopes::cleanup_c0_cfg_and_params(candidate);
                let c2 = super::scopes::forward_immutable_aggregate_fields(
                    candidate,
                    interns,
                    heap,
                    committed_rcfree,
                );
                (c1 || c2).then_some((
                    (),
                    Evidence::StructuralOnly(
                        "React keyed-list CFG/param/aggregate cleanup; structural SSA transformation",
                    ),
                ))
            });
            if let TxOutcome::Committed { func: updated, .. } = outcome {
                *func_mut = updated;
                self.touched.insert(fn_name.clone());
            }
        }
    }

    fn propagate_nested_callers<'b>(
        &self,
        seeds: impl Iterator<Item = &'b JsName>,
    ) -> BTreeSet<JsName> {
        let mut callers: BTreeSet<JsName> = seeds.cloned().collect();
        if !callers.is_empty() {
            propagate_callers_of(&self.env(), &mut callers);
        }
        callers
    }

    fn collect_comp_owner_plans(
        &self,
        keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
        reaches_keyed_site: &BTreeSet<JsName>,
    ) -> (BTreeMap<JsName, Vec<ListOwnerSite>>, BTreeSet<JsName>) {
        let mut comp_has_inline_loop = BTreeSet::new();
        let mut comp_owner_plans = BTreeMap::new();
        for comp_name in self.facts.c0_anchors.keys() {
            let (Some(Ok(func)), Some(interns)) = (
                self.funcs.get(comp_name),
                self.table.get(comp_name).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            if find_cache_alloc_in_func(func, interns).is_none() {
                continue;
            }
            let owners = discover_component_list_owners(
                func,
                interns,
                self.items,
                self.heap,
                keyed_wrappers,
                reaches_keyed_site,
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
        (comp_owner_plans, comp_has_inline_loop)
    }

    fn collect_active_site_fns(
        &self,
        comp_owner_plans: &BTreeMap<JsName, Vec<ListOwnerSite>>,
        raw_site_fns: &BTreeSet<JsName>,
        peer_ctx: &PeerSiteCalleeCtx<'_>,
    ) -> BTreeSet<JsName> {
        let mut active_site_fns = BTreeSet::new();
        let mut work: Vec<JsName> = comp_owner_plans.keys().cloned().collect();
        let mut seen: BTreeSet<JsName> = work.iter().cloned().collect();
        for (nested_fn, plan) in peer_ctx.nested_plans {
            let (Some(Ok(func)), Some(interns)) = (
                self.funcs.get(nested_fn),
                self.table.get(nested_fn).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            match &plan.kind {
                NestedListKind::CalleeCall { block, op_idx, .. } => {
                    if let Some(op) = func.blocks[*block].op(*op_idx) {
                        if let Some(cname) =
                            op_direct_or_boxref_callee(op, func, interns, self.items)
                        {
                            if !self.facts.c0_anchors.contains_key(&cname)
                                && seen.insert(cname.clone())
                            {
                                work.push(cname);
                            }
                        }
                    }
                }
                NestedListKind::InlineLoop { loop_blocks, .. } => {
                    if raw_site_fns.contains(nested_fn)
                        && !self.facts.c0_anchors.contains_key(nested_fn)
                        && seen.insert(nested_fn.clone())
                    {
                        work.push(nested_fn.clone());
                    }
                    for &lb in loop_blocks {
                        for op in func.blocks[lb].all_ops() {
                            if let Some(cname) =
                                op_direct_or_boxref_callee(op, func, interns, self.items)
                            {
                                if !self.facts.c0_anchors.contains_key(&cname)
                                    && !peer_ctx.keyed_wrappers.contains_key(&cname)
                                    && peer_ctx.reaches_keyed_site.contains(&cname)
                                    && seen.insert(cname.clone())
                                {
                                    work.push(cname);
                                }
                            }
                        }
                    }
                }
            }
        }
        while let Some(cur) = work.pop() {
            let (Some(Ok(func)), Some(interns)) = (
                self.funcs.get(&cur),
                self.table.get(&cur).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            if raw_site_fns.contains(&cur) && !self.facts.c0_anchors.contains_key(&cur) {
                active_site_fns.insert(cur.clone());
                // Descend into peer element-producer callees (e.g. `SpecFromIterNested`'s peeled
                // 0th `Iterator::next`) while skipping element-building calls and deeper nested
                // loops that would otherwise collide on `$kc[0]`.
                for peer in peer_keyed_site_callees(func, interns, self.items, peer_ctx) {
                    if !self.facts.c0_anchors.contains_key(&peer) && seen.insert(peer.clone()) {
                        work.push(peer);
                    }
                }
                continue;
            }
            for callee in direct_and_boxref_callees(func, interns, self.items) {
                if !self.facts.c0_anchors.contains_key(&callee) && seen.insert(callee.clone()) {
                    work.push(callee);
                }
            }
        }
        active_site_fns
    }

    fn build_cand_callee_plans(
        &self,
        reachable_site_callees: &BTreeSet<JsName>,
        keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
        reaches_keyed_site: &BTreeSet<JsName>,
    ) -> BTreeMap<JsName, KeyedCalleeCachePlan> {
        let env = self.env();
        let cand_nested_plans =
            discover_nested_list_components(&env, keyed_wrappers, reaches_keyed_site);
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
        for cname in reachable_site_callees {
            let nested_ref = cand_callee_plans.get(cname).and_then(|p| p.nested.as_ref());
            let sub_scopes = discover_callee_sub_scopes(&env, cname, nested_ref);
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
        cand_callee_plans
    }

    fn compute_r1_slot_box_lens(
        &self,
        cand_callee_plans: &BTreeMap<JsName, KeyedCalleeCachePlan>,
    ) -> BTreeMap<JsName, u32> {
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
        let cand_nested_names: BTreeSet<JsName> = cand_callee_plans
            .iter()
            .filter(|(_, p)| p.nested.is_some())
            .map(|(fname, _)| fname.clone())
            .collect();
        propagate_slot_box_lens(&self.env(), r1_initial_lens, &cand_nested_names)
    }

    fn rollback_inner_site_fn(
        &mut self,
        fname: &JsName,
        snapshot: (VerifiedFunc<PreAbi>, Interns, bool),
        round_state: &mut KeyedRoundState,
    ) -> bool {
        let (orig_func, orig_interns, was_touched) = snapshot;
        if let Some(slot) = self.funcs.get_mut(fname) {
            *slot = Ok(orig_func);
        }
        if let Some(item) = self.table.get_mut(fname) {
            item.jir.use_interns(orig_interns);
        }
        round_state.committed_outer_with_box.remove(fname);
        if !was_touched {
            self.touched.remove(fname);
        }
        round_state.instrumented_site_fns.remove(fname)
    }

    fn prune_unreachable_inline_nested(
        &mut self,
        callee_cache_plans: &mut BTreeMap<JsName, KeyedCalleeCachePlan>,
        cand_inline_nested_names: &BTreeSet<JsName>,
        slot_box_stop_set: &BTreeSet<JsName>,
        round_state: &mut KeyedRoundState,
    ) -> BTreeSet<JsName> {
        loop {
            let active = collect_reachable_from_set(
                &self.env(),
                &round_state.committed_outer_with_box,
                slot_box_stop_set,
            );
            let stale: Vec<JsName> = round_state
                .r1_inner_site_snapshots
                .keys()
                .filter(|fname| {
                    cand_inline_nested_names.contains(*fname) && !active.contains(*fname)
                })
                .cloned()
                .collect();
            if stale.is_empty() {
                return active;
            }
            for fname in stale {
                if let Some(snap) = round_state.r1_inner_site_snapshots.remove(&fname) {
                    self.rollback_inner_site_fn(&fname, snap, round_state);
                }
                callee_cache_plans.remove(&fname);
            }
        }
    }

    fn prune_and_layout_callee_plans(
        &mut self,
        mut cand_callee_plans: BTreeMap<JsName, KeyedCalleeCachePlan>,
        reachable_site_callees: &BTreeSet<JsName>,
        keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
        strict_calls_cand_nested_after: &BTreeSet<JsName>,
        round_state: &mut KeyedRoundState,
    ) -> BTreeMap<JsName, KeyedCalleeCachePlan> {
        let mut reaches_after_r1 =
            propagate_reaches_keyed_site(&self.env(), &round_state.instrumented_site_fns);

        // First validate & refresh `InlineLoop` nested plans on post-Round-1 IR, rolling back any
        // failed inline-loop instrumentation before propagating `reaches_after_r1` to `CalleeCall`
        // nested plans.
        let inline_names: Vec<JsName> = cand_callee_plans
            .iter()
            .filter(|(_, plan)| {
                matches!(
                    plan.nested,
                    Some(NestedListPlan {
                        kind: NestedListKind::InlineLoop { .. },
                        ..
                    })
                )
            })
            .map(|(fname, _)| fname.clone())
            .collect();
        let mut any_rolled_back = false;
        for fname in inline_names {
            // Fail closed on 3-level `InlineLoop` functions deferred to Round 2: Round 2 would
            // either split their loop blocks (invalidating cached `loop_blocks`) or emit unframed
            // `$kc[0]` lookups inside a loop without a nested frame push. Block them from Round 2
            // and stop `$kc[1]` propagation/descent through their loop body.
            let refreshed = if strict_calls_cand_nested_after.contains(&fname) {
                round_state.blocked_r2_inline_nested.insert(fname.clone());
                None
            } else {
                detect_nested_inline_loop_plan_post_r1(
                    &self.env(),
                    &fname,
                    &round_state.instrumented_site_fns,
                    keyed_wrappers,
                    &reaches_after_r1,
                )
            };
            if let Some(fresh_np) = refreshed {
                if let Some(plan) = cand_callee_plans.get_mut(&fname) {
                    plan.nested = Some(fresh_np);
                    if reachable_site_callees.contains(&fname) {
                        let env = self.env();
                        plan.sub_scopes =
                            discover_callee_sub_scopes(&env, &fname, plan.nested.as_ref());
                    }
                }
            } else {
                if let Some(snap) = round_state.r1_inner_site_snapshots.remove(&fname) {
                    if self.rollback_inner_site_fn(&fname, snap, round_state) {
                        any_rolled_back = true;
                    }
                }
                if let Some(plan) = cand_callee_plans.get_mut(&fname) {
                    plan.nested = None;
                    if reachable_site_callees.contains(&fname) {
                        let env = self.env();
                        plan.sub_scopes = discover_callee_sub_scopes(&env, &fname, None);
                    }
                }
            }
        }
        if any_rolled_back || !round_state.blocked_r2_inline_nested.is_empty() {
            reaches_after_r1 = propagate_reaches_keyed_site_stopping_at(
                &self.env(),
                &round_state.instrumented_site_fns,
                &round_state.blocked_r2_inline_nested,
            );
        }

        let env = self.env();
        let mut callee_cache_plans = BTreeMap::new();
        for (fname, mut plan) in cand_callee_plans {
            if let Some(NestedListPlan {
                kind: NestedListKind::CalleeCall { block, op_idx, .. },
                ..
            }) = plan.nested
            {
                let inner_ok = self
                    .funcs
                    .get(&fname)
                    .and_then(|r| r.as_ref().ok())
                    .zip(self.table.get(&fname).and_then(|it| it.jir.interns()))
                    .and_then(|(func, interns)| {
                        let op = func.blocks[block].op(op_idx)?;
                        Some(op_calls_reaches_keyed(
                            op,
                            func,
                            interns,
                            self.items,
                            keyed_wrappers,
                            &reaches_after_r1,
                        ))
                    })
                    .unwrap_or(false);
                if !inner_ok {
                    plan.nested = None;
                    if reachable_site_callees.contains(&fname) {
                        plan.sub_scopes = discover_callee_sub_scopes(&env, &fname, None);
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
        callee_cache_plans
    }

    fn instrument_and_record(
        &mut self,
        fn_name: &JsName,
        keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
        callee_slot_box_len: &BTreeMap<JsName, u32>,
        reaches_keyed_site: &BTreeSet<JsName>,
        round_state: &mut KeyedRoundState,
    ) {
        if let Some(used_slot_box) = self.instrument_site_fn(
            fn_name,
            keyed_wrappers,
            callee_slot_box_len,
            reaches_keyed_site,
            &mut round_state.used_site_ids,
        ) {
            self.touched.insert(fn_name.clone());
            round_state.instrumented_site_fns.insert(fn_name.clone());
            if used_slot_box {
                round_state.committed_outer_with_box.insert(fn_name.clone());
            }
        }
    }

    fn instrument_site_fn(
        &mut self,
        fn_name: &JsName,
        keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
        callee_slot_box_len: &BTreeMap<JsName, u32>,
        reaches_keyed_site: &BTreeSet<JsName>,
        used_site_ids: &mut BTreeSet<u32>,
    ) -> Option<bool> {
        let is_c0 = self.facts.c0_anchors.contains_key(fn_name);
        let (planned, next_interns) = {
            let env = self.env();
            let orig_interns = env.table.get(fn_name).and_then(|it| it.jir.interns())?;
            let Ok(func) = env.funcs.get(fn_name)? else {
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
                    let nested_inside_outer_site =
                        site_loops.iter().enumerate().any(|(oi, other_loop)| {
                            oi != si
                                && other_loop.as_ref().is_some_and(|ol| {
                                    my_loop.len() < ol.len() && my_loop.is_subset(ol)
                                })
                        });
                    if nested_inside_outer_site {
                        continue;
                    }
                }
                let inputs = SitePlanInputs {
                    keyed_wrappers,
                    callee_slot_box_len,
                    reaches_keyed_site,
                    claimed: &claimed,
                    claimed_sunk_blocks: &claimed_sunk_blocks,
                };
                if let Ok(mut ps) = plan_keyed_site(&env, func, orig_interns, &inputs, site) {
                    ps.site_id = allocate_keyed_site_id(fn_name, planned.len(), used_site_ids);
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
            (planned, orig_interns.clone())
        };

        let used_slot_box = planned.iter().any(|p| p.slot_box_len > 0);
        let mut next_interns = next_interns;
        let ids = ensure_synth_interns(&mut next_interns);
        let Ok(func_mut) = self.funcs.get_mut(fn_name)? else {
            return None;
        };
        let heap = self.heap;
        let rcfree = &self.facts.committed_rcfree;
        let outcome = try_rewrite_func_with_interns(func_mut, &next_interns, |candidate| {
            apply_planned_keyed_sites(candidate, &next_interns, heap, rcfree, &ids, &planned).map(
                |()| {
                (
                    (),
                    Evidence::StructuralOnly(
                        "React keyed site memoization instrumentation; structural SSA transformation",
                    ),
                )
            })
        });
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = self.table.get_mut(fn_name) {
                item.jir.use_interns(next_interns);
            }
            *func_mut = updated;
            Some(used_slot_box)
        } else {
            None
        }
    }

    fn apply_one_callee_cache_plan(
        &mut self,
        fn_name: &JsName,
        plan: &KeyedCalleeCachePlan,
    ) -> bool {
        let Some(orig_interns) = self.table.get(fn_name).and_then(|it| it.jir.interns()) else {
            return false;
        };
        let mut next_interns = orig_interns.clone();
        let ids = ensure_synth_interns(&mut next_interns);
        let Some(Ok(func_mut)) = self.funcs.get_mut(fn_name) else {
            return false;
        };
        let heap = self.heap;
        let rcfree = &self.facts.committed_rcfree;
        let outcome = try_rewrite_func_with_interns(func_mut, &next_interns, |candidate| {
            apply_keyed_callee_cache(candidate, &next_interns, heap, rcfree, &ids, plan).map(|()| {
                (
                    (),
                    Evidence::StructuralOnly(
                        "React keyed callee cache instrumentation; structural SSA transformation",
                    ),
                )
            })
        });
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = self.table.get_mut(fn_name) {
                item.jir.use_interns(next_interns);
            }
            *func_mut = updated;
            self.touched.insert(fn_name.clone());
            true
        } else {
            false
        }
    }

    fn apply_step7_callee_caches_and_rollbacks(
        &mut self,
        mut callee_cache_plans: BTreeMap<JsName, KeyedCalleeCachePlan>,
        cand_nested_names: &BTreeSet<JsName>,
        cand_inline_nested_names: &BTreeSet<JsName>,
        slot_box_stop_set: &BTreeSet<JsName>,
        round_state: &mut KeyedRoundState,
    ) {
        // 7A. Roll back unreachable Round-1 self-instrumented `InlineLoop` callees, then commit
        //     surviving `InlineLoop` nested frame pushes first.
        let mut active_callee_plans = self.prune_unreachable_inline_nested(
            &mut callee_cache_plans,
            cand_inline_nested_names,
            slot_box_stop_set,
            round_state,
        );

        let inline_targets: Vec<JsName> = callee_cache_plans
            .iter()
            .filter(|(fname, plan)| {
                active_callee_plans.contains(*fname)
                    && matches!(
                        plan.nested,
                        Some(NestedListPlan {
                            kind: NestedListKind::InlineLoop { .. },
                            ..
                        })
                    )
            })
            .map(|(fname, _)| fname.clone())
            .collect();
        let mut applied_inline_nested = BTreeSet::new();
        let mut any_inline_step7_declined = false;
        for fn_name in inline_targets {
            let Some(plan) = callee_cache_plans.remove(&fn_name) else {
                continue;
            };
            if self.apply_one_callee_cache_plan(&fn_name, &plan) {
                applied_inline_nested.insert(fn_name);
            } else {
                if let Some(snap) = round_state.r1_inner_site_snapshots.remove(&fn_name) {
                    self.rollback_inner_site_fn(&fn_name, snap, round_state);
                }
                any_inline_step7_declined = true;
            }
        }
        if any_inline_step7_declined {
            active_callee_plans = self.prune_unreachable_inline_nested(
                &mut callee_cache_plans,
                cand_inline_nested_names,
                slot_box_stop_set,
                round_state,
            );
        }

        // 7B. Commit surviving `CalleeCall` nested frame pushes and record which ones succeeded.
        let callee_call_targets: Vec<JsName> = callee_cache_plans
            .iter()
            .filter(|(fname, plan)| {
                active_callee_plans.contains(*fname)
                    && matches!(
                        plan.nested,
                        Some(NestedListPlan {
                            kind: NestedListKind::CalleeCall { .. },
                            ..
                        })
                    )
            })
            .map(|(fname, _)| fname.clone())
            .collect();
        let mut applied_callee_call_nested = BTreeSet::new();
        for fn_name in callee_call_targets {
            let Some(plan) = callee_cache_plans.remove(&fn_name) else {
                continue;
            };
            if self.apply_one_callee_cache_plan(&fn_name, &plan) {
                applied_callee_call_nested.insert(fn_name);
            }
        }

        // 7C. Fail-closed atomic rollback: every snapshotted Round-1 inner site function (whether
        //     a self-instrumented `InlineLoop` or a separate helper like `RenderLeaf`) MUST be
        //     framed by a committed Step-7A/7B nested frame push. Roll back anything unframed
        //     before Step 7D recomputes active `sub_scopes` consumers and Step 8 wraps `c0` owners.
        let all_applied_nested: BTreeSet<JsName> = applied_inline_nested
            .iter()
            .chain(applied_callee_call_nested.iter())
            .cloned()
            .collect();
        let mut live_inner_sites =
            collect_reachable_from_set(&self.env(), &all_applied_nested, cand_nested_names);
        for n in cand_nested_names {
            if !applied_inline_nested.contains(n) {
                live_inner_sites.remove(n);
            }
        }
        live_inner_sites.extend(applied_inline_nested.iter().cloned());

        let unframed_inner: Vec<JsName> = round_state
            .r1_inner_site_snapshots
            .keys()
            .filter(|fname| !live_inner_sites.contains(*fname))
            .cloned()
            .collect();
        for fname in unframed_inner {
            if let Some(snap) = round_state.r1_inner_site_snapshots.remove(&fname) {
                self.rollback_inner_site_fn(&fname, snap, round_state);
            }
            callee_cache_plans.remove(&fname);
        }

        // 7D. Recompute active `sub_scopes`-only consumers after any Step-7C rollbacks and
        //     instrument remaining prop-subset sub-scope callees.
        active_callee_plans = collect_reachable_from_set(
            &self.env(),
            &round_state.committed_outer_with_box,
            slot_box_stop_set,
        );
        self.apply_sub_scope_callee_plans(&callee_cache_plans, &active_callee_plans);
    }

    fn apply_sub_scope_callee_plans(
        &mut self,
        callee_cache_plans: &BTreeMap<JsName, KeyedCalleeCachePlan>,
        active_callee_plans: &BTreeSet<JsName>,
    ) {
        for (fn_name, plan) in callee_cache_plans {
            if plan.nested.is_some() || !active_callee_plans.contains(fn_name) {
                continue;
            }
            if !self.apply_one_callee_cache_plan(fn_name, plan) {
                continue;
            }
        }
    }

    fn wrap_component_list_owners(
        &mut self,
        comp_owner_plans: BTreeMap<JsName, Vec<ListOwnerSite>>,
        comp_has_inline_loop: &BTreeSet<JsName>,
        keyed_wrappers: &BTreeMap<JsName, KeyedWrapperInfo>,
        reaches_instrumented: &BTreeSet<JsName>,
    ) {
        for (comp_name, owners) in comp_owner_plans {
            let Some(orig_interns) = self.table.get(&comp_name).and_then(|it| it.jir.interns())
            else {
                continue;
            };
            let effective_owners = if comp_has_inline_loop.contains(&comp_name) {
                let Some(Ok(cur_func)) = self.funcs.get(&comp_name) else {
                    continue;
                };
                discover_component_list_owners_post_site_rewrite(
                    cur_func,
                    orig_interns,
                    self.items,
                    self.heap,
                    reaches_instrumented,
                )
            } else {
                let Some(Ok(cur_func)) = self.funcs.get(&comp_name) else {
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
                                    self.items,
                                    keyed_wrappers,
                                    reaches_instrumented,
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
            let Some(Ok(func_mut)) = self.funcs.get_mut(&comp_name) else {
                continue;
            };
            let heap = self.heap;
            let rcfree = &self.facts.committed_rcfree;
            let outcome = try_rewrite_func_with_interns(func_mut, &next_interns, |candidate| {
                apply_list_owners_to_component(
                    candidate,
                    &next_interns,
                    heap,
                    rcfree,
                    &ids,
                    &effective_owners,
                )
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
                if let Some(item) = self.table.get_mut(&comp_name) {
                    item.jir.use_interns(next_interns);
                }
                *func_mut = updated;
                self.touched.insert(comp_name.clone());
                self.owner_counts.insert(comp_name, owner_count);
            }
        }
    }
}
