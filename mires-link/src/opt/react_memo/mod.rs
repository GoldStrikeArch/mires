//! Whole-program React SSA memoization passes (Stage 2, before `plan_abi_phase_b2`):
//!
//! 1. **Zero-copy memo `HostBox` clone elision:** identifies memo cache slots (`c(N)`,
//!    `MemoCache::new_detached`, and private `KeyedCache` inner slot arrays — both inlined and
//!    behind internal `eval_slot`/`decode_cached` helpers) storing deeply-`Freeze`,
//!    no-observable-drop `HostBox<T>` values via pure structural clones, proves interprocedurally
//!    that the slot is exclusive and both miss/hit values are strictly read-only, and rewrites
//!    `BoxNew(clone(val))` -> `RawToJs(val)`, `get_cloned`/`BoxVal`/`BoxRef(clone)` ->
//!    `RawFromJs(raw)`, and `PartialEq` `BoxRef(prev, eq)` -> direct `eq(&RawFromJs(prev))`.
//! 2. **Custom-hook memoization:** discovers unconditional React hook-calling functions bottom-up
//!    on the `Callgraph` SCCs (starting from `module = "react"` `use*` hooks) that do not yet
//!    allocate a `react/compiler-runtime::c(N)` cache, identifies render-memoizable pure calls
//!    (including `HostBox::with_ref` / `mires.host.boxref` closures whose O(1) dep key is the
//!    `HostBox` handle plus captured deps), and wraps them in a `c(N)` cache check/store.
//! 3. **Verified event-only `Callback` stabilization:** identifies `c(N)` cache slots storing a
//!    callable `HostBox` (`Callback::new`), runs a fail-closed interprocedural escape audit
//!    proving the handle never reaches any React hook (`useEffect`, `useMemo`, etc.) or
//!    synchronous render invocation (flowing only into JSX props / JS event-handler callbacks),
//!    and rewrites `BoxNew(val)` to 2-arg `BoxNew(val, $[slot])` (`__rt.box_replace`), preserving
//!    exact JS `===` identity across re-renders while safely running drop glue on the prior closure.

mod analysis;
mod callbacks;
mod common;
mod custom_hooks;
mod eq_synth;
mod island;
mod keyed;
mod purity;
mod read_only;
mod scopes;
#[cfg(test)]
mod tests;
mod unbox_scalar;
mod zero_copy;

use std::collections::{BTreeMap, BTreeSet};

use mires_jsast::artifact::{
    ReactArtifactReport, ReactComponentReport, ReactComponentRole, ReactRenderer,
    REACT_REPORT_SCHEMA,
};
use mires_marker_abi::host::HostIntrinsic;

use crate::analysis::heap::HeapPlan;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{OpKind, PreAbi, VerifiedFunc};
use crate::jir::semantic::ConstTree;
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};

pub(super) const MAX_INTERPROC_CALLBACK_STATES: usize = 1024;
pub(super) const MAX_CUSTOM_HOOK_DEPS: usize = 8;
pub(super) const MAX_RO_AUDIT_STATES: usize = 512;

#[derive(Clone, Copy, Default)]
struct ReactMemoPresence {
    has_box_new: bool,
    has_any_host_box: bool,
    has_slot_set: bool,
    has_memo_cache_alloc: bool,
    has_react_hook: bool,
    has_island_dispatch_marker: bool,
}

impl ReactMemoPresence {
    fn all_found(self) -> bool {
        self.has_box_new
            && self.has_any_host_box
            && self.has_slot_set
            && self.has_memo_cache_alloc
            && self.has_react_hook
            && self.has_island_dispatch_marker
    }
}

fn scan_presence(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
) -> ReactMemoPresence {
    let mut p = ReactMemoPresence::default();
    for fname in live {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(fname),
            table.get(fname).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let check_dispatch = !p.has_island_dispatch_marker && func.params().len() == 3;
        for blk in &func.blocks {
            for op in blk.all_ops() {
                match &op.kind {
                    OpKind::Call { semantic, .. } => {
                        if let Some(intr) = call_host_intrinsic(op, interns) {
                            match intr {
                                HostIntrinsic::BoxNew => {
                                    p.has_box_new = true;
                                    p.has_any_host_box = true;
                                }
                                HostIntrinsic::BoxVal
                                | HostIntrinsic::BoxRef
                                | HostIntrinsic::BoxMut
                                | HostIntrinsic::BoxTake
                                | HostIntrinsic::BoxDrop
                                | HostIntrinsic::BoxAlive => {
                                    p.has_any_host_box = true;
                                }
                                HostIntrinsic::SlotSet => {
                                    p.has_slot_set = true;
                                }
                                _ => {}
                            }
                        } else if semantic.host_payload().is_some() {
                            if !p.has_memo_cache_alloc && is_memo_cache_alloc(op, interns).is_some()
                            {
                                p.has_memo_cache_alloc = true;
                            }
                            if !p.has_react_hook && common::is_direct_react_hook_call(op, interns) {
                                p.has_react_hook = true;
                            }
                            if check_dispatch
                                && !p.has_island_dispatch_marker
                                && callbacks::is_js_arg_prop_get(
                                    op,
                                    interns,
                                    island::DISPATCH_MARKER_PROP,
                                )
                            {
                                p.has_island_dispatch_marker = true;
                            }
                        }
                    }
                    OpKind::Const(ConstTree::Str(sid)) if check_dispatch => {
                        if interns.str(*sid) == Some(island::DISPATCH_MARKER_PROP) {
                            p.has_island_dispatch_marker = true;
                        }
                    }
                    OpKind::Const(ConstTree::Reference(inner)) if check_dispatch => {
                        if matches!(
                            inner.as_ref(),
                            ConstTree::Str(sid)
                                if interns.str(*sid) == Some(island::DISPATCH_MARKER_PROP)
                        ) {
                            p.has_island_dispatch_marker = true;
                        }
                    }
                    _ => {}
                }
            }
            if p.all_found() {
                return p;
            }
        }
    }
    p
}

#[derive(Clone, Debug, Default)]
pub(super) struct ReactMemoPassStats {
    pub(super) zero_copy_slots: u32,
    pub(super) custom_hooks_memoized: u32,
    pub(super) memo_scopes_by_fn: BTreeMap<JsName, u32>,
    pub(super) callbacks_by_fn: BTreeMap<JsName, u32>,
    pub(super) keyed_lists_by_fn: BTreeMap<JsName, u32>,
    pub(super) scalar_states_unboxed: u32,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ReactMemoOutcome {
    pub(crate) touched: BTreeSet<JsName>,
    pub(crate) report: Option<ReactArtifactReport>,
}

/// Runs whole-program zero-copy memo `HostBox` clone elision (5.4), custom-hook memoization (5.2),
/// and verified event-only `Callback` stabilization (5.3) over `live` functions. Returns the set
/// of modified function names and optional React optimization report.
pub(crate) fn run(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
) -> ReactMemoOutcome {
    let presence = scan_presence(table, funcs, live);
    let mut stats = ReactMemoPassStats::default();
    let mut touched = if presence.has_box_new && presence.has_slot_set {
        let (zc_touched, zc_slots) =
            zero_copy::elide_memo_host_box_clones_with_count(table, funcs, live, items, heap);
        stats.zero_copy_slots = zc_slots;
        zc_touched
    } else {
        BTreeSet::new()
    };
    let mut island_report: Option<ReactArtifactReport> = None;
    if presence.has_memo_cache_alloc
        || presence.has_react_hook
        || presence.has_island_dispatch_marker
    {
        let facts = analysis::analyze_program(table, funcs, live, items);
        if presence.has_react_hook {
            let (ch_touched, ch_count) = custom_hooks::memoize_custom_hooks_with_stats(
                table, funcs, live, items, heap, &facts,
            );
            stats.custom_hooks_memoized = ch_count;
            touched.extend(ch_touched);
        }
        if presence.has_memo_cache_alloc {
            let (sc_touched, sc_counts) = scopes::memoize_c0_components_keeping_empty(
                table, funcs, live, items, heap, &facts,
            );
            stats.memo_scopes_by_fn = sc_counts;
            touched.extend(sc_touched);
        }
        if presence.has_memo_cache_alloc && presence.has_box_new {
            let (cb_touched, cb_counts) =
                callbacks::stabilize_event_only_callbacks_with_counts(table, funcs, live, items);
            stats.callbacks_by_fn = cb_counts;
            touched.extend(cb_touched);
        }
        if presence.has_memo_cache_alloc {
            let (kl_touched, kl_counts) =
                keyed::memoize_keyed_lists_with_counts(table, funcs, live, items, heap, &facts);
            stats.keyed_lists_by_fn = kl_counts;
            touched.extend(kl_touched);
            touched.extend(scopes::strip_unused_c0_anchors(table, funcs, &facts));
        }
        if presence.has_island_dispatch_marker {
            let island_out = island::run_with_report(table, funcs, live, items, &facts, &stats);
            touched.extend(island_out.touched);
            island_report = island_out.report;
        }
    }
    if presence.has_any_host_box {
        let (unbox_touched, unbox_count) = unbox_scalar::run_with_count(table, funcs, live, items);
        stats.scalar_states_unboxed = unbox_count;
        touched.extend(unbox_touched);
    }

    let report = match island_report {
        Some(mut rep) => {
            rep.scalar_states_unboxed = stats.scalar_states_unboxed;
            Some(rep)
        }
        None if presence.has_memo_cache_alloc
            || presence.has_react_hook
            || presence.has_island_dispatch_marker =>
        {
            let total_callbacks: u32 = stats.callbacks_by_fn.values().copied().sum();
            let comp_fns: BTreeSet<&JsName> = stats
                .memo_scopes_by_fn
                .keys()
                .chain(stats.keyed_lists_by_fn.keys())
                .chain(stats.callbacks_by_fn.keys())
                .collect();
            let mut components: Vec<ReactComponentReport> = comp_fns
                .into_iter()
                .map(|fn_name| {
                    let (name, role) = if let Some(item) = table.get(fn_name) {
                        if let Some(fixed) = item.linkage.fixed_name_str() {
                            (fixed.to_owned(), ReactComponentRole::ExportedRoot)
                        } else if !item.debug_path.is_empty() {
                            (item.debug_path.clone(), ReactComponentRole::InternalChild)
                        } else {
                            (
                                fn_name.as_str().to_owned(),
                                ReactComponentRole::InternalChild,
                            )
                        }
                    } else {
                        (
                            fn_name.as_str().to_owned(),
                            ReactComponentRole::InternalChild,
                        )
                    };
                    ReactComponentReport {
                        name,
                        role,
                        renderer: ReactRenderer::ReactVdom,
                        reason: None,
                        memo_scopes: stats.memo_scopes_by_fn.get(fn_name).copied().unwrap_or(0),
                        keyed_lists: stats.keyed_lists_by_fn.get(fn_name).copied().unwrap_or(0),
                        templates: 0,
                        callbacks_stabilized: stats
                            .callbacks_by_fn
                            .get(fn_name)
                            .copied()
                            .unwrap_or(0),
                        direct_hooks: false,
                    }
                })
                .collect();
            components.sort_by(|a, b| a.role.cmp(&b.role).then_with(|| a.name.cmp(&b.name)));
            let any_activity = stats.custom_hooks_memoized > 0
                || total_callbacks > 0
                || stats.zero_copy_slots > 0
                || stats.scalar_states_unboxed > 0
                || !components.is_empty();
            any_activity.then_some(ReactArtifactReport {
                schema: REACT_REPORT_SCHEMA,
                browser_dom_only: false,
                templates_synthesized: 0,
                custom_hooks_memoized: stats.custom_hooks_memoized,
                callbacks_stabilized: total_callbacks,
                zero_copy_slots: stats.zero_copy_slots,
                scalar_states_unboxed: stats.scalar_states_unboxed,
                plugins: Default::default(),
                components,
            })
        }
        None => None,
    };

    ReactMemoOutcome { touched, report }
}

/// Runs zero-copy memo `HostBox` clone elision before post-repr `o_group` so shrunk memo helpers
/// can be inlined and dead clones/drop-glues swept during `lane.O.post_repr`.
pub(crate) fn run_pre_post_repr_zero_copy(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
) -> BTreeSet<JsName> {
    let presence = scan_presence(table, funcs, live);
    if !(presence.has_box_new && presence.has_slot_set) {
        return BTreeSet::new();
    }
    zero_copy::elide_memo_host_box_clones(table, funcs, live, items, heap)
}
