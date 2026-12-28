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
mod mutable_box;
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
use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    Dominators, Func, OpKind, PreAbi, RBlockId, RCallee, RTerm, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{CallSemantic, ConstTree};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};

pub(super) const MAX_INTERPROC_CALLBACK_STATES: usize = 1024;
pub(super) const MAX_CUSTOM_HOOK_DEPS: usize = 8;
pub(super) const MAX_RO_AUDIT_STATES: usize = 512;

#[derive(Clone, Copy, Default)]
struct ReactMemoPresence(u8);

impl ReactMemoPresence {
    const BOX_NEW: u8 = 1 << 0;
    const ANY_HOST_BOX: u8 = 1 << 1;
    const SLOT_SET: u8 = 1 << 2;
    const MEMO_CACHE_ALLOC: u8 = 1 << 3;
    const REACT_HOOK: u8 = 1 << 4;
    const ISLAND_DISPATCH_MARKER: u8 = 1 << 5;
    const NO_MEMO_MARKER: u8 = 1 << 6;
    const CALLBACK: u8 = 1 << 7;
    const ALL: u8 = Self::BOX_NEW
        | Self::ANY_HOST_BOX
        | Self::SLOT_SET
        | Self::MEMO_CACHE_ALLOC
        | Self::REACT_HOOK
        | Self::ISLAND_DISPATCH_MARKER
        | Self::NO_MEMO_MARKER
        | Self::CALLBACK;

    #[inline]
    const fn has(self, flag: u8) -> bool {
        (self.0 & flag) != 0
    }

    #[inline]
    fn set(&mut self, flag: u8) {
        self.0 |= flag;
    }

    #[inline]
    const fn all_found(self) -> bool {
        self.0 == Self::ALL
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
        let check_dispatch =
            !p.has(ReactMemoPresence::ISLAND_DISPATCH_MARKER) && func.params().len() == 3;
        for blk in &func.blocks {
            for op in blk.all_ops() {
                match &op.kind {
                    OpKind::Call { semantic, .. } => {
                        if let Some(intr) = call_host_intrinsic(op, interns) {
                            match intr {
                                HostIntrinsic::BoxNew => {
                                    p.set(
                                        ReactMemoPresence::BOX_NEW
                                            | ReactMemoPresence::ANY_HOST_BOX,
                                    );
                                }
                                HostIntrinsic::BoxVal
                                | HostIntrinsic::BoxRef
                                | HostIntrinsic::BoxMut
                                | HostIntrinsic::BoxTake
                                | HostIntrinsic::BoxDrop
                                | HostIntrinsic::BoxAlive => {
                                    p.set(ReactMemoPresence::ANY_HOST_BOX);
                                }
                                HostIntrinsic::SlotSet => {
                                    p.set(ReactMemoPresence::SLOT_SET);
                                }
                                HostIntrinsic::NoMemo => {
                                    p.set(ReactMemoPresence::NO_MEMO_MARKER);
                                }
                                HostIntrinsic::Callback0
                                | HostIntrinsic::Callback1
                                | HostIntrinsic::Callback2
                                | HostIntrinsic::Callback3
                                | HostIntrinsic::Callback4 => {
                                    p.set(ReactMemoPresence::CALLBACK);
                                }
                                _ => {}
                            }
                        } else if semantic.host_payload().is_some() {
                            if !p.has(ReactMemoPresence::MEMO_CACHE_ALLOC)
                                && is_memo_cache_alloc(op, interns).is_some()
                            {
                                p.set(ReactMemoPresence::MEMO_CACHE_ALLOC);
                            }
                            if !p.has(ReactMemoPresence::REACT_HOOK)
                                && common::is_direct_react_hook_call(op, interns)
                            {
                                p.set(ReactMemoPresence::REACT_HOOK);
                            }
                            if check_dispatch
                                && !p.has(ReactMemoPresence::ISLAND_DISPATCH_MARKER)
                                && callbacks::is_js_arg_prop_get(
                                    op,
                                    interns,
                                    island::DISPATCH_MARKER_PROP,
                                )
                            {
                                p.set(ReactMemoPresence::ISLAND_DISPATCH_MARKER);
                            }
                        }
                    }
                    OpKind::Host { .. }
                        if !p.has(ReactMemoPresence::NO_MEMO_MARKER)
                            && common::is_no_memo_marker_op(func, op, interns) =>
                    {
                        p.set(ReactMemoPresence::NO_MEMO_MARKER);
                    }
                    OpKind::Const(ConstTree::Str(sid)) if check_dispatch => {
                        if interns.str(*sid) == Some(island::DISPATCH_MARKER_PROP) {
                            p.set(ReactMemoPresence::ISLAND_DISPATCH_MARKER);
                        }
                    }
                    OpKind::Const(ConstTree::Reference(inner)) if check_dispatch => {
                        if matches!(
                            inner.as_ref(),
                            ConstTree::Str(sid)
                                if interns.str(*sid) == Some(island::DISPATCH_MARKER_PROP)
                        ) {
                            p.set(ReactMemoPresence::ISLAND_DISPATCH_MARKER);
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

impl ReactMemoPassStats {
    fn has_fn_activity(&self, fn_name: &JsName) -> bool {
        self.memo_scopes_by_fn.contains_key(fn_name)
            || self.keyed_lists_by_fn.contains_key(fn_name)
            || self.callbacks_by_fn.contains_key(fn_name)
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ReactMemoOutcome {
    pub(crate) touched: BTreeSet<JsName>,
    pub(crate) report: Option<ReactArtifactReport>,
}

/// Runs whole-program zero-copy memo `HostBox` clone elision (5.4), custom-hook memoization (5.2),
/// and verified event-only `Callback` stabilization (5.3) over `live` functions. Returns the set
/// of modified function names and optional React optimization report.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "public entry point without committed_rcfree retained for unit tests"
    )
)]
pub(crate) fn run(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
) -> ReactMemoOutcome {
    let empty = BTreeSet::new();
    run_with_rcfree(table, funcs, live, items, heap, &empty)
}

/// Like [`run`], also consulting committed `rcfree` `Rc<T>` / `Arc<T>` types for O(1)
/// pointer-identity dependency checks and no-op drop / deeply-`Freeze` classification.
pub(crate) fn run_with_rcfree(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<mires_object::jir::semantic::TypeId>,
) -> ReactMemoOutcome {
    let presence = scan_presence(table, funcs, live);
    let mut stats = ReactMemoPassStats::default();
    let mut touched = if presence.has(ReactMemoPresence::BOX_NEW)
        && presence.has(ReactMemoPresence::SLOT_SET)
    {
        let (zc_touched, zc_slots) = zero_copy::elide_memo_host_box_clones_with_count_and_rcfree(
            table,
            funcs,
            live,
            items,
            heap,
            committed_rcfree,
        );
        stats.zero_copy_slots = zc_slots;
        zc_touched
    } else {
        BTreeSet::new()
    };
    // Unbox plain Copy-scalar `HostBox<T>` handles BEFORE `analyze_program` / `scopes` so
    // `BoxNew(scalar)` becomes `RawToJs(scalar)` first and cannot be wrapped in a dead `c(N)`
    // `BoxAlloc` memo scope caching a primitive constant.
    if presence.has(ReactMemoPresence::ANY_HOST_BOX) {
        let (unbox_touched, unbox_count) = unbox_scalar::run_with_count(table, funcs, live, items);
        stats.scalar_states_unboxed = unbox_count;
        touched.extend(unbox_touched);
    }
    let mut island_report: Option<ReactArtifactReport> = None;
    let mut vdom_report: Option<ReactArtifactReport> = None;
    if presence.has(
        ReactMemoPresence::MEMO_CACHE_ALLOC
            | ReactMemoPresence::REACT_HOOK
            | ReactMemoPresence::ISLAND_DISPATCH_MARKER
            | ReactMemoPresence::NO_MEMO_MARKER,
    ) {
        let facts = analysis::analyze_program_with_rcfree(
            table,
            funcs,
            live,
            items,
            Some(heap),
            committed_rcfree,
        );
        if presence.has(ReactMemoPresence::REACT_HOOK) {
            let (ch_touched, ch_count) = custom_hooks::memoize_custom_hooks_with_stats(
                table, funcs, live, items, heap, &facts,
            );
            stats.custom_hooks_memoized = ch_count;
            touched.extend(ch_touched);
        }
        if presence.has(ReactMemoPresence::MEMO_CACHE_ALLOC | ReactMemoPresence::REACT_HOOK) {
            let (sc_touched, sc_counts) = scopes::memoize_c0_components_keeping_empty(
                table, funcs, live, items, heap, &facts,
            );
            stats.memo_scopes_by_fn = sc_counts;
            touched.extend(sc_touched);
        }
        if (presence.has(ReactMemoPresence::MEMO_CACHE_ALLOC)
            || !stats.memo_scopes_by_fn.is_empty())
            && presence.has(ReactMemoPresence::BOX_NEW | ReactMemoPresence::CALLBACK)
        {
            let (cb_touched, cb_counts) = callbacks::stabilize_event_only_callbacks_with_counts(
                table,
                funcs,
                live,
                items,
                &facts.element_ctors,
            );
            stats.callbacks_by_fn = cb_counts;
            touched.extend(cb_touched);
        }
        if presence.has(ReactMemoPresence::MEMO_CACHE_ALLOC) {
            let (kl_touched, kl_counts) =
                keyed::memoize_keyed_lists_with_counts(table, funcs, live, items, heap, &facts);
            stats.keyed_lists_by_fn = kl_counts;
            touched.extend(kl_touched);
            touched.extend(scopes::strip_unused_c0_anchors(table, funcs, &facts));
        }
        if presence.has(ReactMemoPresence::NO_MEMO_MARKER) {
            touched.extend(scopes::strip_no_memo_markers(table, funcs, &facts));
        }
        eq_synth::wrap_module_cached_sentinels(table, funcs, &touched);
        if presence.has(ReactMemoPresence::ISLAND_DISPATCH_MARKER) {
            let island_out = island::run_with_report(table, funcs, live, items, &facts, &stats);
            touched.extend(island_out.touched);
            island_report = island_out.report;
        }
        if island_report.is_none() {
            vdom_report = Some(build_vdom_report(table, funcs, live, items, &facts, &stats));
        }
    }

    let report = match island_report {
        Some(mut rep) => {
            rep.scalar_states_unboxed = stats.scalar_states_unboxed;
            Some(rep)
        }
        None => vdom_report.and_then(|mut rep| {
            rep.scalar_states_unboxed = stats.scalar_states_unboxed;
            let any_activity = rep.custom_hooks_memoized > 0
                || rep.callbacks_stabilized > 0
                || rep.zero_copy_slots > 0
                || rep.scalar_states_unboxed > 0
                || !rep.components.is_empty();
            any_activity.then_some(rep)
        }),
    };

    ReactMemoOutcome { touched, report }
}

pub(super) fn sole_returning_direct_callee(func: &Func, interns: &Interns) -> Option<JsName> {
    let doms = Dominators::of(func);
    let du = common::build_defs_and_uses(func);
    let mut param_loc: BTreeMap<ValueId, (RBlockId, usize)> = BTreeMap::new();
    let mut incoming: BTreeMap<(RBlockId, usize), Vec<ValueId>> = BTreeMap::new();
    let mut work: Vec<ValueId> = Vec::new();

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
        match blk.term {
            RTerm::Return(Some(rv)) => work.push(rv),
            RTerm::Return(None) => return None,
            _ => {}
        }
    }
    if work.is_empty() {
        return None;
    }

    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    let mut found_callee: Option<&str> = None;

    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if seen.len() > 64 {
            return None;
        }
        if let Some((bi, oi)) = du.defs[v] {
            let op = func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => work.push(*s),
                OpKind::Aggregate { fields, .. } => {
                    let (fi, _) = common::single_non_zst_field(&interns.types, func.values[v].ty)?;
                    work.push(*fields.get(fi as usize)?);
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if common::single_non_zst_field(&interns.types, func.values[*base].ty)
                    .map(|(f, _)| f)
                    == Some(*field) =>
                {
                    work.push(*base);
                }
                OpKind::CellLoad(cell) => {
                    let mut stores = Vec::new();
                    for (sbi, sblk) in func.blocks.iter_enumerated() {
                        if !doms.is_reachable(sbi) {
                            continue;
                        }
                        for sop in sblk.all_ops() {
                            if let OpKind::CellStore { cell: c, v: sv } = &sop.kind {
                                if c == cell {
                                    stores.push(*sv);
                                }
                            }
                        }
                    }
                    if stores.is_empty() || stores.len() > 4 {
                        return None;
                    }
                    work.extend(stores);
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if args.len() == 1
                        && matches!(
                            call_host_intrinsic(op, interns),
                            Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                        )
                    {
                        work.push(args[0]);
                    } else if let (CallSemantic::Ordinary, RCallee::Direct { link_name, .. }) =
                        (semantic, callee)
                    {
                        let cname = interns.str(*link_name)?;
                        match found_callee {
                            None => found_callee = Some(cname),
                            Some(prev) if prev == cname => {}
                            Some(_) => return None,
                        }
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        } else if let Some(&(pbi, pos)) = param_loc.get(&v) {
            if pbi == RBlockId(0) {
                return None;
            }
            let in_args = incoming.get(&(pbi, pos))?;
            if in_args.is_empty() {
                return None;
            }
            for &a in in_args {
                if a != v {
                    work.push(a);
                }
            }
        } else {
            return None;
        }
    }

    found_callee.map(|s| JsName::new(s.to_owned()))
}

fn fn_has_memo_cache(
    fn_name: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> bool {
    let (Some(Ok(func)), Some(interns)) = (
        funcs.get(fn_name),
        table.get(fn_name).and_then(|it| it.jir.interns()),
    ) else {
        return false;
    };
    common::func_has_memo_cache(func, interns)
}

fn collect_forwarded_body_chain(
    start: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    active_live: &BTreeSet<JsName>,
    facts: &analysis::ProgramReactFacts,
    stats: &ReactMemoPassStats,
    stop_set: &BTreeSet<JsName>,
) -> Vec<JsName> {
    let mut chain = vec![start.clone()];
    if facts.c0_anchors.contains_key(start)
        || fn_has_memo_cache(start, table, funcs)
        || stats.has_fn_activity(start)
    {
        return chain;
    }
    let mut cur = start.clone();
    for _ in 0..4 {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&cur),
            table.get(&cur).and_then(|it| it.jir.interns()),
        ) else {
            break;
        };
        let Some(next) = sole_returning_direct_callee(func, interns) else {
            break;
        };
        if !active_live.contains(&next)
            || stop_set.contains(&next)
            || chain.contains(&next)
            || table.get(&next).is_some_and(|it| it.linkage.is_exported())
        {
            break;
        }
        chain.push(next.clone());
        if facts.c0_anchors.contains_key(&next)
            || fn_has_memo_cache(&next, table, funcs)
            || stats.has_fn_activity(&next)
        {
            break;
        }
        cur = next;
    }
    chain
}

fn sum_component_stats(chain: &[JsName], stats: &ReactMemoPassStats) -> (u32, u32, u32) {
    let mut memo_scopes = 0u32;
    let mut keyed_lists = 0u32;
    let mut callbacks_stabilized = 0u32;
    for f in chain {
        memo_scopes =
            memo_scopes.saturating_add(stats.memo_scopes_by_fn.get(f).copied().unwrap_or(0));
        keyed_lists =
            keyed_lists.saturating_add(stats.keyed_lists_by_fn.get(f).copied().unwrap_or(0));
        callbacks_stabilized =
            callbacks_stabilized.saturating_add(stats.callbacks_by_fn.get(f).copied().unwrap_or(0));
    }
    (memo_scopes, keyed_lists, callbacks_stabilized)
}

fn build_vdom_report(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    facts: &analysis::ProgramReactFacts,
    stats: &ReactMemoPassStats,
) -> ReactArtifactReport {
    let active_live = island::compute_post_inline_live(table, funcs, live, items, facts);
    let reg_sites =
        island::discover_standalone_registered_components(table, funcs, &active_live, items);
    let reg_bodies: BTreeSet<JsName> = reg_sites.iter().map(|(body, _)| body.clone()).collect();

    let mut components: Vec<ReactComponentReport> = Vec::new();
    let mut claimed_fns: BTreeSet<JsName> = BTreeSet::new();

    // 1. Exported React components (`#[component(export)]` / `#[component(export_default)]`).
    for fn_name in &active_live {
        let Some(item) = table.get(fn_name) else {
            continue;
        };
        if item.kind != ItemKind::Fn || !item.linkage.is_exported() {
            continue;
        }
        let (Some(Ok(func)), Some(interns)) = (funcs.get(fn_name), item.jir.interns()) else {
            continue;
        };
        if !common::is_host_handle_like(&interns.types, func.sig.result) {
            continue;
        }
        let dts_ret = item.dts.as_ref().map(|d| d.ret.as_str());
        if let Some(ret) = dts_ret {
            if ret != "React.ReactElement" && ret != "React.ReactNode" {
                continue;
            }
        }
        let chain = collect_forwarded_body_chain(
            fn_name,
            table,
            funcs,
            &active_live,
            facts,
            stats,
            &reg_bodies,
        );
        let is_react_component = dts_ret == Some("React.ReactElement")
            || chain.iter().any(|f| {
                facts.c0_anchors.contains_key(f)
                    || fn_has_memo_cache(f, table, funcs)
                    || stats.has_fn_activity(f)
                    || facts.produces_jsx.contains(f)
            });
        if !is_react_component {
            continue;
        }
        let (memo_scopes, keyed_lists, callbacks_stabilized) = sum_component_stats(&chain, stats);
        claimed_fns.extend(chain);
        components.push(ReactComponentReport {
            name: island::component_display_name(table, fn_name),
            role: ReactComponentRole::ExportedRoot,
            renderer: ReactRenderer::ReactVdom,
            reason: None,
            memo_scopes,
            keyed_lists,
            templates: 0,
            callbacks_stabilized,
            direct_hooks: false,
        });
    }

    // 2. Registered internal child components (e.g. stateful `#[component]` children).
    let empty_stop = BTreeSet::new();
    let mut seen_children: BTreeSet<JsName> = BTreeSet::new();
    for (comp_body, display_name) in reg_sites {
        if !active_live.contains(&comp_body) || !seen_children.insert(comp_body.clone()) {
            continue;
        }
        let chain = collect_forwarded_body_chain(
            &comp_body,
            table,
            funcs,
            &active_live,
            facts,
            stats,
            &empty_stop,
        );
        // Skip registration wrappers that purely forward to an already-claimed exported root body.
        if !stats.has_fn_activity(&comp_body)
            && !facts.c0_anchors.contains_key(&comp_body)
            && !fn_has_memo_cache(&comp_body, table, funcs)
            && chain.iter().skip(1).any(|f| claimed_fns.contains(f))
        {
            claimed_fns.insert(comp_body);
            continue;
        }
        let own_chain: Vec<JsName> = chain
            .into_iter()
            .filter(|f| !claimed_fns.contains(f))
            .collect();
        let (memo_scopes, keyed_lists, callbacks_stabilized) =
            sum_component_stats(&own_chain, stats);
        claimed_fns.extend(own_chain);
        components.push(ReactComponentReport {
            name: display_name.unwrap_or_else(|| island::component_display_name(table, &comp_body)),
            role: ReactComponentRole::InternalChild,
            renderer: ReactRenderer::ReactVdom,
            reason: None,
            memo_scopes,
            keyed_lists,
            templates: 0,
            callbacks_stabilized,
            direct_hooks: false,
        });
    }

    // 3. Remaining live internal components with React pass activity (e.g. direct/unregistered).
    let remaining_fns: BTreeSet<&JsName> = stats
        .memo_scopes_by_fn
        .keys()
        .chain(stats.keyed_lists_by_fn.keys())
        .chain(stats.callbacks_by_fn.keys())
        .filter(|fn_name| active_live.contains(*fn_name) && !claimed_fns.contains(*fn_name))
        .collect();
    for fn_name in remaining_fns {
        components.push(ReactComponentReport {
            name: island::component_display_name(table, fn_name),
            role: ReactComponentRole::InternalChild,
            renderer: ReactRenderer::ReactVdom,
            reason: None,
            memo_scopes: stats.memo_scopes_by_fn.get(fn_name).copied().unwrap_or(0),
            keyed_lists: stats.keyed_lists_by_fn.get(fn_name).copied().unwrap_or(0),
            templates: 0,
            callbacks_stabilized: stats.callbacks_by_fn.get(fn_name).copied().unwrap_or(0),
            direct_hooks: false,
        });
    }

    components.sort_by(|a, b| a.role.cmp(&b.role).then_with(|| a.name.cmp(&b.name)));
    let total_callbacks: u32 = stats
        .callbacks_by_fn
        .iter()
        .filter(|(k, _)| active_live.contains(*k))
        .map(|(_, &v)| v)
        .sum();
    ReactArtifactReport {
        schema: REACT_REPORT_SCHEMA,
        browser_dom_only: false,
        templates_synthesized: 0,
        custom_hooks_memoized: stats.custom_hooks_memoized,
        callbacks_stabilized: total_callbacks,
        zero_copy_slots: stats.zero_copy_slots,
        scalar_states_unboxed: stats.scalar_states_unboxed,
        plugins: Default::default(),
        components,
    }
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
    if !(presence.has(ReactMemoPresence::BOX_NEW) && presence.has(ReactMemoPresence::SLOT_SET)) {
        return BTreeSet::new();
    }
    zero_copy::elide_memo_host_box_clones(table, funcs, live, items, heap)
}
