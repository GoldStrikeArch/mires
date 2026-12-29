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

use crate::analysis::callgraph;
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

pub(crate) use analysis::ProgramReactFacts;
pub(crate) use purity::LocalPurityInfo;
pub(crate) use unbox_scalar::UnboxScalarPhase1Plan;

#[derive(Clone, Debug, Default)]
pub(crate) struct ReactMemoOutcome {
    pub(crate) touched: BTreeSet<JsName>,
    pub(crate) report: Option<ReactArtifactReport>,
    pub(crate) has_island_dispatch: bool,
    pub(crate) report_reg_callers: BTreeSet<JsName>,
    pub(crate) extra_refs_added: BTreeMap<JsName, BTreeSet<JsName>>,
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
    run_with_rcfree_cached(
        table,
        funcs,
        live,
        items,
        heap,
        committed_rcfree,
        None,
        None,
    )
}

type BaseReactEquivCache = (
    mires_object::jir::hash::Hash128,
    Vec<(JsName, Option<mires_object::jir::hash::Hash128>)>,
);

/// Lightweight overlay over `StageFnDigests` tracking per-function mutations made by earlier
/// sub-passes of `react_memo` without cloning the whole-program digest maps.
pub(super) struct ReactDigestState<'a> {
    base: &'a crate::link::thin_lto::stage2::post_o_cache::StageFnDigests,
    overrides: BTreeMap<JsName, crate::link::thin_lto::stage2::post_o_cache::ReactFnDigestOverride>,
    base_react_equiv: Option<BaseReactEquivCache>,
    cached_prog_equiv: Option<mires_object::jir::hash::Hash128>,
}

impl<'a> ReactDigestState<'a> {
    fn new(base: &'a crate::link::thin_lto::stage2::post_o_cache::StageFnDigests) -> Self {
        Self {
            base,
            overrides: BTreeMap::new(),
            base_react_equiv: None,
            cached_prog_equiv: None,
        }
    }

    pub(super) fn raw_of(
        &self,
        name: &JsName,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ) -> Option<mires_object::jir::hash::Hash128> {
        if let Some(ov) = self.overrides.get(name) {
            if let Some(r) = ov.raw {
                return Some(r);
            }
            let item = table.get(name)?;
            let func = funcs.get(name)?.as_ref().ok()?;
            let interns = item.jir.interns()?;
            return crate::link::thin_lto::stage2::post_o_cache::compute_react_fn_override(
                name, item, func, interns,
            )
            .raw;
        }
        self.base.raw_of(name)
    }

    pub(super) fn local_raw_of(&self, name: &JsName) -> Option<mires_object::jir::hash::Hash128> {
        self.overrides
            .get(name)
            .map(|o| o.local_raw)
            .or_else(|| self.base.local_raw_of(name))
    }

    pub(super) fn update_touched_one_local(
        &mut self,
        name: &JsName,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ) {
        self.cached_prog_equiv = None;
        let (Some(item), Some(Ok(func))) = (table.get(name), funcs.get(name)) else {
            self.overrides.remove(name);
            return;
        };
        let Some(interns) = item.jir.interns() else {
            return;
        };
        let ov = crate::link::thin_lto::stage2::post_o_cache::compute_react_fn_override_local(
            name, item, func, interns,
        );
        self.overrides.insert(name.clone(), ov);
    }

    pub(super) fn update_touched_local(
        &mut self,
        touched: &BTreeSet<JsName>,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ) {
        if touched.is_empty() {
            return;
        }
        for name in touched {
            self.update_touched_one_local(name, table, funcs);
        }
    }

    pub(super) fn program_react_equiv(
        &mut self,
        live: &BTreeSet<JsName>,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    ) -> mires_object::jir::hash::Hash128 {
        if let Some(h) = self.cached_prog_equiv {
            return h;
        }
        let (universes_d, base_entries) = self.base_react_equiv.get_or_insert_with(|| {
            self.base
                .compute_base_react_equiv_entries(live, table, funcs, ram_cache)
        });
        let h =
            crate::link::thin_lto::stage2::post_o_cache::hash_react_equiv_entries_with_overrides(
                *universes_d,
                base_entries,
                table,
                funcs,
                ram_cache,
                &self.overrides,
            );
        self.cached_prog_equiv = Some(h);
        h
    }
}

fn hash_live_carrier_policies(
    h: &mut mires_object::jir::hash::Hasher128,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
) {
    use crate::link::thin_lto::stage2::post_o_cache::{hash_carrier_policy, hash_str_lp};
    use mires_jir_ssa::repr::CarrierPolicy;

    for name in live {
        if let Some(Ok(vf)) = funcs.get(name) {
            let policy = vf.carrier_policy();
            if policy != CarrierPolicy::BASELINE {
                hash_str_lp(h, name.as_str());
                hash_carrier_policy(h, policy);
            }
        }
    }
}

pub(crate) fn compute_live_table_meta_digest(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
) -> mires_object::jir::hash::Hash128 {
    use crate::link::thin_lto::stage2::post_o_cache::hash_str_lp;
    use mires_object::item::Linkage;
    use mires_object::jir::hash::Hasher128;

    let mut h = Hasher128::new();
    h.write(b"mires.react.table_meta.v2\0");
    h.write(&(live.len() as u64).to_le_bytes());
    for name in live {
        hash_str_lp(&mut h, name.as_str());
        if let Some(item) = table.get(name) {
            h.write(&[1, item.kind as u8]);
            match &item.linkage {
                Linkage::Internal => h.write(&[0]),
                Linkage::Fixed { name } => {
                    h.write(&[1]);
                    hash_str_lp(&mut h, name.as_str());
                }
                Linkage::Rooted { name } => {
                    h.write(&[2]);
                    hash_str_lp(&mut h, name.as_str());
                }
                Linkage::Exported { name, chunk } => {
                    h.write(&[3]);
                    hash_str_lp(&mut h, name.as_str());
                    if let Some(c) = chunk {
                        h.write(&[1]);
                        hash_str_lp(&mut h, c);
                    } else {
                        h.write(&[0]);
                    }
                }
            }
            hash_str_lp(&mut h, &item.crate_name);
            hash_str_lp(&mut h, &item.debug_path);
            match item.dts.as_ref() {
                Some(d) => {
                    h.write(&[1]);
                    hash_str_lp(&mut h, &d.ret);
                }
                None => h.write(&[0]),
            }
            if item.kind != ItemKind::Fn {
                h.write(&(item.refs.len() as u64).to_le_bytes());
                for r in &item.refs {
                    hash_str_lp(&mut h, r.as_str());
                }
            }
        } else {
            h.write(&[0]);
        }
    }
    h.finish()
}

pub(super) fn extract_linked_interns_arc(item: &LinkItem) -> Option<std::sync::Arc<Interns>> {
    match &item.jir {
        crate::item::LinkJir::Decoded { linked_interns, .. }
        | crate::item::LinkJir::Encoded { linked_interns, .. }
        | crate::item::LinkJir::EvictedFn { linked_interns, .. }
        | crate::item::LinkJir::SummaryOnly { linked_interns, .. } => linked_interns.clone(),
        _ => None,
    }
}

/// Like [`run_with_rcfree`], reusing whole-program React facts snapshots, per-component scope /
/// callback / unbox caches, and per-function purity/host-RO scan caches from `ram_cache`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "whole-program React memo driver threads tables, rcfree set, and multi-stage daemon RAM caches"
)]
pub(crate) fn run_with_rcfree_cached(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<mires_object::jir::semantic::TypeId>,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
) -> ReactMemoOutcome {
    use crate::link::thin_lto::stage2::post_o_cache::{
        hash_item_index, hash_name_set, hash_type_set, CachedReactKeyedResult,
        CachedReactZeroCopyResult,
    };
    use mires_object::jir::hash::{Hash128, Hasher128};
    use std::sync::Arc;

    let presence = scan_presence(table, funcs, live);
    let mut stats = ReactMemoPassStats::default();
    let needs_zero_copy =
        presence.has(ReactMemoPresence::BOX_NEW) && presence.has(ReactMemoPresence::SLOT_SET);
    let needs_analysis = presence.has(
        ReactMemoPresence::MEMO_CACHE_ALLOC
            | ReactMemoPresence::REACT_HOOK
            | ReactMemoPresence::ISLAND_DISPATCH_MARKER
            | ReactMemoPresence::NO_MEMO_MARKER,
    );
    let mut digest_state = digests.map(ReactDigestState::new);
    let shared_env_digests: Option<(Hash128, Hash128, Hash128, Hash128, Hash128)> = (ram_cache
        .is_some()
        && digest_state.is_some()
        && (needs_zero_copy || needs_analysis || presence.has(ReactMemoPresence::ANY_HOST_BOX)))
    .then(|| {
        let mut ih = Hasher128::new();
        hash_item_index(&mut ih, items);
        let items_digest = ih.finish();
        let heap_digest = heap.content_digest();
        let mut rh = Hasher128::new();
        hash_type_set(&mut rh, committed_rcfree);
        let rcfree_digest = rh.finish();
        let mut lh = Hasher128::new();
        hash_name_set(&mut lh, live);
        let live_digest = lh.finish();
        let table_meta_digest = compute_live_table_meta_digest(table, live);
        (
            items_digest,
            heap_digest,
            rcfree_digest,
            live_digest,
            table_meta_digest,
        )
    });

    let mut shared_graph: Option<callgraph::Callgraph> = None;

    let mut touched = if needs_zero_copy {
        let mut zc_hit: Option<Arc<CachedReactZeroCopyResult>> = None;
        let zc_key =
            if let (Some(cache), Some(ds), Some((items_d, heap_d, rcfree_d, live_d, meta_d))) =
                (ram_cache, digest_state.as_mut(), shared_env_digests)
            {
                let prog_eq = ds.program_react_equiv(live, table, funcs, Some(cache));
                let witness_flags = [
                    u8::from(crate::opt::witness::enabled()),
                    u8::from(crate::opt::dynamic_witness::enabled()),
                ];
                let mut kh = Hasher128::new();
                kh.write(b"mires.react.zero_copy.v2\0");
                kh.write(&prog_eq.to_bytes());
                kh.write(&items_d.to_bytes());
                kh.write(&heap_d.to_bytes());
                kh.write(&rcfree_d.to_bytes());
                kh.write(&live_d.to_bytes());
                kh.write(&meta_d.to_bytes());
                kh.write(&witness_flags);
                hash_live_carrier_policies(&mut kh, funcs, live);
                let key = kh.finish();
                if let Some(entry) = cache.get_react_zero_copy(key) {
                    let raw_ok = entry.touched_input_local_raw_hashes.iter().all(|(n, &lh)| {
                        if ds.local_raw_of(n) != Some(lh) {
                            return false;
                        }
                        let Some((_, ins_opt)) = entry.modified_funcs.get(n) else {
                            return false;
                        };
                        let Some(cached_arc) = ins_opt.as_ref() else {
                            return true;
                        };
                        let Some(item) = table.get(n) else {
                            return false;
                        };
                        if matches!(item.jir, crate::item::LinkJir::Decoded { .. })
                            && entry.touched_input_raw_hashes.get(n).copied()
                                != ds.raw_of(n, table, funcs)
                        {
                            return false;
                        }
                        if let Some(origins) = item.jir.origins() {
                            let Some(cur_ins) = item.jir.interns() else {
                                return false;
                            };
                            if mires_object::jir::summary::ThinSummary::compute_origin_full_hash(
                                Some(origins),
                                cached_arc,
                            ) != mires_object::jir::summary::ThinSummary::compute_origin_full_hash(
                                Some(origins),
                                cur_ins,
                            ) {
                                return false;
                            }
                        }
                        true
                    });
                    if raw_ok {
                        zc_hit = Some(entry);
                    }
                }
                Some(key)
            } else {
                None
            };

        if let Some(hit) = zc_hit {
            for (name, (vf, ins_opt)) in &hit.modified_funcs {
                funcs.insert(name.clone(), Ok((**vf).clone()));
                if let (Some(arc), Some(item)) = (ins_opt, table.get_mut(name)) {
                    item.jir.use_shared_interns(Arc::clone(arc));
                }
            }
            stats.zero_copy_slots = hit.slots;
            if let Some(ds) = digest_state.as_mut() {
                ds.update_touched_local(&hit.touched, table, funcs);
            }
            hit.touched.clone()
        } else {
            shared_graph = Some(crate::profile::time("react_memo.callgraph", || {
                let interns_map: BTreeMap<JsName, &Interns> = live
                    .iter()
                    .filter_map(|name| Some((name.clone(), table.get(name)?.jir.interns()?)))
                    .collect();
                callgraph::build(funcs, &interns_map)
            }));
            let (zc_touched, zc_slots) = crate::profile::time("react_memo.zero_copy", || {
                zero_copy::elide_memo_host_box_clones_with_count_rcfree_graph_and_cache(
                    table,
                    funcs,
                    live,
                    items,
                    heap,
                    committed_rcfree,
                    shared_graph.as_ref(),
                    ram_cache,
                    digests,
                )
            });
            stats.zero_copy_slots = zc_slots;
            if let (Some(cache), Some(key), Some(ds)) = (ram_cache, zc_key, digest_state.as_mut()) {
                let input_local_raws: Option<BTreeMap<JsName, Hash128>> = zc_touched
                    .iter()
                    .map(|n| ds.local_raw_of(n).map(|h| (n.clone(), h)))
                    .collect();
                let input_raws: Option<BTreeMap<JsName, Hash128>> = zc_touched
                    .iter()
                    .map(|n| ds.raw_of(n, table, funcs).map(|h| (n.clone(), h)))
                    .collect();
                if let (Some(touched_input_local_raw_hashes), Some(touched_input_raw_hashes)) =
                    (input_local_raws, input_raws)
                {
                    let mut modified_funcs = BTreeMap::new();
                    for name in &zc_touched {
                        if let Some(Ok(vf)) = funcs.get(name) {
                            let ins = table.get(name).and_then(extract_linked_interns_arc);
                            modified_funcs.insert(name.clone(), (Arc::new(vf.clone()), ins));
                        }
                    }
                    cache.insert_react_zero_copy(
                        key,
                        Arc::new(CachedReactZeroCopyResult {
                            modified_funcs,
                            touched: zc_touched.clone(),
                            slots: zc_slots,
                            touched_input_local_raw_hashes,
                            touched_input_raw_hashes,
                        }),
                    );
                }
                ds.update_touched_local(&zc_touched, table, funcs);
            }
            zc_touched
        }
    } else {
        BTreeSet::new()
    };

    // Unbox plain Copy-scalar `HostBox<T>` handles BEFORE `analyze_program` / `scopes` so
    // `BoxNew(scalar)` becomes `RawToJs(scalar)` first and cannot be wrapped in a dead `c(N)`
    // `BoxAlloc` memo scope caching a primitive constant.
    let mut extra_refs_added: BTreeMap<JsName, BTreeSet<JsName>> = BTreeMap::new();
    if presence.has(ReactMemoPresence::ANY_HOST_BOX) {
        let unbox_ctx = if let (Some(cache), Some(ds), Some((items_d, _, _, live_d, _))) =
            (ram_cache, digest_state.as_mut(), shared_env_digests)
        {
            let prog_eq = ds.program_react_equiv(live, table, funcs, Some(cache));
            Some(unbox_scalar::UnboxCacheCtx {
                cache,
                program_react_equiv: prog_eq,
                items_digest: items_d,
                live_digest: live_d,
            })
        } else {
            None
        };
        let (unbox_touched, unbox_count, unbox_extra_refs) =
            crate::profile::time("react_memo.unbox_scalar", || {
                unbox_scalar::run_with_count_cached(
                    table,
                    funcs,
                    live,
                    items,
                    unbox_ctx,
                    digest_state.as_mut(),
                )
            });
        stats.scalar_states_unboxed = unbox_count;
        extra_refs_added = unbox_extra_refs;
        touched.extend(unbox_touched);
    }
    // If `zero_copy` or `unbox_scalar` rewrote any body, direct call edges or SCCs may have
    // changed, so rebuild the callgraph before `analyze_program`.
    if !touched.is_empty() {
        shared_graph = None;
    }
    let mut island_report: Option<ReactArtifactReport> = None;
    let mut vdom_report: Option<ReactArtifactReport> = None;
    let mut report_reg_callers: BTreeSet<JsName> = BTreeSet::new();
    if needs_analysis {
        let facts: Arc<ProgramReactFacts> =
            crate::profile::time("react_memo.analyze_program", || {
                if let (Some(cache), Some(ds), Some((items_d, heap_d, rcfree_d, live_d, meta_d))) =
                    (ram_cache, digest_state.as_mut(), shared_env_digests)
                {
                    let prog_eq = ds.program_react_equiv(live, table, funcs, Some(cache));
                    let mut kh = Hasher128::new();
                    kh.write(b"mires.react.program_facts.v1\0");
                    kh.write(&prog_eq.to_bytes());
                    kh.write(&items_d.to_bytes());
                    kh.write(&heap_d.to_bytes());
                    kh.write(&rcfree_d.to_bytes());
                    kh.write(&live_d.to_bytes());
                    kh.write(&meta_d.to_bytes());
                    let facts_key = kh.finish();
                    if let Some(hit) = cache.get_react_program_facts(facts_key) {
                        return hit;
                    }
                    let computed = Arc::new(analysis::analyze_program_with_rcfree_graph_and_cache(
                        table,
                        funcs,
                        live,
                        items,
                        Some(heap),
                        committed_rcfree,
                        shared_graph,
                        Some(cache),
                        digests,
                        &touched,
                    ));
                    cache.insert_react_program_facts(facts_key, Arc::clone(&computed));
                    computed
                } else {
                    Arc::new(analysis::analyze_program_with_rcfree_graph_and_cache(
                        table,
                        funcs,
                        live,
                        items,
                        Some(heap),
                        committed_rcfree,
                        shared_graph,
                        ram_cache,
                        digests,
                        &touched,
                    ))
                }
            });
        if presence.has(ReactMemoPresence::REACT_HOOK) {
            let (ch_touched, ch_count) = crate::profile::time("react_memo.custom_hooks", || {
                custom_hooks::memoize_custom_hooks_with_stats(
                    table, funcs, live, items, heap, &facts,
                )
            });
            stats.custom_hooks_memoized = ch_count;
            if let Some(ds) = digest_state.as_mut() {
                ds.update_touched_local(&ch_touched, table, funcs);
            }
            touched.extend(ch_touched);
        }
        if presence.has(ReactMemoPresence::MEMO_CACHE_ALLOC | ReactMemoPresence::REACT_HOOK) {
            let (sc_touched, sc_counts) = crate::profile::time("react_memo.scopes", || {
                if let (Some(cache), Some(ds), Some((items_d, heap_d, rcfree_d, live_d, meta_d))) =
                    (ram_cache, digest_state.as_mut(), shared_env_digests)
                {
                    let sc_ctx = scopes::ScopesCacheCtx {
                        cache,
                        digest_state: ds,
                        heap_digest: heap_d,
                        items_digest: items_d,
                        rcfree_digest: rcfree_d,
                        live_digest: live_d,
                        table_meta_digest: meta_d,
                    };
                    scopes::memoize_c0_components_keeping_empty_cached(
                        table,
                        funcs,
                        live,
                        items,
                        heap,
                        &facts,
                        Some(sc_ctx),
                    )
                } else {
                    scopes::memoize_c0_components_keeping_empty_cached(
                        table, funcs, live, items, heap, &facts, None,
                    )
                }
            });
            stats.memo_scopes_by_fn = sc_counts;
            touched.extend(sc_touched);
        }
        if (presence.has(ReactMemoPresence::MEMO_CACHE_ALLOC)
            || !stats.memo_scopes_by_fn.is_empty())
            && presence.has(ReactMemoPresence::BOX_NEW | ReactMemoPresence::CALLBACK)
        {
            let (cb_touched, cb_counts) = crate::profile::time("react_memo.callbacks", || {
                if let (Some(cache), Some(ds), Some((items_d, _, _, live_d, meta_d))) =
                    (ram_cache, digest_state.as_mut(), shared_env_digests)
                {
                    let prog_eq = ds.program_react_equiv(live, table, funcs, Some(cache));
                    let cb_ctx = callbacks::CallbackCacheCtx {
                        cache,
                        digest_state: ds,
                        program_react_equiv: prog_eq,
                        items_digest: items_d,
                        live_digest: live_d,
                        table_meta_digest: meta_d,
                    };
                    callbacks::stabilize_event_only_callbacks_with_counts_cached(
                        table,
                        funcs,
                        live,
                        items,
                        &facts.element_ctors,
                        Some(cb_ctx),
                    )
                } else {
                    callbacks::stabilize_event_only_callbacks_with_counts_cached(
                        table,
                        funcs,
                        live,
                        items,
                        &facts.element_ctors,
                        None,
                    )
                }
            });
            stats.callbacks_by_fn = cb_counts;
            if let Some(ds) = digest_state.as_mut() {
                ds.update_touched_local(&cb_touched, table, funcs);
            }
            touched.extend(cb_touched);
        }
        if presence.has(ReactMemoPresence::MEMO_CACHE_ALLOC) {
            let (kl_touched, kl_counts) = crate::profile::time("react_memo.keyed", || {
                type KeyedHitPayload = (Arc<CachedReactKeyedResult>, Vec<(JsName, Interns)>);
                let mut keyed_hit: Option<KeyedHitPayload> = None;
                let keyed_key = if let (
                    Some(cache),
                    Some(ds),
                    Some((items_d, heap_d, rcfree_d, live_d, meta_d)),
                ) = (ram_cache, digest_state.as_mut(), shared_env_digests)
                {
                    let prog_eq = ds.program_react_equiv(live, table, funcs, Some(cache));
                    let mut kh = Hasher128::new();
                    kh.write(b"mires.react.keyed.v3\0");
                    kh.write(&prog_eq.to_bytes());
                    kh.write(&items_d.to_bytes());
                    kh.write(&heap_d.to_bytes());
                    kh.write(&rcfree_d.to_bytes());
                    kh.write(&live_d.to_bytes());
                    kh.write(&meta_d.to_bytes());
                    hash_live_carrier_policies(&mut kh, funcs, live);
                    let key = kh.finish();
                    if let Some(entry) = cache.get_react_keyed(key) {
                        let raw_ok = entry
                            .touched_input_local_raw_hashes
                            .iter()
                            .all(|(n, &h)| ds.local_raw_of(n) == Some(h));
                        if raw_ok {
                            let rebuilt: Option<Vec<(JsName, Interns)>> = entry
                                .modified_funcs
                                .iter()
                                .map(|(n, &(_, expected_ids))| {
                                    let orig_ins = table.get(n)?.jir.interns()?;
                                    let mut next_ins = orig_ins.clone();
                                    let ids = eq_synth::ensure_synth_interns(&mut next_ins);
                                    (ids.content_digest() == expected_ids)
                                        .then_some((n.clone(), next_ins))
                                })
                                .collect();
                            if let Some(rebuilt_ins) = rebuilt {
                                keyed_hit = Some((entry, rebuilt_ins));
                            }
                        }
                    }
                    Some(key)
                } else {
                    None
                };

                if let Some((hit, rebuilt_ins)) = keyed_hit {
                    for (name, next_ins) in rebuilt_ins {
                        if let Some(item) = table.get_mut(&name) {
                            item.jir.use_interns(next_ins);
                        }
                    }
                    for (name, (vf, _)) in &hit.modified_funcs {
                        funcs.insert(name.clone(), Ok((**vf).clone()));
                    }
                    (hit.touched.clone(), hit.owner_counts.clone())
                } else {
                    let (kt, kc) = keyed::memoize_keyed_lists_with_counts(
                        table, funcs, live, items, heap, &facts,
                    );
                    if let (Some(cache), Some(key), Some(ds)) =
                        (ram_cache, keyed_key, digest_state.as_ref())
                    {
                        let input_raws: Option<BTreeMap<JsName, Hash128>> = kt
                            .iter()
                            .map(|n| ds.local_raw_of(n).map(|h| (n.clone(), h)))
                            .collect();
                        if let Some(touched_input_local_raw_hashes) = input_raws {
                            let mut modified_funcs = BTreeMap::new();
                            let mut all_valid = true;
                            for name in &kt {
                                let (Some(Ok(vf)), Some(ins)) = (
                                    funcs.get(name),
                                    table.get(name).and_then(|it| it.jir.interns()),
                                ) else {
                                    all_valid = false;
                                    break;
                                };
                                let mut probe_ins = ins.clone();
                                let ids_hash =
                                    eq_synth::ensure_synth_interns(&mut probe_ins).content_digest();
                                modified_funcs
                                    .insert(name.clone(), (Arc::new(vf.clone()), ids_hash));
                            }
                            if all_valid {
                                cache.insert_react_keyed(
                                    key,
                                    Arc::new(CachedReactKeyedResult {
                                        modified_funcs,
                                        touched: kt.clone(),
                                        owner_counts: kc.clone(),
                                        touched_input_local_raw_hashes,
                                    }),
                                );
                            }
                        }
                    }
                    (kt, kc)
                }
            });
            stats.keyed_lists_by_fn = kl_counts;
            touched.extend(kl_touched);
            touched.extend(scopes::strip_unused_c0_anchors(table, funcs, &facts));
        }
        if presence.has(ReactMemoPresence::NO_MEMO_MARKER) {
            touched.extend(scopes::strip_no_memo_markers(table, funcs, &facts));
        }
        eq_synth::wrap_module_cached_sentinels(table, funcs, &touched);
        let has_island_dispatch = presence.has(ReactMemoPresence::ISLAND_DISPATCH_MARKER);
        if has_island_dispatch {
            let island_out = crate::profile::time("react_memo.island", || {
                island::run_with_report(table, funcs, live, items, &facts, &stats)
            });
            touched.extend(island_out.touched);
            island_report = island_out.report;
        }
        if island_report.is_none() {
            let (rep, reg_callers) = build_vdom_report(table, funcs, live, items, &facts, &stats);
            vdom_report = Some(rep);
            report_reg_callers = reg_callers;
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

    ReactMemoOutcome {
        touched,
        report,
        has_island_dispatch: presence.has(ReactMemoPresence::ISLAND_DISPATCH_MARKER),
        report_reg_callers,
        extra_refs_added,
    }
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
) -> (ReactArtifactReport, BTreeSet<JsName>) {
    let active_live = island::compute_post_inline_live(table, funcs, live, items, facts);
    let (reg_sites, reg_callers) = island::discover_standalone_registered_components_with_callers(
        table,
        funcs,
        &active_live,
        items,
    );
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
    (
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
        },
        reg_callers,
    )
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
