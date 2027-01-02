//! Equal slices can point at different bytes. Primitive JS strings lose that
//! distinction, so observing pointer identity or a parent offset can require a fat
//! slice. For cursors derived from the same buffer, subtraction cancels the base.

#![deny(clippy::wildcard_enum_match_arm)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::ControlFlow;

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{Func, OpKind, RCallee, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{Body, CastKind, DropGlue};
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::{AdtKind, RepresentationCandidate, TypeId, TypeKind, TypeTable};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::{
    collect_reachable_items, collect_unsize_vtable_keys, collect_unsize_vtables_with,
    intrinsic_never_uses_fallback, reachable_blocks,
};
use crate::analysis::reach;
use crate::analysis::std_index::{
    adt_short_name, visit_const_fn_names, visit_const_tree_refs, ConstTreeRef, StdCrateIndex,
};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::plan::native_types::NativeBody;
use crate::ptr_key::InternsKey;
use mires_object::jir::hash::Hash128;

mod demand;
mod region;
mod summary;
mod taint;
#[cfg(test)]
mod tests;

pub use region::compute_fat_region;
pub(crate) use region::{compute_fat_region_with_cached_analysis, CachedFatRegionInput};
#[cfg(test)]
pub use region::{compute_fat_region_with_mode, FatRegionConfig};

use demand::{
    check_multi_leaf_string_provenance, detect_func_demands, detect_func_monotone_demands,
    propagate_from_string, DemandHit,
};
use summary::{
    collect_func_summary_deps, compute_all_summaries, ActiveFunc, FuncFacts, FuncSummary,
    SummaryTable,
};
use taint::{collect_summary_obs, propagate_summary_taint};

const MAX_WITNESSES: usize = 4;
const MAX_WITNESS_FUNCS: usize = 256;
const TINY_CALLEE_CLOSURE_LIMIT: usize = 16;

/// Override policy controlled by `MIRES_STR_PROVENANCE=auto|fat|off`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StrProvenanceMode {
    /// Run whole-program demand analysis (default).
    Auto,
    /// Force fat-slice `&str` lowering unconditionally.
    Fat,
    /// Force primitive-string `&str` lowering unconditionally.
    Off,
}

/// Reads `MIRES_STR_PROVENANCE` (`auto`, `fat`, `off`; defaults to `auto`).
pub fn env_mode() -> StrProvenanceMode {
    let Some(raw) = crate::env::read_knob(crate::env::EnvKnob::StrProvenance) else {
        return StrProvenanceMode::Auto;
    };
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("fat") {
        return StrProvenanceMode::Fat;
    }
    match crate::env::parse_env_bool(trimmed) {
        Some(true) => StrProvenanceMode::Fat,
        Some(false) => StrProvenanceMode::Off,
        None => StrProvenanceMode::Auto,
    }
}

fn str_prov_debug_level() -> u8 {
    let Some(raw) = crate::env::read_knob(crate::env::EnvKnob::StrProvDebug) else {
        return 0;
    };
    let trimmed = raw.trim();
    if !crate::env::is_truthy_or_selector(trimmed) {
        0
    } else if trimmed == "2" || trimmed.eq_ignore_ascii_case("verbose") {
        2
    } else {
        1
    }
}

fn str_prov_debug_enabled() -> bool {
    str_prov_debug_level() > 0
}

/// Whole-program `&str` provenance analysis result.
///
/// Encoding the result as a 3-state enum eliminates the impossible `(fat_str: false,
/// string_provenance_observed: true)` and `(fat_str: false, non-empty trigger_funcs)` states.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum StrProvenancePlan {
    /// No reachable non-stdlib function observes `&str` pointer/offset provenance; primitive JS
    /// string lowering stays active.
    #[default]
    Primitive,
    /// Fat-slice `&str` (`{ $b, $o, $l }`) is required, while owned-`String` provenance is
    /// unobserved — so universal native `{ s, cap }` `String` remains sound.
    FatDecoupled {
        /// Non-stdlib functions that directly observe `&str` provenance.
        trigger_funcs: BTreeSet<JsName>,
    },
    /// Fat-slice `&str` is required AND owned-`String` provenance was observed (or forced via
    /// `MIRES_STR_PROVENANCE=fat`), disabling universal native `{ s, cap }` `String`.
    FatObserved {
        /// Non-stdlib functions that directly observe `&str` provenance (empty when forced via
        /// `MIRES_STR_PROVENANCE=fat`).
        trigger_funcs: BTreeSet<JsName>,
    },
}

impl StrProvenancePlan {
    /// Whether `&str` must use fat-slice `{ $b, $o, $l }` representation.
    #[cfg(test)]
    pub fn is_fat(&self) -> bool {
        !matches!(self, Self::Primitive)
    }

    /// Whether pointer provenance on an owned `String` was observed (or forced).
    pub fn string_provenance_observed(&self) -> bool {
        matches!(self, Self::FatObserved { .. })
    }

    /// Returns `(string_provenance_observed, trigger_funcs)` when fat-slice `&str` is active.
    fn fat_details(&self) -> Option<(bool, &BTreeSet<JsName>)> {
        match self {
            Self::Primitive => None,
            Self::FatDecoupled { trigger_funcs } => Some((false, trigger_funcs)),
            Self::FatObserved { trigger_funcs } => Some((true, trigger_funcs)),
        }
    }
}

/// Active payload of a sound region-scoped `&str` partition.
///
/// Only functions in `fat_only` and `$fstr` clones of `shared_clones` (plus `fat_statics` and
/// `fat_vtables` clones) are lowered with `fat_str = true`, while all remaining functions stay on
/// fast byte-string (`fat_str = false`) lowering (`bstr`, `fmt_kernel`, inline `NativeString` /
/// `fast_str_op` ops, whole-program ASCII elision).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ActiveFatStrRegion {
    /// Functions exclusive to `R` (lowered in place with `fat_str = true`).
    pub fat_only: BTreeSet<JsName>,
    /// Functions in `R \ R_up` also called from `!R`: original stays in `!R` (`fat_str = false`),
    /// and a `$fstr` clone is installed into `R` (`fat_str = true`).
    pub shared_clones: BTreeSet<JsName>,
    /// Boundary entries (`!R -> R` in `R_up`) with one direct `&str` parameter at index `param_idx`
    /// that must be converted via `__rt.bstr_bytes` at `!R -> R` call sites.
    pub entry_str_params: BTreeMap<JsName, usize>,
    /// Large shared downward callees (`R -> !R`, outside `R_up`) with one direct `&str` parameter
    /// at index `param_idx` and zero `&str` return: kept in `!R` (`fat_str = false`) and bridged
    /// from `R` through thin `$f2b` adapters (`__rt.bstr_of`) instead of cloning the full body.
    pub exit_str_params: BTreeMap<JsName, usize>,
    /// Live `ItemKind::Static` items referenced exclusively by `R` whose type carries `&str`.
    pub fat_statics: BTreeSet<JsName>,
    /// Live `Body::Vtable` items referenced exclusively by `R` whose methods may need `$fstr`
    /// remapping.
    pub fat_only_vtables: BTreeSet<JsName>,
    /// Live `Body::Vtable` items shared by both `R` and `!R` whose `&str`-carrying methods
    /// require a `$fstr` vtable clone for `R`.
    pub shared_vtables: BTreeSet<JsName>,
}

/// Region-scoped `&str` partitioning result.
///
/// Makes contradictory `(enabled: false, non-empty partition sets)` states unrepresentable.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum FatStrRegion {
    /// Region-scoped partitioning failed closed or was not requested.
    #[default]
    Disabled,
    /// Sound region-scoped partitioning succeeded with at least one function outside `R`.
    Active(Box<ActiveFatStrRegion>),
}

impl FatStrRegion {
    /// Whether sound region-scoped partitioning succeeded.
    #[cfg(test)]
    pub fn is_enabled(&self) -> bool {
        matches!(self, Self::Active(_))
    }

    /// Borrows the active partition payload when enabled.
    #[cfg(test)]
    pub fn active(&self) -> Option<&ActiveFatStrRegion> {
        match self {
            Self::Disabled => None,
            Self::Active(region) => Some(region),
        }
    }
}

/// Computes whether the reachable program requires fat-slice `{ $b, $o, $l }` `&str` provenance.
#[cfg(test)]
#[expect(dead_code, reason = "convenience wrapper for unit tests")]
pub fn analyze_reachable<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
) -> bool {
    analyze_plan(table, funcs, native_bodies, extra_roots).is_fat()
}

/// Same as [`analyze_reachable`] with an explicit [`StrProvenanceMode`] (used by tests).
#[cfg(test)]
pub fn analyze_reachable_with_mode<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
    mode: StrProvenanceMode,
) -> bool {
    analyze_plan_with_mode(table, funcs, native_bodies, extra_roots, mode).is_fat()
}

/// Whole-program `&str` provenance plan paired with minimal sound function-level witness sets
/// proving `fat_str = true` (empty when `Primitive` or forced via env).
pub struct StrProvenanceWithWitnesses {
    pub plan: StrProvenancePlan,
    pub witnesses: Vec<BTreeSet<JsName>>,
}

/// Computes the whole-program `&str` provenance plan (fat-slice demand + `String` provenance
/// observation) over reachable functions.
pub fn analyze_plan<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
) -> StrProvenancePlan {
    analyze_plan_with_mode(table, funcs, native_bodies, extra_roots, env_mode())
}

/// Owned post-O `&str` provenance analysis snapshot so Stage 2's `b1_fat_region_plan` can reuse
/// converged summaries and reachability computed by `b1_post_o_heap` when no functions changed in
/// between, avoiding a redundant whole-program `str_provenance` run.
#[derive(Clone, Debug)]
pub(crate) struct CachedPostOStrProv {
    pub(crate) plan: StrProvenancePlan,
    pub(crate) std_crate_ids: BTreeSet<u64>,
    pub(crate) reachable_items: BTreeSet<JsName>,
    pub(crate) summaries: BTreeMap<JsName, FuncSummary>,
}

/// Computes the whole-program `&str` provenance plan together with an owned [`CachedPostOStrProv`]
/// snapshot for reuse by [`compute_fat_region_with_cached_analysis`].
pub(crate) fn analyze_plan_cached_for_region<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
) -> CachedPostOStrProv {
    let mode = env_mode();
    let (state, _, _) =
        analyze_plan_internal(table, funcs, native_bodies, extra_roots, mode, false, false);
    let mut summaries = BTreeMap::new();
    for (idx, af) in state.active_funcs.iter().enumerate() {
        summaries.insert(af.name.clone(), state.summaries.get_idx(idx).clone());
    }
    CachedPostOStrProv {
        plan: state.plan,
        std_crate_ids: state.std_crate_ids,
        reachable_items: state.reachable_items,
        summaries,
    }
}

/// Exact outgoing reachability signature of one JIR function matching `ByteViewReachPolicy::expand`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct FuncReachSignature {
    pub(crate) direct_refs: Vec<JsName>,
    pub(crate) unsize_queries: Vec<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>)>,
    pub(crate) has_host: bool,
    pub(crate) has_closure_coercion: bool,
    pub(crate) item_refs: Vec<JsName>,
}

/// Compact bitflags for one [`StrProvItemRecord`] entry.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct StrProvItemFlags(u8);

impl StrProvItemFlags {
    const ACTIVE_FN: u8 = 1 << 0;
    const IS_STD: u8 = 1 << 1;
    const DEMAND_TRIGGER: u8 = 1 << 2;
    const DEMAND_OBS_STRING: u8 = 1 << 3;
    const IN_MULTI_LEAF_CONE: u8 = 1 << 4;

    #[inline]
    const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    const fn with(mut self, mask: u8, enabled: bool) -> Self {
        if enabled {
            self.0 |= mask;
        }
        self
    }

    #[inline]
    const fn has(self, mask: u8) -> bool {
        (self.0 & mask) != 0
    }
}

/// Per-item incremental verification record stored inside [`StrProvSnapshot`].
#[derive(Clone, Debug)]
pub(crate) struct StrProvItemRecord {
    pub(crate) flags: StrProvItemFlags,
    pub(crate) summary: FuncSummary,
    pub(crate) summary_callees: Vec<JsName>,
    pub(crate) reach_sig: FuncReachSignature,
    pub(crate) fn_ptrs: Vec<JsName>,
}

impl StrProvItemRecord {
    #[inline]
    pub(crate) const fn is_active_fn(&self) -> bool {
        self.flags.has(StrProvItemFlags::ACTIVE_FN)
    }
}

/// Whole-program daemon-RAM `&str` provenance snapshot for sound incremental Stage 1b verification.
///
/// On small edits (e.g., 1-line leaf changes inside `FatDecoupled` or `Primitive` crates),
/// [`try_verify_incremental_snapshot`] decodes and verifies ONLY the changed functions against
/// this snapshot instead of decoding and analyzing the entire program. Any structural change,
/// cycle, summary change, edge change, or multi-leaf cone hazard fails closed (`None`).
#[derive(Clone, Debug)]
pub(crate) struct StrProvSnapshot {
    pub(crate) plan: StrProvenancePlan,
    pub(crate) std_crate_ids: BTreeSet<u64>,
    pub(crate) s2_item_keys: BTreeMap<JsName, Hash128>,
    pub(crate) reachable_records: BTreeMap<JsName, StrProvItemRecord>,
}

impl StrProvSnapshot {
    /// Approximate heap memory footprint for bounded daemon RAM LRU accounting.
    pub(crate) fn estimated_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Self>()
            .saturating_add(self.s2_item_keys.len().saturating_mul(64))
            .saturating_add(
                self.reachable_records
                    .len()
                    .saturating_mul(std::mem::size_of::<StrProvItemRecord>() + 128),
            );
        for rec in self.reachable_records.values() {
            total = total
                .saturating_add(rec.summary_callees.len().saturating_mul(32))
                .saturating_add(rec.reach_sig.direct_refs.len().saturating_mul(32))
                .saturating_add(rec.reach_sig.item_refs.len().saturating_mul(32))
                .saturating_add(rec.fn_ptrs.len().saturating_mul(32));
        }
        total.max(1)
    }
}

/// Result of [`analyze_plan_with_witnesses_and_snapshot`].
pub(crate) struct StrProvWithSnapshot {
    pub(crate) plan: StrProvenancePlan,
    pub(crate) witnesses: Vec<BTreeSet<JsName>>,
    pub(crate) snapshot: StrProvSnapshot,
}

fn collect_func_reach_sig_and_fn_ptrs(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    reached: &BTreeSet<mires_jir_ssa::repr::RBlockId>,
) -> (FuncReachSignature, Vec<JsName>) {
    let ty_table = &interns.types;
    let mut direct_refs: BTreeSet<&str> = BTreeSet::new();
    let mut unsize_queries: BTreeSet<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>)> =
        BTreeSet::new();
    let mut fn_ptrs: BTreeSet<&str> = BTreeSet::new();
    let mut has_closure_coercion = false;
    let mut has_host = false;

    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee, semantic, ..
                } => {
                    if semantic.is_host() {
                        has_host = true;
                    }
                    match callee {
                        RCallee::Direct { link_name, .. } => {
                            if let Some(s) = interns.str(*link_name) {
                                direct_refs.insert(s);
                            }
                        }
                        RCallee::Foreign { symbol, .. } => {
                            if let Some(s) = interns.str(*symbol) {
                                direct_refs.insert(s);
                            }
                        }
                        RCallee::Indirect { .. }
                        | RCallee::Virtual { .. }
                        | RCallee::Runtime { .. }
                        | RCallee::Nop => {}
                    }
                }
                OpKind::Intrinsic {
                    name,
                    fallback,
                    args,
                    ..
                } => {
                    let intr_name = interns.str(*name);
                    if intr_name == Some("const_eval_select") {
                        if let Some(rt_arg) = args.get(2) {
                            let ty = func.values[*rt_arg].ty;
                            if let Some(TypeKind::FnDef {
                                instance: Some(d), ..
                            }) = value::kind(ty_table, ty_table.peeled(ty))
                            {
                                if let Some(s) = interns.str(d.link_name) {
                                    direct_refs.insert(s);
                                }
                            }
                        }
                    }
                    if !intr_name.is_some_and(intrinsic_never_uses_fallback) {
                        if let Some(d) = fallback {
                            if let Some(s) = interns.str(d.link_name) {
                                if item.refs.contains(s) {
                                    direct_refs.insert(s);
                                }
                            }
                        }
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    if let Some(s) = interns.str(target.link_name) {
                        direct_refs.insert(s);
                    }
                }
                OpKind::Const(c) => {
                    let _ = visit_const_tree_refs(c, &mut |r| {
                        let str_id = match r {
                            ConstTreeRef::Global(target) => target.link_name(),
                            ConstTreeRef::StaticAccess(stat) => Some(stat.link_name),
                            ConstTreeRef::Vtable(vtable) => Some(vtable),
                        };
                        if let Some(s) = str_id.and_then(|id| interns.str(id)) {
                            direct_refs.insert(s);
                        }
                        ControlFlow::<()>::Continue(())
                    });
                    visit_const_fn_names(c, interns, &mut |name| {
                        fn_ptrs.insert(name);
                    });
                }
                OpKind::VtableEq { vtable, .. } => {
                    if let Some(s) = interns.str(*vtable) {
                        direct_refs.insert(s);
                    }
                }
                OpKind::Cast {
                    kind, v, from, to, ..
                } => {
                    if let Some(from_kind) = value::kind(ty_table, ty_table.peeled(*from)) {
                        if let TypeKind::FnDef {
                            instance: Some(d), ..
                        } = from_kind
                        {
                            if let Some(s) = interns.str(d.link_name) {
                                direct_refs.insert(s);
                            }
                        } else if matches!(from_kind, TypeKind::Closure { .. }) {
                            has_closure_coercion = true;
                        }
                    }
                    if *kind == CastKind::PointerCoercion {
                        collect_unsize_vtable_keys(ty_table, *from, *to, &mut unsize_queries);
                        let v_ty = ty_table.peeled(func.values[*v].ty);
                        if let Some(TypeKind::FnDef {
                            instance: Some(d), ..
                        }) = ty_table.get(v_ty).map(|d| &d.kind)
                        {
                            if let Some(name) = interns.str(d.link_name) {
                                fn_ptrs.insert(name);
                            }
                        }
                    }
                }
                OpKind::Host { .. } => {
                    has_host = true;
                }
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Drop {
                    glue: DropGlue::None | DropGlue::Dynamic,
                    ..
                }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_) => {}
            }
        }
    }

    let sig = FuncReachSignature {
        direct_refs: direct_refs
            .into_iter()
            .map(|s| JsName::new(s.to_owned()))
            .collect(),
        unsize_queries: unsize_queries.into_iter().collect(),
        has_host,
        has_closure_coercion,
        item_refs: item.refs.iter().cloned().collect(),
    };
    let fps = fn_ptrs
        .into_iter()
        .map(|s| JsName::new(s.to_owned()))
        .collect();
    (sig, fps)
}

/// Computes the whole-program `&str` provenance plan, minimal witnesses, and a reusable
/// [`StrProvSnapshot`] for sound incremental Stage 1b verification.
pub(crate) fn analyze_plan_with_witnesses_and_snapshot<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
    s2_item_keys: BTreeMap<JsName, Hash128>,
) -> StrProvWithSnapshot {
    let mode = env_mode();
    let (state, trigger_hits, multi_leaf_cone) =
        analyze_plan_internal(table, funcs, native_bodies, extra_roots, mode, false, true);
    let witnesses = if mode == StrProvenanceMode::Auto && !trigger_hits.is_empty() {
        extract_minimal_witnesses(
            table,
            &state.active_funcs,
            &state.summaries,
            &state.std_crate_ids,
            &trigger_hits,
        )
    } else {
        Vec::new()
    };

    let trigger_obs_map: HashMap<usize, bool> = trigger_hits
        .iter()
        .map(|(idx, hits)| (*idx, hits.iter().any(|h| h.may_observe_string)))
        .collect();

    let active_records = crate::par::map(&state.active_funcs, |af| {
        let idx = state
            .summaries
            .idx_of(af.name.as_str())
            .expect("invariant: active func present in summary table");
        let summary = state.summaries.get_idx(idx).clone();
        let (direct_callees, coerced_fns) = collect_func_summary_deps(af);
        let mut summary_callees: BTreeSet<JsName> = BTreeSet::new();
        for s in direct_callees.into_iter().chain(coerced_fns) {
            summary_callees.insert(JsName::new(s.to_owned()));
        }
        let item = table
            .get(af.name)
            .expect("invariant: active func present in table");
        let reached: BTreeSet<mires_jir_ssa::repr::RBlockId> =
            af.facts.flow.reached_blocks().iter().copied().collect();
        let (reach_sig, fn_ptrs) =
            collect_func_reach_sig_and_fn_ptrs(item, af.func, af.interns, &reached);
        let flags = StrProvItemFlags::empty()
            .with(StrProvItemFlags::ACTIVE_FN, true)
            .with(StrProvItemFlags::IS_STD, af.is_std)
            .with(
                StrProvItemFlags::DEMAND_TRIGGER,
                trigger_obs_map.contains_key(&idx),
            )
            .with(
                StrProvItemFlags::DEMAND_OBS_STRING,
                trigger_obs_map.get(&idx).copied().unwrap_or(false),
            )
            .with(
                StrProvItemFlags::IN_MULTI_LEAF_CONE,
                multi_leaf_cone.contains(af.name),
            );
        (
            af.name.clone(),
            StrProvItemRecord {
                flags,
                summary,
                summary_callees: summary_callees.into_iter().collect(),
                reach_sig,
                fn_ptrs,
            },
        )
    });

    let mut reachable_records: BTreeMap<JsName, StrProvItemRecord> = BTreeMap::new();
    for (name, rec) in active_records {
        reachable_records.insert(name, rec);
    }
    for name in &state.reachable_items {
        reachable_records
            .entry(name.clone())
            .or_insert_with(|| StrProvItemRecord {
                flags: StrProvItemFlags::empty(),
                summary: FuncSummary::default(),
                summary_callees: Vec::new(),
                reach_sig: FuncReachSignature::default(),
                fn_ptrs: Vec::new(),
            });
    }

    let snapshot = StrProvSnapshot {
        plan: state.plan.clone(),
        std_crate_ids: state.std_crate_ids,
        s2_item_keys,
        reachable_records,
    };
    StrProvWithSnapshot {
        plan: state.plan,
        witnesses,
        snapshot,
    }
}

/// Returns `true` iff `target` is reachable from `seeds` in the snapshot's summary dependency graph.
fn is_summary_cycle_member(
    target: &str,
    seeds: &[JsName],
    records: &BTreeMap<JsName, StrProvItemRecord>,
) -> bool {
    let mut visited: HashSet<&str> = HashSet::new();
    let mut queue: VecDeque<&str> = VecDeque::new();
    for seed in seeds {
        if seed.as_str() == target {
            return true;
        }
        if visited.insert(seed.as_str()) {
            queue.push_back(seed.as_str());
        }
    }
    while let Some(cur) = queue.pop_front() {
        let Some(rec) = records.get(cur) else {
            continue;
        };
        for callee in &rec.summary_callees {
            let s = callee.as_str();
            if s == target {
                return true;
            }
            if visited.insert(s) {
                queue.push_back(s);
            }
        }
    }
    false
}

/// Fail-closed incremental verifier for Stage 1b `&str` provenance.
///
/// Given a prior [`StrProvSnapshot`], updated `cur_s2_item_keys`, and the decoded/built functions
/// for ONLY the `changed_reachable_fns` subset, proves whether the whole-program
/// [`StrProvenancePlan`] and witnesses are mathematically guaranteed to remain bit-identical.
/// Returns `Some(updated_snapshot)` ONLY when every soundness invariant holds, or `None` to fall
/// back cleanly to full analysis.
pub(crate) fn try_verify_incremental_snapshot<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    changed_funcs: &BTreeMap<JsName, Result<F, Decline>>,
    changed_reachable_fns: &[JsName],
    snapshot: &StrProvSnapshot,
    cur_s2_item_keys: BTreeMap<JsName, Hash128>,
) -> Option<StrProvSnapshot> {
    if env_mode() != StrProvenanceMode::Auto {
        return None;
    }
    let changed_set: BTreeSet<&str> = changed_reachable_fns.iter().map(JsName::as_str).collect();

    // Build lookup `SummaryTable` from the snapshot's converged summaries, zeroing out the changed
    // functions themselves (each changed function is proven acyclic below, so its callees cannot
    // depend on any changed function).
    let summaries =
        SummaryTable::from_subset(snapshot.reachable_records.iter().filter_map(|(name, rec)| {
            if !rec.flags.has(StrProvItemFlags::ACTIVE_FN) {
                return None;
            }
            let sum = if changed_set.contains(name.as_str()) {
                FuncSummary::default()
            } else {
                rec.summary.clone()
            };
            Some((name.as_str(), sum))
        }));

    let is_fat_decoupled = matches!(snapshot.plan, StrProvenancePlan::FatDecoupled { .. });
    let mut updated_records: Vec<(JsName, StrProvItemRecord)> =
        Vec::with_capacity(changed_reachable_fns.len());

    for name in changed_reachable_fns {
        let old_rec = snapshot.reachable_records.get(name)?;
        if !old_rec.flags.has(StrProvItemFlags::ACTIVE_FN) {
            return None;
        }
        let (item_key, item) = table.get_key_value(name)?;
        if reach::is_host_delegated_body(item, true) {
            return None;
        }
        let func: &Func = changed_funcs.get(name)?.as_ref().ok()?.borrow();
        let interns = item.jir.interns()?;
        let is_std = is_std_item(item, &snapshot.std_crate_ids);
        if is_std != old_rec.flags.has(StrProvItemFlags::IS_STD) {
            return None;
        }

        let reached = reachable_blocks(func, &interns.types);
        let (new_reach_sig, new_fn_ptrs) =
            collect_func_reach_sig_and_fn_ptrs(item, func, interns, &reached);
        if new_reach_sig != old_rec.reach_sig {
            return None;
        }

        let facts = FuncFacts::build(func, &reached);
        let af = ActiveFunc {
            name: item_key,
            func,
            interns,
            facts,
            is_std,
        };

        // Extract new summary callees and fail closed if this changed function participates in any
        // summary dependency cycle (or calls another simultaneously-changed function).
        let (direct_callees, coerced_fns) = collect_func_summary_deps(&af);
        let mut new_summary_callees: BTreeSet<JsName> = BTreeSet::new();
        for s in direct_callees.into_iter().chain(coerced_fns) {
            if changed_set.contains(s) {
                return None;
            }
            new_summary_callees.insert(JsName::new(s.to_owned()));
        }
        let new_callees_vec: Vec<JsName> = new_summary_callees.into_iter().collect();
        if is_summary_cycle_member(
            name.as_str(),
            &old_rec.summary_callees,
            &snapshot.reachable_records,
        ) || is_summary_cycle_member(
            name.as_str(),
            &new_callees_vec,
            &snapshot.reachable_records,
        ) {
            return None;
        }

        // Evaluate `af`'s local summary against the converged callees' summaries.
        let (val_taint, addr_taint) =
            propagate_summary_taint(&af, &af.facts, &snapshot.std_crate_ids, Some(&summaries));
        let keep_obs = !af.func.params().is_empty() && !is_std_alignment_helper(af.name, af.is_std);
        let (new_summary, _) = collect_summary_obs(
            &af,
            &af.facts,
            &val_taint,
            &addr_taint,
            &snapshot.std_crate_ids,
            Some(&summaries),
            keep_obs,
        );
        if new_summary != old_rec.summary {
            return None;
        }

        // Verify local demand result for non-stdlib functions.
        if !is_std {
            let (hits, _) = detect_func_demands(&af, &snapshot.std_crate_ids, &summaries);
            let new_trigger = !hits.is_empty();
            let new_obs_string = hits.iter().any(|h| h.may_observe_string);
            if new_trigger != old_rec.flags.has(StrProvItemFlags::DEMAND_TRIGGER)
                || new_obs_string != old_rec.flags.has(StrProvItemFlags::DEMAND_OBS_STRING)
            {
                return None;
            }
        }

        // For `FatDecoupled`, verify `check_multi_leaf_string_provenance` cannot flip to `true`
        // AND `multi_leaf_cone` membership cannot grow (which would leave `IN_MULTI_LEAF_CONE`
        // stale or miss `address_taken` / caller-chain provenance propagation).
        if is_fat_decoupled {
            if old_rec.flags.has(StrProvItemFlags::IN_MULTI_LEAF_CONE)
                || new_fn_ptrs != old_rec.fn_ptrs
            {
                return None;
            }
            let mut leaf_cache = demand::StrLeafCache::default();
            let needs_caller = demand::func_param_str_leaves_cached(&af, &mut leaf_cache).is_many()
                || new_summary.param_solo_obs != 0
                || !new_summary.param_pair_obs.is_empty();
            if old_rec.flags.has(StrProvItemFlags::DEMAND_TRIGGER) && needs_caller {
                return None;
            }
            let mut direct_cone_calls: Vec<&[mires_jir_ssa::repr::ValueId]> = Vec::new();
            for &b_idx in af.facts.flow.reached_blocks() {
                for op in af.func.blocks[b_idx].all_ops() {
                    if let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } = &op.kind
                    {
                        if let Some(cname) = af.interns.str(*link_name) {
                            if snapshot
                                .reachable_records
                                .get(cname)
                                .is_some_and(|r| r.flags.has(StrProvItemFlags::IN_MULTI_LEAF_CONE))
                            {
                                // If `af` newly calls a cone member and `needs_caller` holds,
                                // `af` itself enters `multi_leaf_cone` (and may be address-taken
                                // or expose callers passing `from_string` values): fail closed to
                                // full analysis instead of keeping stale cone membership.
                                if needs_caller {
                                    return None;
                                }
                                direct_cone_calls.push(args.as_slice());
                            }
                        }
                    }
                }
            }
            if !direct_cone_calls.is_empty() {
                let fs = propagate_from_string(&af, &af.facts, &summaries);
                if direct_cone_calls
                    .into_iter()
                    .any(|args| args.iter().any(|&a| fs[a]))
                {
                    return None;
                }
            }
        }

        let mut next_rec = old_rec.clone();
        next_rec.summary_callees = new_callees_vec;
        updated_records.push((name.clone(), next_rec));
    }

    let mut next_snapshot = snapshot.clone();
    next_snapshot.s2_item_keys = cur_s2_item_keys;
    for (name, rec) in updated_records {
        next_snapshot.reachable_records.insert(name, rec);
    }
    Some(next_snapshot)
}

/// Computes the whole-program `&str` provenance plan together with up to `MAX_WITNESSES`
/// self-verified minimal function witness sets sufficient to re-prove `fat_str = true` across
/// unrelated incremental edits.
pub fn analyze_plan_with_witnesses<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
) -> StrProvenanceWithWitnesses {
    let mode = env_mode();
    let (state, trigger_hits, _) =
        analyze_plan_internal(table, funcs, native_bodies, extra_roots, mode, false, true);
    let witnesses = if mode == StrProvenanceMode::Auto && !trigger_hits.is_empty() {
        extract_minimal_witnesses(
            table,
            &state.active_funcs,
            &state.summaries,
            &state.std_crate_ids,
            &trigger_hits,
        )
    } else {
        Vec::new()
    };
    StrProvenanceWithWitnesses {
        plan: state.plan,
        witnesses,
    }
}

/// Same as [`analyze_plan`] with an explicit [`StrProvenanceMode`] (used by tests).
pub fn analyze_plan_with_mode<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
    mode: StrProvenanceMode,
) -> StrProvenancePlan {
    analyze_plan_with_state(table, funcs, native_bodies, extra_roots, mode, false).plan
}

/// Intermediate state produced by [`analyze_plan_with_state`] so
/// [`region::compute_fat_region_with_mode`] reuses the reachable function facts and converged
/// interprocedural summaries without recomputing them.
struct AnalysisState<'a> {
    plan: StrProvenancePlan,
    std_crate_ids: BTreeSet<u64>,
    reachable_items: BTreeSet<JsName>,
    active_funcs: Vec<ActiveFunc<'a>>,
    host_delegated_funcs: Vec<ActiveFunc<'a>>,
    summaries: SummaryTable<'a>,
}

fn analyze_plan_with_state<'a, F: std::borrow::Borrow<Func>>(
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
    mode: StrProvenanceMode,
    include_host_delegated: bool,
) -> AnalysisState<'a> {
    analyze_plan_internal(
        table,
        funcs,
        native_bodies,
        extra_roots,
        mode,
        include_host_delegated,
        false,
    )
    .0
}

type InternalAnalysisResult<'a> = (
    AnalysisState<'a>,
    Vec<(usize, Vec<DemandHit>)>,
    BTreeSet<JsName>,
);

fn analyze_plan_internal<'a, F: std::borrow::Borrow<Func>>(
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
    mode: StrProvenanceMode,
    include_host_delegated: bool,
    collect_trigger_hits: bool,
) -> InternalAnalysisResult<'a> {
    let debug = str_prov_debug_enabled();
    match mode {
        StrProvenanceMode::Fat => {
            if debug {
                eprintln!("[str-prov] forced fat_str=true via MIRES_STR_PROVENANCE=fat");
            }
            return (
                AnalysisState {
                    plan: StrProvenancePlan::FatObserved {
                        trigger_funcs: BTreeSet::new(),
                    },
                    std_crate_ids: BTreeSet::new(),
                    reachable_items: BTreeSet::new(),
                    active_funcs: Vec::new(),
                    host_delegated_funcs: Vec::new(),
                    summaries: SummaryTable::empty(),
                },
                Vec::new(),
                BTreeSet::new(),
            );
        }
        StrProvenanceMode::Off => {
            if debug {
                eprintln!("[str-prov] forced fat_str=false via MIRES_STR_PROVENANCE=off");
            }
            return (
                AnalysisState {
                    plan: StrProvenancePlan::Primitive,
                    std_crate_ids: BTreeSet::new(),
                    reachable_items: BTreeSet::new(),
                    active_funcs: Vec::new(),
                    host_delegated_funcs: Vec::new(),
                    summaries: SummaryTable::empty(),
                },
                Vec::new(),
                BTreeSet::new(),
            );
        }
        StrProvenanceMode::Auto => {}
    }

    let std_crate_ids = StdCrateIndex::discover(table).core_and_alloc;
    let reachable_items = collect_reachable_items(table, funcs, native_bodies, extra_roots);

    // Precompute reachable blocks and metadata for every reachable JIR function in parallel
    // while preserving exact `reachable_items` order.
    let (active_funcs, host_delegated_funcs) = build_active_funcs(
        table,
        funcs,
        native_bodies,
        &reachable_items,
        &std_crate_ids,
        include_host_delegated,
    );

    // Phase 1a & 1b: Converge return-flow summaries, then observation summaries.
    let mut summaries = SummaryTable::new(&active_funcs);
    compute_all_summaries(&active_funcs, &std_crate_ids, &mut summaries);

    // Phase 2: Demand detection over reachable NON-stdlib functions only, in parallel.
    let non_std_indices: Vec<usize> = active_funcs
        .iter()
        .enumerate()
        .filter_map(|(idx, af)| (!af.is_std).then_some(idx))
        .collect();
    let demand_results = crate::par::map(&non_std_indices, |&idx| {
        detect_func_demands(&active_funcs[idx], &std_crate_ids, &summaries)
    });

    let mut trigger_funcs = BTreeSet::new();
    let mut trigger_hits: Vec<(usize, Vec<DemandHit>)> = Vec::new();
    let mut string_provenance_observed = false;
    let mut func_from_string: HashMap<&'a str, IndexVec<ValueId, bool>> = HashMap::new();
    for (&idx, (hits, from_str)) in non_std_indices.iter().zip(demand_results) {
        let af = &active_funcs[idx];
        if !hits.is_empty() {
            trigger_funcs.insert(af.name.clone());
            for hit in &hits {
                if hit.may_observe_string {
                    string_provenance_observed = true;
                }
                if debug {
                    eprintln!(
                        "[str-prov] trigger in `{}` (str_obs={}): {}",
                        af.name.as_str(),
                        hit.may_observe_string,
                        hit.reason
                    );
                }
            }
            if collect_trigger_hits {
                trigger_hits.push((idx, hits));
            }
        }
        if let Some(fs) = from_str {
            func_from_string.insert(af.name.as_str(), fs);
        }
    }

    let triggered = !trigger_funcs.is_empty();
    let mut multi_leaf_cone = BTreeSet::new();
    if triggered && !string_provenance_observed {
        let (obs, cone) = check_multi_leaf_string_provenance(
            table,
            &active_funcs,
            &summaries,
            &trigger_funcs,
            &func_from_string,
        );
        string_provenance_observed = obs;
        multi_leaf_cone = cone;
    }

    if debug {
        eprintln!(
            "[str-prov] result: fat_str={triggered} string_prov={string_provenance_observed} triggers={}/{}",
            trigger_funcs.len(),
            active_funcs.len()
        );
    }
    let plan = if !triggered {
        StrProvenancePlan::Primitive
    } else if string_provenance_observed {
        StrProvenancePlan::FatObserved { trigger_funcs }
    } else {
        StrProvenancePlan::FatDecoupled { trigger_funcs }
    };
    (
        AnalysisState {
            plan,
            std_crate_ids,
            reachable_items,
            active_funcs,
            host_delegated_funcs,
            summaries,
        },
        trigger_hits,
        multi_leaf_cone,
    )
}

fn is_diverging_thin_fn(item: &LinkItem) -> bool {
    use mires_object::jir::summary::{ItemSummary, ThinFlags};
    item.kind == ItemKind::Fn
        && item.jir.has_body()
        && item
            .jir
            .summary()
            .and_then(ItemSummary::thin)
            .is_some_and(|t| t.flags.contains(ThinFlags::IS_DIVERGING))
}

/// Fast cold-build probe: given a small decoded subset `probe_funcs` (candidate non-stdlib
/// `HAS_STR_PROV_SINK` functions, their shortest S2 root paths, and their small-closure direct
/// callees), checks whether any provably reachable non-stdlib candidate produces a self-verified
/// monotone `&str` provenance witness.
///
/// Fails closed (`None`) whenever no witness can be proven with 100% certainty, so the caller
/// falls back to full Stage 1 analysis with zero false-positive risk.
pub fn probe_fat_str_witness<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    probe_funcs: &BTreeMap<JsName, Result<F, Decline>>,
    _complete_candidates: &BTreeSet<JsName>,
    extra_roots: &[String],
    s2_core_and_alloc_ids: &BTreeSet<u64>,
) -> Option<Vec<BTreeSet<JsName>>> {
    let std_crate_ids = discover_probe_std_crate_ids(table, probe_funcs, s2_core_and_alloc_ids);

    let restricted_reachable = collect_restricted_reachable_items(table, probe_funcs, extra_roots);
    if restricted_reachable.is_empty() {
        return None;
    }

    let empty_native = BTreeMap::new();
    let (probe_active, _) = build_active_funcs(
        table,
        probe_funcs,
        &empty_native,
        &restricted_reachable,
        &std_crate_ids,
        false,
    );
    if probe_active.is_empty() {
        return None;
    }

    let probe_idx_by_name: HashMap<&str, usize> = probe_active
        .iter()
        .enumerate()
        .map(|(idx, af)| (af.name.as_str(), idx))
        .collect();

    // Greatest fixpoint over all decoded reachable probe functions: retain in `is_complete` ONLY
    // functions whose every reached-block direct callee and coerced `FnDef` target is either also
    // complete or provably has zero return-flow in full `active_funcs` (non-Fn, no body,
    // host-delegated, declined, or `ThinFlags::IS_DIVERGING`) and is pinned in `item.refs`.
    // Track `uses_diverging_bypass` upward so functions relying on an undecoded diverging callee
    // run strictly monotone demand checks (never firing `on_unsummarized_direct_call`).
    let deps_by_idx: Vec<(Vec<&str>, Vec<&str>)> =
        crate::par::map(&probe_active, collect_func_summary_deps);
    let mut is_complete = vec![true; probe_active.len()];
    let mut uses_diverging_bypass = vec![false; probe_active.len()];
    loop {
        let mut changed = false;
        for (idx, af) in probe_active.iter().enumerate() {
            if !is_complete[idx] {
                continue;
            }
            let Some(item) = table.get(af.name) else {
                is_complete[idx] = false;
                changed = true;
                continue;
            };
            let (direct, coerced) = &deps_by_idx[idx];
            let mut bypassed_diverging = false;
            let all_closed = direct.iter().chain(coerced.iter()).all(|&dep_name| {
                if let Some(&dep_idx) = probe_idx_by_name.get(dep_name) {
                    if is_complete[dep_idx] {
                        bypassed_diverging |= uses_diverging_bypass[dep_idx];
                        return true;
                    }
                }
                if !item.refs.contains(dep_name) {
                    return false;
                }
                match table.get(dep_name) {
                    None => true,
                    Some(dep_item) => {
                        if dep_item.kind != ItemKind::Fn
                            || !dep_item.jir.has_body()
                            || reach::is_host_delegated_body(dep_item, true)
                            || matches!(probe_funcs.get(dep_name), Some(Err(_)))
                        {
                            true
                        } else if is_diverging_thin_fn(dep_item) {
                            bypassed_diverging = true;
                            true
                        } else {
                            false
                        }
                    }
                }
            });
            if !all_closed {
                is_complete[idx] = false;
                changed = true;
            } else if bypassed_diverging && !uses_diverging_bypass[idx] {
                uses_diverging_bypass[idx] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    drop(deps_by_idx);

    let complete_count = is_complete.iter().filter(|&&c| c).count();
    let mut complete_active: Vec<ActiveFunc<'_>> = Vec::with_capacity(complete_count);
    let mut complete_diverging_bypass: Vec<bool> = Vec::with_capacity(complete_count);
    let mut other_active: Vec<ActiveFunc<'_>> =
        Vec::with_capacity(probe_active.len() - complete_count);
    for (idx, af) in probe_active.into_iter().enumerate() {
        if is_complete[idx] {
            complete_active.push(af);
            complete_diverging_bypass.push(uses_diverging_bypass[idx]);
        } else {
            other_active.push(af);
        }
    }

    let mut summaries = SummaryTable::new(&complete_active);
    compute_all_summaries(&complete_active, &std_crate_ids, &mut summaries);

    let mut summary_deps_cache: BTreeMap<usize, (Vec<&str>, Vec<&str>)> = BTreeMap::new();
    let mut candidates: Vec<(&JsName, BTreeSet<JsName>)> = Vec::new();
    for (complete_idx, af) in complete_active.iter().enumerate() {
        // Fail closed on synthetic `crate_id == 0` items where stdlib crate discovery may not apply.
        if af.is_std || af.func.item.definition.crate_id == 0 {
            continue;
        }
        let witness = if complete_diverging_bypass[complete_idx] {
            // Relied on an undecoded `IS_DIVERGING` callee: exact return flow (0) and monotone
            // lower-bound obs, so strictly accept monotone hits only.
            let hits = detect_func_monotone_demands(af, &std_crate_ids, &summaries);
            if hits.is_empty() {
                continue;
            }
            build_monotone_witness(
                af,
                &hits,
                table,
                &complete_active,
                &summaries,
                &std_crate_ids,
                &mut summary_deps_cache,
            )
        } else {
            // Strictly downward-closed over every reached-block direct/coerced callee, so
            // `detect_func_demands` sees the exact same callee summaries as full `analyze_plan`.
            let (hits, _) = detect_func_demands(af, &std_crate_ids, &summaries);
            if hits.is_empty() {
                continue;
            }
            build_monotone_witness(
                af,
                &hits,
                table,
                &complete_active,
                &summaries,
                &std_crate_ids,
                &mut summary_deps_cache,
            )
            .or_else(|| {
                let (closed, pinned_div) = expand_complete_closure(
                    &[complete_idx],
                    MAX_WITNESS_FUNCS,
                    table,
                    &complete_active,
                    &summaries,
                    &mut summary_deps_cache,
                )?;
                let mut names = pinned_div;
                for idx in closed {
                    names.insert(complete_active[idx].name.clone());
                }
                Some(names)
            })
        };
        if let Some(witness) = witness {
            candidates.push((af.name, witness));
        }
    }

    for af in &other_active {
        // Fail closed on synthetic `crate_id == 0` items where stdlib crate discovery may not apply.
        if af.is_std || af.func.item.definition.crate_id == 0 {
            continue;
        }
        let hits = detect_func_monotone_demands(af, &std_crate_ids, &summaries);
        if hits.is_empty() {
            continue;
        }
        if let Some(witness) = build_monotone_witness(
            af,
            &hits,
            table,
            &complete_active,
            &summaries,
            &std_crate_ids,
            &mut summary_deps_cache,
        ) {
            candidates.push((af.name, witness));
        }
    }

    let selected = select_diverse_witnesses(table, candidates);
    if str_prov_debug_enabled() {
        eprintln!(
            "[probe-str-prov] restricted={} complete={} other={} selected_witnesses={}",
            restricted_reachable.len(),
            complete_active.len(),
            other_active.len(),
            selected.len()
        );
    }
    (!selected.is_empty()).then_some(selected)
}

fn discover_probe_std_crate_ids<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    probe_funcs: &BTreeMap<JsName, Result<F, Decline>>,
    s2_core_and_alloc_ids: &BTreeSet<u64>,
) -> BTreeSet<u64> {
    if s2_core_and_alloc_ids.is_empty() {
        return StdCrateIndex::discover(table).core_and_alloc;
    }
    let mut std_crate_ids = s2_core_and_alloc_ids.clone();
    let from_funcs = StdCrateIndex::discover_from_funcs(
        probe_funcs
            .iter()
            .filter_map(|(name, res)| res.as_ref().ok().map(|f| (name, f.borrow()))),
        table,
        |name| table.get(name).and_then(|it| it.jir.interns()),
    );
    std_crate_ids.extend(from_funcs.core_and_alloc);

    // Mirror `StdCrateIndex::discover`'s stdlib ADT crate harvesting over only the unique
    // `Interns` tables shared by `probe_funcs`, avoiding a full-table scan.
    let mut seen_interns: HashSet<InternsKey<'_>> = HashSet::new();
    for (name, res) in probe_funcs {
        if res.is_err() {
            continue;
        }
        let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        if seen_interns.insert(InternsKey::of(interns)) {
            harvest_probe_stdlib_adt_crates(interns, &mut std_crate_ids);
        }
    }
    std_crate_ids
}

fn harvest_probe_stdlib_adt_crates(interns: &Interns, out: &mut BTreeSet<u64>) {
    let mut work = Vec::new();
    for desc in interns.types.iter() {
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Vec
                | RepresentationCandidate::Box
                | RepresentationCandidate::String
        ) {
            work.push(desc.id);
        }
    }
    let mut seen = BTreeSet::new();
    while let Some(ty_id) = work.pop() {
        let ty_id = interns.types.peeled(ty_id);
        if !seen.insert(ty_id) {
            continue;
        }
        let Some(desc) = interns.types.get(ty_id) else {
            continue;
        };
        let TypeKind::Adt { def, kind, .. } = &desc.kind else {
            continue;
        };
        out.insert(def.crate_id);
        let fields = match kind {
            AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                Some(fields.as_slice())
            }
            AdtKind::Enum { variants, .. } if variants.len() == 1 => Some(
                variants[mires_object::jir::types::VariantIdx(0)]
                    .fields
                    .as_slice(),
            ),
            AdtKind::Enum { .. } | AdtKind::Opaque => None,
        };
        if let Some(fields) = fields {
            for field in fields {
                let fty = interns.types.peeled(field.ty);
                if matches!(
                    adt_short_name(&interns.types, interns, fty),
                    "RawVec" | "RawVecInner" | "Unique" | "NonNull" | "PhantomData"
                ) {
                    work.push(fty);
                }
            }
        }
    }
}

/// Builds `(concrete, principal) -> &JsName` scoped strictly to `ItemKind::Vtable` items
/// referenced by `probe_funcs` or `seeds`, reading decoded `Body::Vtable` or S2 `ThinVtableFact`
/// without scanning the entire program table.
fn build_scoped_vtable_ref_map<'a, F>(
    table: &'a BTreeMap<JsName, LinkItem>,
    probe_funcs: &BTreeMap<JsName, Result<F, Decline>>,
    seeds: &[JsName],
) -> BTreeMap<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>), &'a JsName> {
    let mut map: BTreeMap<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>), &'a JsName> =
        BTreeMap::new();
    let mut seen_refs: HashSet<&str> = HashSet::new();
    let mut visit_item_refs = |item: &'a LinkItem| {
        for dep in &item.refs {
            if !seen_refs.insert(dep.as_str()) {
                continue;
            }
            let Some((vname, vitem)) = table.get_key_value(dep) else {
                continue;
            };
            if vitem.kind != ItemKind::Vtable {
                continue;
            }
            let key = if let Some(vt) = vitem.jir.body().and_then(Body::as_vtable) {
                Some((vt.concrete, vt.trait_ref))
            } else {
                vitem
                    .jir
                    .summary()
                    .and_then(ItemSummary::thin)
                    .and_then(mires_object::jir::summary::ThinSummary::as_vtable)
                    .map(|vf| (vf.concrete, vf.trait_ref))
            };
            if let Some(k) = key {
                map.entry(k)
                    .and_modify(|existing| {
                        if vname > *existing {
                            *existing = vname;
                        }
                    })
                    .or_insert(vname);
            }
        }
    };

    for seed in seeds {
        if let Some(item) = table.get(seed) {
            visit_item_refs(item);
        }
    }
    for name in probe_funcs.keys() {
        if let Some(item) = table.get(name) {
            visit_item_refs(item);
        }
    }
    map
}

/// Strictly sound subset of [`collect_reachable_items`]: expands `ItemKind::Fn` items with bodies
/// ONLY when present in `probe_funcs`, never falling back to S2 `item.refs` for undecoded
/// functions. Every returned item is mathematically guaranteed to belong to full
/// `collect_reachable_items`.
fn collect_restricted_reachable_items<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    probe_funcs: &BTreeMap<JsName, Result<F, Decline>>,
    extra_roots: &[String],
) -> BTreeSet<JsName> {
    let seeds = reach::root_seeds(table, extra_roots, false);
    let vtables = build_scoped_vtable_ref_map(table, probe_funcs, &seeds);
    let mut reached: BTreeSet<JsName> = BTreeSet::new();
    let mut queue: VecDeque<JsName> = VecDeque::new();
    for seed in seeds {
        if table.contains_key(&seed) && reached.insert(seed.clone()) {
            queue.push_back(seed);
        }
    }

    while let Some(name) = queue.pop_front() {
        let Some(item) = table.get(&name) else {
            continue;
        };
        if reach::is_host_delegated_body(item, true) {
            continue;
        }
        if item.kind == ItemKind::Fn && item.jir.has_body() {
            let (Some(Ok(func_entry)), Some(interns)) =
                (probe_funcs.get(&name), item.jir.interns())
            else {
                // Undecoded or declined function: fail closed (expand nothing).
                continue;
            };
            let func: &Func = func_entry.borrow();
            let blocks = reachable_blocks(func, &interns.types);
            let mut reachable_refs: BTreeSet<&str> = BTreeSet::new();
            let mut has_closure_coercion = false;
            let mut has_host = false;

            for (block_id, block) in func.blocks.iter_enumerated() {
                if !blocks.contains(&block_id) {
                    continue;
                }
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::Call {
                            callee, semantic, ..
                        } => {
                            if semantic.is_host() {
                                has_host = true;
                            }
                            match callee {
                                RCallee::Direct { link_name, .. } => {
                                    if let Some(s) = interns.str(*link_name) {
                                        reachable_refs.insert(s);
                                    }
                                }
                                RCallee::Foreign { symbol, .. } => {
                                    if let Some(s) = interns.str(*symbol) {
                                        reachable_refs.insert(s);
                                    }
                                }
                                RCallee::Indirect { .. }
                                | RCallee::Virtual { .. }
                                | RCallee::Runtime { .. }
                                | RCallee::Nop => {}
                            }
                        }
                        OpKind::Intrinsic {
                            name: intr_id,
                            fallback,
                            args,
                            ..
                        } => {
                            let intr_name = interns.str(*intr_id);
                            if intr_name == Some("const_eval_select") {
                                if let Some(rt_arg) = args.get(2) {
                                    let ty = func.values[*rt_arg].ty;
                                    if let Some(TypeKind::FnDef {
                                        instance: Some(d), ..
                                    }) = value::kind(&interns.types, interns.types.peeled(ty))
                                    {
                                        if let Some(s) = interns.str(d.link_name) {
                                            reachable_refs.insert(s);
                                        }
                                    }
                                }
                            }
                            if !intr_name.is_some_and(intrinsic_never_uses_fallback) {
                                if let Some(d) = fallback {
                                    if let Some(s) = interns.str(d.link_name) {
                                        if item.refs.contains(s) {
                                            reachable_refs.insert(s);
                                        }
                                    }
                                }
                            }
                        }
                        OpKind::Drop { glue, .. } => {
                            if let DropGlue::Direct(target) = glue {
                                if let Some(s) = interns.str(target.link_name) {
                                    reachable_refs.insert(s);
                                }
                            }
                        }
                        OpKind::Const(c) => {
                            let _ = visit_const_tree_refs(c, &mut |r| {
                                let str_id = match r {
                                    ConstTreeRef::Global(target) => target.link_name(),
                                    ConstTreeRef::StaticAccess(stat) => Some(stat.link_name),
                                    ConstTreeRef::Vtable(vtable) => Some(vtable),
                                };
                                if let Some(s) = str_id.and_then(|id| interns.str(id)) {
                                    reachable_refs.insert(s);
                                }
                                ControlFlow::<()>::Continue(())
                            });
                        }
                        OpKind::VtableEq { vtable, .. } => {
                            if let Some(s) = interns.str(*vtable) {
                                reachable_refs.insert(s);
                            }
                        }
                        OpKind::Cast { kind, from, to, .. } => {
                            let from_kind =
                                value::kind(&interns.types, interns.types.peeled(*from));
                            if let Some(TypeKind::FnDef {
                                instance: Some(d), ..
                            }) = from_kind
                            {
                                if let Some(s) = interns.str(d.link_name) {
                                    reachable_refs.insert(s);
                                }
                            } else if matches!(from_kind, Some(TypeKind::Closure { .. })) {
                                has_closure_coercion = true;
                            }
                            if *kind == CastKind::PointerCoercion {
                                collect_unsize_vtables_with(
                                    &interns.types,
                                    *from,
                                    *to,
                                    &mut |concrete, principal| {
                                        vtables.get(&(concrete, principal)).map(|n| n.as_str())
                                    },
                                    &mut reachable_refs,
                                    0,
                                );
                            }
                        }
                        OpKind::Host { .. } => {
                            has_host = true;
                        }
                        OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Aggregate { .. }
                        | OpKind::Repeat { .. }
                        | OpKind::Field { .. }
                        | OpKind::SetField { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::CellStore { .. }
                        | OpKind::BorrowView { .. }
                        | OpKind::RawView { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::Deref(_)
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_) => {}
                    }
                }
            }

            for r in &item.refs {
                let s = r.as_str();
                let is_non_fn_or_bodyless = table
                    .get(r)
                    .is_none_or(|it| !(it.kind == ItemKind::Fn && it.jir.has_body()));
                if has_host
                    || s.starts_with("vtable$")
                    || is_non_fn_or_bodyless
                    || (has_closure_coercion && s.contains("closure"))
                {
                    reachable_refs.insert(s);
                }
            }

            for r in reachable_refs {
                if let Some((key, _)) = table.get_key_value(r) {
                    if reached.insert(key.clone()) {
                        queue.push_back(key.clone());
                    }
                }
            }
        } else {
            for r in &item.refs {
                if table.contains_key(r) && reached.insert(r.clone()) {
                    queue.push_back(r.clone());
                }
            }
        }
    }

    reached
}

fn extract_minimal_witnesses<'a>(
    table: &BTreeMap<JsName, LinkItem>,
    active_funcs: &[ActiveFunc<'a>],
    summaries: &SummaryTable<'a>,
    std_crate_ids: &BTreeSet<u64>,
    trigger_hits: &[(usize, Vec<DemandHit>)],
) -> Vec<BTreeSet<JsName>> {
    // Evaluate smallest trigger functions first (cap at 64 evaluations for negligible overhead).
    let mut ordered: Vec<(usize, &(usize, Vec<DemandHit>))> =
        trigger_hits.iter().enumerate().collect();
    ordered.sort_by_key(|&(pos, &(idx, _))| (active_funcs[idx].func.blocks.len(), pos));

    let mut deps_cache: BTreeMap<usize, (Vec<&'a str>, Vec<&'a str>)> = BTreeMap::new();
    let mut candidates: Vec<(&JsName, BTreeSet<JsName>)> = Vec::new();
    for (_, &(trigger_idx, ref hits)) in ordered.into_iter().take(64) {
        let af = &active_funcs[trigger_idx];
        let witness = build_monotone_witness(
            af,
            hits,
            table,
            active_funcs,
            summaries,
            std_crate_ids,
            &mut deps_cache,
        )
        .or_else(|| {
            // Non-monotone fallback: include `T`'s full downward closure so every callee summary
            // stays exact (also verifies `item.refs` pins any unsummarized direct callee).
            let (closed, pinned_div) = expand_complete_closure(
                &[trigger_idx],
                MAX_WITNESS_FUNCS,
                table,
                active_funcs,
                summaries,
                &mut deps_cache,
            )?;
            let mut names = pinned_div;
            for idx in closed {
                names.insert(active_funcs[idx].name.clone());
            }
            Some(names)
        });
        if let Some(w) = witness {
            candidates.push((af.name, w));
        }
    }

    select_diverse_witnesses(table, candidates)
}

fn build_monotone_witness<'a>(
    trigger: &ActiveFunc<'a>,
    hits: &[DemandHit],
    table: &BTreeMap<JsName, LinkItem>,
    summary_funcs: &[ActiveFunc<'a>],
    summaries: &SummaryTable<'a>,
    std_crate_ids: &BTreeSet<u64>,
    deps_cache: &mut BTreeMap<usize, (Vec<&'a str>, Vec<&'a str>)>,
) -> Option<BTreeSet<JsName>> {
    // Collect distinct monotone sink callees, preferring local (`None`) sinks first.
    let mut sink_options: Vec<Option<&str>> = Vec::new();
    for hit in hits {
        if !hit.monotone {
            continue;
        }
        let sink = hit.sink_callee.as_deref();
        if !sink_options.contains(&sink) {
            sink_options.push(sink);
        }
    }
    if sink_options.is_empty() {
        return None;
    }
    sink_options.sort_by_key(|s| (s.is_some(), *s));

    let (trigger_direct_callees, _) = collect_func_summary_deps(trigger);
    let ret_flow_callees: Vec<usize> = trigger_direct_callees
        .iter()
        .filter_map(|&name| {
            let idx = summaries.idx_of(name)?;
            summaries.get_idx(idx).has_return_flow().then_some(idx)
        })
        .collect();

    for sink_opt in sink_options {
        let sink_seed: Vec<usize> = match sink_opt {
            None => Vec::new(),
            Some(name) => {
                let Some(idx) = summaries.idx_of(name) else {
                    continue;
                };
                vec![idx]
            }
        };
        let Some((base_closure, base_pinned_div)) = expand_complete_closure(
            &sink_seed,
            MAX_WITNESS_FUNCS,
            table,
            summary_funcs,
            summaries,
            deps_cache,
        ) else {
            continue;
        };

        // Tier 0: only `T` + sink callee closure (0 return-flow callees).
        if verify_monotone_subset(
            trigger,
            &base_closure,
            summary_funcs,
            summaries,
            std_crate_ids,
        ) {
            return Some(indices_to_witness_names(
                trigger.name,
                &base_closure,
                &base_pinned_div,
                summary_funcs,
            ));
        }

        // Tier 1: add only tiny-closure return-flow callees (`<= 16` funcs each, e.g. `as_ptr`).
        let mut tier1 = base_closure.clone();
        let mut tier1_pinned_div = base_pinned_div;
        for &c_idx in &ret_flow_callees {
            if let Some((sub, sub_pinned_div)) = expand_complete_closure(
                &[c_idx],
                TINY_CALLEE_CLOSURE_LIMIT,
                table,
                summary_funcs,
                summaries,
                deps_cache,
            ) {
                if tier1.len() + sub.len() <= MAX_WITNESS_FUNCS {
                    tier1.extend(sub);
                    tier1_pinned_div.extend(sub_pinned_div);
                }
            }
        }
        if tier1.len() > base_closure.len()
            && verify_monotone_subset(trigger, &tier1, summary_funcs, summaries, std_crate_ids)
        {
            return Some(indices_to_witness_names(
                trigger.name,
                &tier1,
                &tier1_pinned_div,
                summary_funcs,
            ));
        }

        // Tier 2: all return-flow callees of `T` within `MAX_WITNESS_FUNCS`.
        let mut tier2_seeds = sink_seed;
        tier2_seeds.extend(ret_flow_callees.iter().copied());
        if let Some((tier2, tier2_pinned_div)) = expand_complete_closure(
            &tier2_seeds,
            MAX_WITNESS_FUNCS,
            table,
            summary_funcs,
            summaries,
            deps_cache,
        ) {
            if tier2.len() > tier1.len()
                && verify_monotone_subset(trigger, &tier2, summary_funcs, summaries, std_crate_ids)
            {
                return Some(indices_to_witness_names(
                    trigger.name,
                    &tier2,
                    &tier2_pinned_div,
                    summary_funcs,
                ));
            }
        }
    }

    None
}

fn expand_complete_closure<'a>(
    seeds: &[usize],
    max_funcs: usize,
    table: &BTreeMap<JsName, LinkItem>,
    summary_funcs: &[ActiveFunc<'a>],
    summaries: &SummaryTable<'a>,
    deps_cache: &mut BTreeMap<usize, (Vec<&'a str>, Vec<&'a str>)>,
) -> Option<(BTreeSet<usize>, BTreeSet<JsName>)> {
    let mut visited: BTreeSet<usize> = BTreeSet::new();
    let mut pinned_diverging: BTreeSet<JsName> = BTreeSet::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    for &seed in seeds {
        if visited.insert(seed) {
            if visited.len() > max_funcs {
                return None;
            }
            queue.push_back(seed);
        }
    }
    while let Some(idx) = queue.pop_front() {
        let af = &summary_funcs[idx];
        let item = table.get(af.name)?;
        let (direct, coerced) = deps_cache
            .entry(idx)
            .or_insert_with(|| collect_func_summary_deps(af));
        for &dep_name in direct.iter().chain(coerced.iter()) {
            if let Some(dep_idx) = summaries.idx_of(dep_name) {
                if visited.insert(dep_idx) {
                    if visited.len() > max_funcs {
                        return None;
                    }
                    queue.push_back(dep_idx);
                }
            } else if !item.refs.contains(dep_name) {
                return None;
            } else if let Some((dep_key, dep_item)) = table.get_key_value(dep_name) {
                if is_diverging_thin_fn(dep_item) {
                    // Pin the immediate diverging callee's own partition in the persisted witness
                    // so `ThinFlags::IS_DIVERGING` remains verified across future incremental
                    // edits without decoding its transitive panic/fmt callees.
                    pinned_diverging.insert(dep_key.clone());
                }
            }
        }
    }
    Some((visited, pinned_diverging))
}

fn verify_monotone_subset<'a>(
    trigger: &ActiveFunc<'a>,
    callee_indices: &BTreeSet<usize>,
    summary_funcs: &[ActiveFunc<'a>],
    summaries: &SummaryTable<'a>,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    let mini = SummaryTable::from_subset(callee_indices.iter().map(|&idx| {
        (
            summary_funcs[idx].name.as_str(),
            summaries.get_idx(idx).clone(),
        )
    }));
    let hits = detect_func_monotone_demands(trigger, std_crate_ids, &mini);
    hits.iter().any(|h| {
        h.monotone
            && h.sink_callee
                .as_deref()
                .is_none_or(|s| mini.get(s).is_some())
    })
}

fn indices_to_witness_names(
    trigger_name: &JsName,
    callee_indices: &BTreeSet<usize>,
    pinned_diverging: &BTreeSet<JsName>,
    summary_funcs: &[ActiveFunc<'_>],
) -> BTreeSet<JsName> {
    let mut names = pinned_diverging.clone();
    names.insert(trigger_name.clone());
    for &idx in callee_indices {
        names.insert(summary_funcs[idx].name.clone());
    }
    names
}

fn select_diverse_witnesses(
    table: &BTreeMap<JsName, LinkItem>,
    mut candidates: Vec<(&JsName, BTreeSet<JsName>)>,
) -> Vec<BTreeSet<JsName>> {
    candidates.sort_by(|(a_name, a_set), (b_name, b_set)| {
        a_set
            .len()
            .cmp(&b_set.len())
            .then_with(|| a_name.cmp(b_name))
    });
    let mut selected: Vec<BTreeSet<JsName>> = Vec::new();
    let mut used_scopes: BTreeSet<(&str, &str)> = BTreeSet::new();
    let mut deferred: Vec<BTreeSet<JsName>> = Vec::new();
    for (trigger_name, set) in candidates {
        if selected.contains(&set) {
            continue;
        }
        let scope = table.get(trigger_name).map(|item| {
            let prefix = item
                .debug_path
                .splitn(3, "::")
                .take(2)
                .last()
                .unwrap_or(item.debug_path.as_str());
            (item.crate_name.as_str(), prefix)
        });
        if scope.is_none_or(|sc| used_scopes.insert(sc)) {
            selected.push(set);
            if selected.len() >= MAX_WITNESSES {
                return selected;
            }
        } else {
            deferred.push(set);
        }
    }
    for set in deferred {
        if selected.len() >= MAX_WITNESSES {
            break;
        }
        if !selected.contains(&set) {
            selected.push(set);
        }
    }
    selected
}

fn build_active_funcs<'a, F: std::borrow::Borrow<Func>>(
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    reachable_items: &BTreeSet<JsName>,
    std_crate_ids: &BTreeSet<u64>,
    include_host_delegated: bool,
) -> (Vec<ActiveFunc<'a>>, Vec<ActiveFunc<'a>>) {
    let mut work: Vec<(&'a JsName, &'a LinkItem, &'a Func, &'a Interns, bool)> =
        Vec::with_capacity(reachable_items.len());
    for name in reachable_items {
        if native_bodies.contains_key(name) {
            continue;
        }
        let Some((key, item)) = table.get_key_value(name) else {
            continue;
        };
        let host_delegated = reach::is_host_delegated_body(item, true);
        if host_delegated && !include_host_delegated {
            continue;
        }
        let Some(Ok(func)) = funcs.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        work.push((key, item, func.borrow(), interns, host_delegated));
    }

    let built = crate::par::map(&work, |&(name, item, func, interns, host_delegated)| {
        let reached = if host_delegated {
            BTreeSet::new()
        } else {
            reachable_blocks(func, &interns.types)
        };
        let facts = FuncFacts::build(func, &reached);
        let is_std = is_std_item(item, std_crate_ids);
        (
            host_delegated,
            ActiveFunc {
                name,
                func,
                interns,
                facts,
                is_std,
            },
        )
    });

    let mut active_funcs = Vec::with_capacity(built.len());
    let mut host_delegated_funcs = Vec::new();
    for (host_delegated, af) in built {
        if host_delegated {
            host_delegated_funcs.push(af);
        } else {
            active_funcs.push(af);
        }
    }
    (active_funcs, host_delegated_funcs)
}

fn merge_sorted_active_funcs<'a>(
    primary: Vec<ActiveFunc<'a>>,
    secondary: Vec<ActiveFunc<'a>>,
) -> Vec<ActiveFunc<'a>> {
    if secondary.is_empty() {
        return primary;
    }
    let mut merged = Vec::with_capacity(primary.len() + secondary.len());
    let mut a = primary.into_iter().peekable();
    let mut b = secondary.into_iter().peekable();
    while let (Some(pa), Some(pb)) = (a.peek(), b.peek()) {
        if pa.name <= pb.name {
            merged.push(a.next().expect("peeked primary element"));
        } else {
            merged.push(b.next().expect("peeked secondary element"));
        }
    }
    merged.extend(a);
    merged.extend(b);
    merged
}

fn is_std_item(item: &LinkItem, std_crate_ids: &BTreeSet<u64>) -> bool {
    item.crate_name == "core"
        || item.crate_name == "alloc"
        || item
            .jir
            .body()
            .is_some_and(|b| std_crate_ids.contains(&b.item().definition.crate_id))
}

fn is_std_alignment_helper(name: &JsName, is_std: bool) -> bool {
    if !is_std {
        return false;
    }
    let s = name.as_str();
    s.contains("align_offset") || s.contains("align_to")
}

fn is_const_str_ref(table: &TypeTable, ty: TypeId) -> bool {
    value::is_const_str_ptr(table, ty)
}

fn is_owned_string(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(table.peeled(ty))
        .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
}

fn is_string_or_ref_string(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let inner = if let Some(TypeKind::Reference { pointee, .. }) = value::kind(table, peeled) {
        table.peeled(*pointee)
    } else {
        peeled
    };
    table
        .get(inner)
        .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
}

#[cfg(test)]
mod probe_tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use crate::jir::decline::Decline;
    use mires_jir_ssa::repr::{
        Carrier, Func, Op, OpKind, RBlock, RCallee, RTerm, ValueDef, ValueId,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{
        AllocatorProvider, ItemKind, ItemMap, LinkJir, Linkage, OptimizationInfo,
    };
    use mires_object::jir::interns::{Interns, StrId};
    use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree,
        DefinitionId, FnBody, ItemId, Signature,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeId, TypeKind,
        TypeTable,
    };

    use crate::item::{JsName, LinkItem};

    use super::{
        analyze_plan_with_mode, probe_fat_str_witness, StrProvenanceMode, StrProvenancePlan,
    };

    const CORE_CRATE_ID: u64 = 1;
    const USER_CRATE_ID: u64 = 99;

    struct ItemSpec<'a> {
        name: &'a str,
        crate_name: &'a str,
        crate_id: u64,
        local_hash: u64,
        linkage: Linkage,
        refs: &'a [&'a str],
    }

    impl<'a> ItemSpec<'a> {
        fn user(name: &'a str, local_hash: u64) -> Self {
            Self {
                name,
                crate_name: "user",
                crate_id: USER_CRATE_ID,
                local_hash,
                linkage: Linkage::internal(),
                refs: &[],
            }
        }

        fn core(name: &'a str, local_hash: u64) -> Self {
            Self {
                name,
                crate_name: "core",
                crate_id: CORE_CRATE_ID,
                local_hash,
                linkage: Linkage::internal(),
                refs: &[],
            }
        }

        fn exported(mut self) -> Self {
            self.linkage = Linkage::exported(JsName::new(self.name.to_owned()));
            self
        }

        fn refs(mut self, refs: &'a [&'a str]) -> Self {
            self.refs = refs;
            self
        }
    }

    struct ProbeFixture {
        interns: Interns,
        usize_ty: TypeId,
        unit_ty: TypeId,
        ref_str_ty: TypeId,
        ref_slice_u8_ty: TypeId,
        ptr_u8_ty: TypeId,
    }

    fn make_desc(
        id: u128,
        kind: TypeKind,
        size: Option<u64>,
        int: Option<(bool, u32)>,
        pointer_form: Option<PointerForm>,
    ) -> TypeDescriptor {
        let id = TypeId(id);
        let align = NonZeroU64::new(size.unwrap_or(1).max(1)).expect("non-zero alignment");
        let layout = match size {
            Some(sz) => LayoutFacts::sized(sz, align),
            None => LayoutFacts::unsized_layout(0, align),
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout,
            js: JsFacts {
                byte_element: matches!(int, Some((false, 8))),
                shape: match (int, pointer_form) {
                    (Some((signed, bits)), None) => {
                        mires_object::jir::types::JsShape::Int(IntFacts {
                            signed,
                            width: IntWidth::from_bits(bits).expect("supported integer width"),
                        })
                    }
                    (None, Some(form)) => mires_object::jir::types::JsShape::Pointer(form),
                    (None, None) => mires_object::jir::types::JsShape::Plain,
                    (Some(_), Some(_)) => {
                        unreachable!("type cannot be both integer and pointer")
                    }
                },
                ..JsFacts::plain(id)
            },
        }
    }

    impl ProbeFixture {
        fn new() -> Self {
            let mut interns = Interns::new();
            let u8_ty = TypeId(0);
            let usize_ty = TypeId(1);
            let unit_ty = TypeId(2);
            let str_ty = TypeId(3);
            let ref_str_ty = TypeId(4);
            let slice_u8_ty = TypeId(5);
            let ref_slice_u8_ty = TypeId(6);
            let ptr_u8_ty = TypeId(7);

            let mut types = TypeTable::new();
            types.insert(make_desc(
                0,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                Some(1),
                Some((false, 8)),
                None,
            ));
            types.insert(make_desc(
                1,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                Some(4),
                Some((false, 32)),
                None,
            ));
            types.insert(make_desc(
                2,
                TypeKind::Tuple(Vec::new()),
                Some(0),
                None,
                None,
            ));
            types.insert(make_desc(3, TypeKind::Str, None, None, None));
            types.insert(make_desc(
                4,
                TypeKind::Reference {
                    pointee: str_ty,
                    mutable: false,
                },
                Some(8),
                None,
                Some(PointerForm::Str),
            ));
            types.insert(make_desc(5, TypeKind::Slice(u8_ty), None, None, None));
            types.insert(make_desc(
                6,
                TypeKind::Reference {
                    pointee: slice_u8_ty,
                    mutable: false,
                },
                Some(8),
                None,
                Some(PointerForm::FatSlice),
            ));
            types.insert(make_desc(
                7,
                TypeKind::RawPointer {
                    pointee: u8_ty,
                    mutable: false,
                },
                Some(4),
                None,
                Some(PointerForm::Slot),
            ));
            interns.types = types;
            Self {
                interns,
                usize_ty,
                unit_ty,
                ref_str_ty,
                ref_slice_u8_ty,
                ptr_u8_ty,
            }
        }

        fn make_item(&self, spec: ItemSpec<'_>, func: Func) -> (JsName, LinkItem, Func) {
            let js_name = JsName::new(spec.name.to_owned());
            let ref_set: BTreeSet<JsName> = spec
                .refs
                .iter()
                .map(|r| JsName::new((*r).to_owned()))
                .collect();
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: spec.crate_id,
                        local_hash: spec.local_hash,
                    },
                    instantiation: 1,
                },
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(body.item()))
                .with_linkage(spec.linkage.clone());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                OriginTable::empty(StrId(0)),
                Arc::new(self.interns.clone()),
            );
            let item = LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: ref_set,
                zombies: Vec::new(),
                linkage: spec.linkage,
                debug_path: format!("{}::{}", spec.crate_name, spec.name),
                crate_name: spec.crate_name.to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Default,
                jir,
            };
            (js_name, item, func)
        }

        fn make_as_bytes_fn(&self, local_hash: u64) -> Func {
            make_func(
                CORE_CRATE_ID,
                local_hash,
                vec![self.ref_str_ty],
                self.ref_slice_u8_ty,
                vec![self.ref_slice_u8_ty],
                vec![op(
                    Some(1),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: self.ref_str_ty,
                        to: self.ref_slice_u8_ty,
                    },
                )],
                RTerm::Return(Some(ValueId(1))),
            )
        }

        fn make_u8_slice_solo_sink_fn(&self, local_hash: u64) -> Func {
            make_func(
                USER_CRATE_ID,
                local_hash,
                vec![self.ref_slice_u8_ty],
                self.usize_ty,
                vec![self.ptr_u8_ty, self.usize_ty, self.usize_ty, self.usize_ty],
                vec![
                    op(
                        Some(1),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: self.ref_slice_u8_ty,
                            to: self.ptr_u8_ty,
                        },
                    ),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(1),
                            from: self.ptr_u8_ty,
                            to: self.usize_ty,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 1,
                            width: IntWidth::W32,
                        }),
                    ),
                    op(
                        Some(4),
                        OpKind::Binary {
                            op: BinaryOp::Add,
                            l: ValueId(2),
                            r: ValueId(3),
                            ty: self.usize_ty,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(4))),
            )
        }

        fn make_u8_slice_pair_sink_fn(&self, local_hash: u64) -> Func {
            make_func(
                USER_CRATE_ID,
                local_hash,
                vec![self.ref_slice_u8_ty, self.ref_slice_u8_ty],
                self.usize_ty,
                vec![
                    self.ptr_u8_ty,
                    self.ptr_u8_ty,
                    self.usize_ty,
                    self.usize_ty,
                    self.usize_ty,
                ],
                vec![
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: self.ref_slice_u8_ty,
                            to: self.ptr_u8_ty,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: self.ref_slice_u8_ty,
                            to: self.ptr_u8_ty,
                        },
                    ),
                    op(
                        Some(4),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(2),
                            from: self.ptr_u8_ty,
                            to: self.usize_ty,
                        },
                    ),
                    op(
                        Some(5),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(3),
                            from: self.ptr_u8_ty,
                            to: self.usize_ty,
                        },
                    ),
                    op(
                        Some(6),
                        OpKind::Binary {
                            op: BinaryOp::Sub,
                            l: ValueId(5),
                            r: ValueId(4),
                            ty: self.usize_ty,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(6))),
            )
        }
    }

    fn make_func(
        crate_id: u64,
        local_hash: u64,
        param_tys: Vec<TypeId>,
        result_ty: TypeId,
        extra_tys: Vec<TypeId>,
        ops: Vec<Op>,
        term: RTerm,
    ) -> Func {
        let mut values = Vec::with_capacity(param_tys.len() + extra_tys.len());
        let mut params = Vec::with_capacity(param_tys.len());
        for ty in &param_tys {
            let id = ValueId(values.len() as u32);
            params.push(id);
            values.push(ValueDef {
                ty: *ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
        }
        for ty in extra_tys {
            values.push(ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
        }
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id,
                    local_hash,
                },
                instantiation: 1,
            },
            sig: Signature {
                abi: AbiSignature::default(),
                arguments: param_tys,
                result: result_ty,
            },
            values: IndexVec::from(values),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params,
                plain_ops: ops,
                term,
            }]),
        }
    }

    fn op(result: Option<u32>, kind: OpKind) -> Op {
        Op {
            result: result.map(ValueId),
            origin: OriginId(0),
            kind,
        }
    }

    fn direct_call(
        result: Option<u32>,
        crate_id: u64,
        local_hash: u64,
        link_name: StrId,
        args: Vec<ValueId>,
    ) -> Op {
        op(
            result,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id,
                            local_hash,
                        },
                        instantiation: 1,
                    },
                    link_name,
                },
                args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        )
    }

    #[test]
    fn probe_fat_str_witness_finds_caller_of_u8_slice_sink() {
        let mut fb = ProbeFixture::new();
        let decoy_sym = fb.interns.intern_str("decoy_sink");
        let caller_sym = fb.interns.intern_str("str_caller");
        let as_bytes_sym = fb.interns.intern_str("core_str_as_bytes");
        let sink_sym = fb.interns.intern_str("u8_slice_sink");
        let undecoded_sym = fb.interns.intern_str("unrelated_undecoded");

        // `main(s: &str, buf: &[u8])`: calls decoy `&[u8]` sink first, then `str_caller(s)`.
        let main_fn = make_func(
            USER_CRATE_ID,
            1,
            vec![fb.ref_str_ty, fb.ref_slice_u8_ty],
            fb.usize_ty,
            vec![fb.usize_ty, fb.usize_ty],
            vec![
                direct_call(Some(2), USER_CRATE_ID, 2, decoy_sym, vec![ValueId(1)]),
                direct_call(Some(3), USER_CRATE_ID, 3, caller_sym, vec![ValueId(0)]),
            ],
            RTerm::Return(Some(ValueId(3))),
        );
        let decoy_fn = fb.make_u8_slice_solo_sink_fn(2);
        // `str_caller(s: &str)` converts `&str -> &[u8]` via `core_str_as_bytes`, passes it to
        // `&[u8]` sink `u8_slice_sink`, and also calls an undecoded helper (forcing `str_caller`
        // into `other_active` so monotone callee-summary detection is verified).
        let caller_fn = make_func(
            USER_CRATE_ID,
            3,
            vec![fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.ref_slice_u8_ty, fb.usize_ty, fb.unit_ty],
            vec![
                direct_call(Some(1), CORE_CRATE_ID, 4, as_bytes_sym, vec![ValueId(0)]),
                direct_call(Some(2), USER_CRATE_ID, 5, sink_sym, vec![ValueId(1)]),
                direct_call(Some(3), USER_CRATE_ID, 6, undecoded_sym, vec![]),
            ],
            RTerm::Return(Some(ValueId(2))),
        );
        let as_bytes_fn = fb.make_as_bytes_fn(4);
        let u8_sink_fn = fb.make_u8_slice_solo_sink_fn(5);
        let undecoded_fn = make_func(
            USER_CRATE_ID,
            6,
            vec![],
            fb.unit_ty,
            vec![],
            vec![],
            RTerm::Return(None),
        );

        let (main_k, main_it, main_f) = fb.make_item(
            ItemSpec::user("main", 1)
                .exported()
                .refs(&["decoy_sink", "str_caller"]),
            main_fn,
        );
        let (decoy_k, decoy_it, decoy_f) = fb.make_item(ItemSpec::user("decoy_sink", 2), decoy_fn);
        let (caller_k, caller_it, caller_f) = fb.make_item(
            ItemSpec::user("str_caller", 3).refs(&[
                "core_str_as_bytes",
                "u8_slice_sink",
                "unrelated_undecoded",
            ]),
            caller_fn,
        );
        let (as_bytes_k, as_bytes_it, as_bytes_f) =
            fb.make_item(ItemSpec::core("core_str_as_bytes", 4), as_bytes_fn);
        let (sink_k, sink_it, sink_f) =
            fb.make_item(ItemSpec::user("u8_slice_sink", 5), u8_sink_fn);
        let (undec_k, undec_it, undec_f) =
            fb.make_item(ItemSpec::user("unrelated_undecoded", 6), undecoded_fn);

        let mut table = BTreeMap::new();
        table.insert(main_k.clone(), main_it);
        table.insert(decoy_k.clone(), decoy_it);
        table.insert(caller_k.clone(), caller_it);
        table.insert(as_bytes_k.clone(), as_bytes_it);
        table.insert(sink_k.clone(), sink_it);
        table.insert(undec_k.clone(), undec_it);

        let mut probe_funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        probe_funcs.insert(main_k, Ok(main_f));
        probe_funcs.insert(decoy_k.clone(), Ok(decoy_f));
        probe_funcs.insert(caller_k.clone(), Ok(caller_f));
        probe_funcs.insert(as_bytes_k.clone(), Ok(as_bytes_f));
        probe_funcs.insert(sink_k.clone(), Ok(sink_f));

        let complete_candidates: BTreeSet<JsName> =
            [decoy_k.clone(), as_bytes_k.clone(), sink_k.clone()]
                .into_iter()
                .collect();
        let s2_std_ids: BTreeSet<u64> = [CORE_CRATE_ID].into_iter().collect();

        let witnesses =
            probe_fat_str_witness(&table, &probe_funcs, &complete_candidates, &[], &s2_std_ids)
                .expect("caller of &[u8] provenance sink must produce a verified fat_str witness");
        assert_eq!(witnesses.len(), 1);
        let w = &witnesses[0];
        assert!(w.contains(&caller_k), "witness must contain caller C");
        assert!(w.contains(&sink_k), "witness must contain &[u8] sink S");
        assert!(
            w.contains(&as_bytes_k),
            "witness must contain return-flow helper core::str::as_bytes"
        );
        assert!(
            !w.contains(&decoy_k) && !w.contains(&undec_k),
            "witness must stay minimal and exclude decoy/undecoded functions: {w:?}"
        );

        // Cross-check soundness against full whole-program `analyze_plan_with_mode`.
        let mut full_funcs = probe_funcs;
        full_funcs.insert(undec_k, Ok(undec_f));
        let full_plan = analyze_plan_with_mode(
            &table,
            &full_funcs,
            &BTreeMap::new(),
            &[],
            StrProvenanceMode::Auto,
        );
        assert!(
            full_plan.is_fat(),
            "full analyze_plan must agree with probe_fat_str_witness"
        );
    }

    #[test]
    fn probe_fat_str_witness_finds_pair_caller_of_u8_slice_sink() {
        let mut fb = ProbeFixture::new();
        let caller_sym = fb.interns.intern_str("pair_caller");
        let as_bytes_sym = fb.interns.intern_str("core_str_as_bytes");
        let pair_sink_sym = fb.interns.intern_str("u8_pair_sink");
        let undecoded_sym = fb.interns.intern_str("unrelated_undecoded");

        let main_fn = make_func(
            USER_CRATE_ID,
            1,
            vec![fb.ref_str_ty, fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.usize_ty],
            vec![direct_call(
                Some(2),
                USER_CRATE_ID,
                2,
                caller_sym,
                vec![ValueId(0), ValueId(1)],
            )],
            RTerm::Return(Some(ValueId(2))),
        );
        let caller_fn = make_func(
            USER_CRATE_ID,
            2,
            vec![fb.ref_str_ty, fb.ref_str_ty],
            fb.usize_ty,
            vec![
                fb.ref_slice_u8_ty,
                fb.ref_slice_u8_ty,
                fb.usize_ty,
                fb.unit_ty,
            ],
            vec![
                direct_call(Some(2), CORE_CRATE_ID, 3, as_bytes_sym, vec![ValueId(0)]),
                direct_call(Some(3), CORE_CRATE_ID, 3, as_bytes_sym, vec![ValueId(1)]),
                direct_call(
                    Some(4),
                    USER_CRATE_ID,
                    4,
                    pair_sink_sym,
                    vec![ValueId(2), ValueId(3)],
                ),
                direct_call(Some(5), USER_CRATE_ID, 5, undecoded_sym, vec![]),
            ],
            RTerm::Return(Some(ValueId(4))),
        );
        let as_bytes_fn = fb.make_as_bytes_fn(3);
        let pair_sink_fn = fb.make_u8_slice_pair_sink_fn(4);
        let undecoded_fn = make_func(
            USER_CRATE_ID,
            5,
            vec![],
            fb.unit_ty,
            vec![],
            vec![],
            RTerm::Return(None),
        );

        let (main_k, main_it, main_f) = fb.make_item(
            ItemSpec::user("main", 1).exported().refs(&["pair_caller"]),
            main_fn,
        );
        let (caller_k, caller_it, caller_f) = fb.make_item(
            ItemSpec::user("pair_caller", 2).refs(&[
                "core_str_as_bytes",
                "u8_pair_sink",
                "unrelated_undecoded",
            ]),
            caller_fn,
        );
        let (as_bytes_k, as_bytes_it, as_bytes_f) =
            fb.make_item(ItemSpec::core("core_str_as_bytes", 3), as_bytes_fn);
        let (sink_k, sink_it, sink_f) =
            fb.make_item(ItemSpec::user("u8_pair_sink", 4), pair_sink_fn);
        let (undec_k, undec_it, undec_f) =
            fb.make_item(ItemSpec::user("unrelated_undecoded", 5), undecoded_fn);

        let mut table = BTreeMap::new();
        table.insert(main_k.clone(), main_it);
        table.insert(caller_k.clone(), caller_it);
        table.insert(as_bytes_k.clone(), as_bytes_it);
        table.insert(sink_k.clone(), sink_it);
        table.insert(undec_k.clone(), undec_it);

        let mut probe_funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        probe_funcs.insert(main_k, Ok(main_f));
        probe_funcs.insert(caller_k.clone(), Ok(caller_f));
        probe_funcs.insert(as_bytes_k.clone(), Ok(as_bytes_f));
        probe_funcs.insert(sink_k.clone(), Ok(sink_f));

        let complete_candidates: BTreeSet<JsName> =
            [as_bytes_k.clone(), sink_k.clone()].into_iter().collect();
        let s2_std_ids: BTreeSet<u64> = [CORE_CRATE_ID].into_iter().collect();

        let witnesses = probe_fat_str_witness(
            &table,
            &probe_funcs,
            &complete_candidates,
            &[],
            &s2_std_ids,
        )
        .expect("caller passing two distinct str::as_bytes() slices into &[u8] pair sink must prove fat_str");
        let w = &witnesses[0];
        assert!(w.contains(&caller_k));
        assert!(w.contains(&sink_k));
        assert!(w.contains(&as_bytes_k));

        let mut full_funcs = probe_funcs;
        full_funcs.insert(undec_k, Ok(undec_f));
        assert!(analyze_plan_with_mode(
            &table,
            &full_funcs,
            &BTreeMap::new(),
            &[],
            StrProvenanceMode::Auto
        )
        .is_fat());
    }

    #[test]
    fn probe_fat_str_witness_fails_closed_on_non_str_sinks() {
        let mut fb = ProbeFixture::new();
        let slice_sink_sym = fb.interns.intern_str("decoy_slice_sink");
        let raw_sink_sym = fb.interns.intern_str("decoy_raw_sink");
        let same_origin_sym = fb.interns.intern_str("same_origin_caller");
        let as_bytes_sym = fb.interns.intern_str("core_str_as_bytes");
        let opaque_sym = fb.interns.intern_str("opaque_passthrough");
        let non_monotone_sym = fb.interns.intern_str("non_monotone_caller");

        // 1. Decoy `&[u8]` and `*const u8` sinks called ONLY on non-`&str` inputs, plus a
        //    same-origin `str::as_bytes()` pair cancellation (`decoy_slice_sink(b, b)`).
        let main_fn = make_func(
            USER_CRATE_ID,
            1,
            vec![
                fb.ref_str_ty,
                fb.ref_slice_u8_ty,
                fb.ref_slice_u8_ty,
                fb.ptr_u8_ty,
            ],
            fb.usize_ty,
            vec![fb.usize_ty, fb.usize_ty, fb.usize_ty, fb.usize_ty],
            vec![
                direct_call(
                    Some(4),
                    USER_CRATE_ID,
                    2,
                    slice_sink_sym,
                    vec![ValueId(1), ValueId(2)],
                ),
                direct_call(Some(5), USER_CRATE_ID, 3, raw_sink_sym, vec![ValueId(3)]),
                direct_call(Some(6), USER_CRATE_ID, 4, same_origin_sym, vec![ValueId(0)]),
                direct_call(
                    Some(7),
                    USER_CRATE_ID,
                    6,
                    non_monotone_sym,
                    vec![ValueId(0)],
                ),
            ],
            RTerm::Return(Some(ValueId(4))),
        );
        let slice_sink_fn = fb.make_u8_slice_pair_sink_fn(2);
        let raw_sink_fn = make_func(
            USER_CRATE_ID,
            3,
            vec![fb.ptr_u8_ty],
            fb.usize_ty,
            vec![fb.usize_ty, fb.usize_ty, fb.usize_ty],
            vec![
                op(
                    Some(1),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(0),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(2),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                ),
                op(
                    Some(3),
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: ValueId(1),
                        r: ValueId(2),
                        ty: fb.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(3))),
        );
        let same_origin_fn = make_func(
            USER_CRATE_ID,
            4,
            vec![fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.ref_slice_u8_ty, fb.usize_ty],
            vec![
                direct_call(Some(1), CORE_CRATE_ID, 5, as_bytes_sym, vec![ValueId(0)]),
                direct_call(
                    Some(2),
                    USER_CRATE_ID,
                    2,
                    slice_sink_sym,
                    vec![ValueId(1), ValueId(1)],
                ),
            ],
            RTerm::Return(Some(ValueId(2))),
        );
        let as_bytes_fn = fb.make_as_bytes_fn(5);
        // `non_monotone_caller(s)` calls `decoy_slice_sink(b, opaque_passthrough(b))` where
        // `opaque_passthrough` is undecoded in `probe_funcs` (it actually returns `b` unchanged,
        // so full analysis cancels the pair!). The probe MUST fail closed (`None`).
        let non_monotone_fn = make_func(
            USER_CRATE_ID,
            6,
            vec![fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.ref_slice_u8_ty, fb.ref_slice_u8_ty, fb.usize_ty],
            vec![
                direct_call(Some(1), CORE_CRATE_ID, 5, as_bytes_sym, vec![ValueId(0)]),
                direct_call(Some(2), USER_CRATE_ID, 7, opaque_sym, vec![ValueId(1)]),
                direct_call(
                    Some(3),
                    USER_CRATE_ID,
                    2,
                    slice_sink_sym,
                    vec![ValueId(1), ValueId(2)],
                ),
            ],
            RTerm::Return(Some(ValueId(3))),
        );
        let opaque_fn = make_func(
            USER_CRATE_ID,
            7,
            vec![fb.ref_slice_u8_ty],
            fb.ref_slice_u8_ty,
            vec![],
            vec![],
            RTerm::Return(Some(ValueId(0))),
        );

        let (main_k, main_it, main_f) = fb.make_item(
            ItemSpec::user("main", 1).exported().refs(&[
                "decoy_slice_sink",
                "decoy_raw_sink",
                "same_origin_caller",
                "non_monotone_caller",
            ]),
            main_fn,
        );
        let (slice_sink_k, slice_sink_it, slice_sink_f) =
            fb.make_item(ItemSpec::user("decoy_slice_sink", 2), slice_sink_fn);
        let (raw_sink_k, raw_sink_it, raw_sink_f) =
            fb.make_item(ItemSpec::user("decoy_raw_sink", 3), raw_sink_fn);
        let (same_k, same_it, same_f) = fb.make_item(
            ItemSpec::user("same_origin_caller", 4)
                .refs(&["core_str_as_bytes", "decoy_slice_sink"]),
            same_origin_fn,
        );
        let (as_bytes_k, as_bytes_it, as_bytes_f) =
            fb.make_item(ItemSpec::core("core_str_as_bytes", 5), as_bytes_fn);
        let (non_mono_k, non_mono_it, non_mono_f) = fb.make_item(
            ItemSpec::user("non_monotone_caller", 6).refs(&[
                "core_str_as_bytes",
                "opaque_passthrough",
                "decoy_slice_sink",
            ]),
            non_monotone_fn,
        );
        let (opaque_k, opaque_it, opaque_f) =
            fb.make_item(ItemSpec::user("opaque_passthrough", 7), opaque_fn);

        let mut table = BTreeMap::new();
        table.insert(main_k.clone(), main_it);
        table.insert(slice_sink_k.clone(), slice_sink_it);
        table.insert(raw_sink_k.clone(), raw_sink_it);
        table.insert(same_k.clone(), same_it);
        table.insert(as_bytes_k.clone(), as_bytes_it);
        table.insert(non_mono_k.clone(), non_mono_it);
        table.insert(opaque_k.clone(), opaque_it);

        let mut probe_funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        probe_funcs.insert(main_k, Ok(main_f));
        probe_funcs.insert(slice_sink_k.clone(), Ok(slice_sink_f));
        probe_funcs.insert(raw_sink_k.clone(), Ok(raw_sink_f));
        probe_funcs.insert(same_k, Ok(same_f));
        probe_funcs.insert(as_bytes_k.clone(), Ok(as_bytes_f));
        probe_funcs.insert(non_mono_k, Ok(non_mono_f));

        let complete_candidates: BTreeSet<JsName> =
            [slice_sink_k, raw_sink_k, as_bytes_k].into_iter().collect();
        let s2_std_ids: BTreeSet<u64> = [CORE_CRATE_ID].into_iter().collect();

        assert_eq!(
            probe_fat_str_witness(
                &table,
                &probe_funcs,
                &complete_candidates,
                &[],
                &s2_std_ids,
            ),
            None,
            "non-&str sinks, same-origin cancellations, and undecoded passthrough pairs must fail closed"
        );

        // Full analysis confirms the program truly stays `Primitive` (`fat_str = false`).
        let mut full_funcs = probe_funcs;
        full_funcs.insert(opaque_k, Ok(opaque_f));
        assert_eq!(
            analyze_plan_with_mode(
                &table,
                &full_funcs,
                &BTreeMap::new(),
                &[],
                StrProvenanceMode::Auto
            ),
            StrProvenancePlan::Primitive
        );
    }

    #[test]
    fn probe_fat_str_witness_bypasses_undecoded_diverging_callee_and_pins_it() {
        use mires_object::jir::summary::{ThinFlags, ThinSummary};
        use mires_object::jir::InlineHint;

        let mut fb = ProbeFixture::new();
        let caller_sym = fb.interns.intern_str("str_caller");
        let as_bytes_sym = fb.interns.intern_str("core_str_as_bytes");
        let sink_sym = fb.interns.intern_str("u8_sink_with_assert");
        let panic_sym = fb.interns.intern_str("core_panic_stub");

        let main_fn = make_func(
            USER_CRATE_ID,
            1,
            vec![fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.usize_ty],
            vec![direct_call(
                Some(1),
                USER_CRATE_ID,
                2,
                caller_sym,
                vec![ValueId(0)],
            )],
            RTerm::Return(Some(ValueId(1))),
        );
        let caller_fn = make_func(
            USER_CRATE_ID,
            2,
            vec![fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.ref_slice_u8_ty, fb.usize_ty],
            vec![
                direct_call(Some(1), CORE_CRATE_ID, 3, as_bytes_sym, vec![ValueId(0)]),
                direct_call(Some(2), USER_CRATE_ID, 4, sink_sym, vec![ValueId(1)]),
            ],
            RTerm::Return(Some(ValueId(2))),
        );
        let as_bytes_fn = fb.make_as_bytes_fn(3);
        let sink_with_assert_fn = make_func(
            USER_CRATE_ID,
            4,
            vec![fb.ref_slice_u8_ty],
            fb.usize_ty,
            vec![fb.unit_ty, fb.ptr_u8_ty, fb.usize_ty],
            vec![
                direct_call(Some(1), CORE_CRATE_ID, 5, panic_sym, vec![]),
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: fb.ref_slice_u8_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(2),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(3))),
        );
        let panic_fn = make_func(
            CORE_CRATE_ID,
            5,
            vec![],
            fb.unit_ty,
            vec![],
            vec![],
            RTerm::Throw(None),
        );

        let (main_k, main_it, main_f) = fb.make_item(
            ItemSpec::user("main", 1).exported().refs(&["str_caller"]),
            main_fn,
        );
        let (caller_k, caller_it, caller_f) = fb.make_item(
            ItemSpec::user("str_caller", 2).refs(&["core_str_as_bytes", "u8_sink_with_assert"]),
            caller_fn,
        );
        let (as_bytes_k, as_bytes_it, as_bytes_f) =
            fb.make_item(ItemSpec::core("core_str_as_bytes", 3), as_bytes_fn);
        let (sink_k, sink_it, sink_f) = fb.make_item(
            ItemSpec::user("u8_sink_with_assert", 4).refs(&["core_panic_stub"]),
            sink_with_assert_fn,
        );
        let (panic_k, mut panic_it, _panic_f) =
            fb.make_item(ItemSpec::core("core_panic_stub", 5), panic_fn);

        let mut panic_thin = ThinSummary::new(
            ThinFlags::IS_DIVERGING,
            16,
            mires_object::jir::summary::ThinSummaryKind::Function(
                mires_object::jir::summary::ThinFnSummary {
                    inline_hint: InlineHint::Never,
                    block_count: 1,
                    op_count: 1,
                    param_count: 0,
                    call_edges: Vec::new(),
                    dyn_disqualified_traits: Vec::new(),
                    enum_escape_types: Vec::new(),
                    drop_glue_ty: None,
                },
            ),
        );
        let panic_summary_div = panic_it
            .jir
            .summary()
            .cloned()
            .expect("summary")
            .with_thin(Some(panic_thin.clone()));
        let _ = panic_it.jir.replace_summary(panic_summary_div);

        let mut table = BTreeMap::new();
        table.insert(main_k.clone(), main_it);
        table.insert(caller_k.clone(), caller_it);
        table.insert(as_bytes_k.clone(), as_bytes_it);
        table.insert(sink_k.clone(), sink_it);
        table.insert(panic_k.clone(), panic_it);

        // `core_panic_stub` is deliberately NOT in `probe_funcs` (undecoded diverging panic path).
        let mut probe_funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        probe_funcs.insert(main_k, Ok(main_f));
        probe_funcs.insert(caller_k.clone(), Ok(caller_f));
        probe_funcs.insert(as_bytes_k.clone(), Ok(as_bytes_f));
        probe_funcs.insert(sink_k.clone(), Ok(sink_f));

        let complete_candidates: BTreeSet<JsName> =
            [sink_k.clone(), as_bytes_k.clone()].into_iter().collect();
        let s2_std_ids: BTreeSet<u64> = [CORE_CRATE_ID].into_iter().collect();

        let witnesses =
            probe_fat_str_witness(&table, &probe_funcs, &complete_candidates, &[], &s2_std_ids)
                .expect("undecoded IS_DIVERGING callee must still allow monotone witness proof");
        assert_eq!(witnesses.len(), 1);
        assert!(witnesses[0].contains(&caller_k));
        assert!(witnesses[0].contains(&sink_k));
        assert!(witnesses[0].contains(&as_bytes_k));
        assert!(
            witnesses[0].contains(&panic_k),
            "immediate IS_DIVERGING callee must be pinned in the witness set: {:?}",
            witnesses[0]
        );

        // Fail-closed check: clearing `IS_DIVERGING` on the undecoded callee rejects the witness.
        panic_thin.flags = ThinFlags::EMPTY;
        if let Some(p_item) = table.get_mut(&panic_k) {
            let summary = p_item
                .jir
                .summary()
                .cloned()
                .expect("summary")
                .with_thin(Some(panic_thin));
            let _ = p_item.jir.replace_summary(summary);
        }
        assert_eq!(
            probe_fat_str_witness(&table, &probe_funcs, &complete_candidates, &[], &s2_std_ids,),
            None,
            "undecoded non-diverging callee must fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "pins P0-6 multi_leaf_cone expansion under FatDecoupled incremental snapshot verification"
    )]
    fn incremental_snapshot_fails_closed_when_changed_fn_newly_enters_multi_leaf_cone() {
        use super::{
            analyze_plan_with_witnesses_and_snapshot, try_verify_incremental_snapshot,
            StrProvItemFlags,
        };
        use mires_jir_ssa::repr::Root;
        use mires_object::jir::semantic::{DirectItemRef, DropGlue, StandardOperation};
        use mires_object::jir::types::AdtKind;

        let mut fb = ProbeFixture::new();
        let string_ty = TypeId(700);
        let ref_string_ty = TypeId(701);
        let align4 = NonZeroU64::new(4).expect("align 4");
        let s_string = fb.interns.intern_str("String");
        fb.interns.types.insert(TypeDescriptor {
            id: string_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: CORE_CRATE_ID,
                    local_hash: 700,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_string,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::String,
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: JsFacts::plain(string_ty),
        });
        fb.interns.types.insert(make_desc(
            ref_string_ty.0,
            TypeKind::Reference {
                pointee: string_ty,
                mutable: false,
            },
            Some(4),
            None,
            Some(PointerForm::Thin),
        ));

        let mid_sym = fb.interns.intern_str("mid_fn");
        let cone_sym = fb.interns.intern_str("cone_trigger");
        let as_bytes_sym = fb.interns.intern_str("core_str_as_bytes");
        let str_as_str_sym = fb.interns.intern_str("alloc_string_as_str");
        let lit_sym = fb.interns.intern_str("static_lit");

        // `cone_trigger(a: &str, b: &str) -> usize`: 2 `&str` params + relative pointer offset
        // (`as usize` difference between `a` and `b`) so it triggers `FatDecoupled` and enters
        // `multi_leaf_cone` (`IN_MULTI_LEAF_CONE = true`) without observing owned `String` when
        // called only with static literals.
        let cone_fn = make_func(
            USER_CRATE_ID,
            3,
            vec![fb.ref_str_ty, fb.ref_str_ty],
            fb.usize_ty,
            vec![
                fb.ref_slice_u8_ty,
                fb.ref_slice_u8_ty,
                fb.ptr_u8_ty,
                fb.ptr_u8_ty,
                fb.usize_ty,
                fb.usize_ty,
                fb.usize_ty,
            ],
            vec![
                direct_call(Some(2), CORE_CRATE_ID, 4, as_bytes_sym, vec![ValueId(0)]),
                direct_call(Some(3), CORE_CRATE_ID, 4, as_bytes_sym, vec![ValueId(1)]),
                op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: fb.ref_slice_u8_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(3),
                        from: fb.ref_slice_u8_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(6),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(4),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(7),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(5),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(8),
                    OpKind::Binary {
                        op: mires_object::jir::semantic::BinaryOp::Sub,
                        l: ValueId(6),
                        r: ValueId(7),
                        ty: fb.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(8))),
        );
        let as_bytes_fn = fb.make_as_bytes_fn(4);

        // `mid_fn` BEFORE edit: takes two `&str` params, references `cone_trigger` via a
        // non-`Call` `DropGlue::Direct` ref (so `reach_sig` already contains `cone_trigger` and
        // `fn_ptrs` is empty), and does NOT call `cone_trigger` -> NOT in `multi_leaf_cone`!
        let mid_before_fn = make_func(
            USER_CRATE_ID,
            2,
            vec![fb.ref_str_ty, fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.usize_ty],
            vec![
                op(
                    None,
                    OpKind::Drop {
                        root: Root::Value(ValueId(0)),
                        path: Vec::new(),
                        glue: DropGlue::Direct(DirectItemRef {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: USER_CRATE_ID,
                                    local_hash: 3,
                                },
                                instantiation: 0,
                            },
                            link_name: cone_sym,
                        }),
                    },
                ),
                op(
                    Some(2),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                ),
            ],
            RTerm::Return(Some(ValueId(2))),
        );

        // `mid_fn` AFTER edit: replaces the non-`Call` ref with a direct call to `cone_trigger`
        // passing its own `&str` params (`fs[a] == false`, `fs[b] == false`), keeping `reach_sig`
        // and `fn_ptrs` identical while newly entering `multi_leaf_cone`!
        let mid_after_fn = make_func(
            USER_CRATE_ID,
            2,
            vec![fb.ref_str_ty, fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.usize_ty],
            vec![direct_call(
                Some(2),
                USER_CRATE_ID,
                3,
                cone_sym,
                vec![ValueId(0), ValueId(1)],
            )],
            RTerm::Return(Some(ValueId(2))),
        );

        // `main(s: &String) -> usize`: passes a `from_string` `&str` into `mid_fn` and also
        // calls `cone_trigger` with static string literals so `cone_trigger` is reachable and the
        // initial plan is `FatDecoupled`.
        let main_fn = make_func(
            USER_CRATE_ID,
            1,
            vec![ref_string_ty],
            fb.usize_ty,
            vec![fb.ref_str_ty, fb.ref_str_ty, fb.usize_ty, fb.usize_ty],
            vec![
                op(
                    Some(1),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: CORE_CRATE_ID,
                                    local_hash: 5,
                                },
                                instantiation: 0,
                            },
                            link_name: str_as_str_sym,
                        },
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::StringAsStr),
                    },
                ),
                op(Some(2), OpKind::Const(ConstTree::Str(lit_sym))),
                direct_call(
                    Some(3),
                    USER_CRATE_ID,
                    2,
                    mid_sym,
                    vec![ValueId(1), ValueId(2)],
                ),
                direct_call(
                    Some(4),
                    USER_CRATE_ID,
                    3,
                    cone_sym,
                    vec![ValueId(2), ValueId(2)],
                ),
            ],
            RTerm::Return(Some(ValueId(4))),
        );

        let (main_k, main_it, main_f) = fb.make_item(
            ItemSpec::user("main", 1)
                .exported()
                .refs(&["mid_fn", "cone_trigger"]),
            main_fn,
        );
        let (mid_k, mid_it, mid_f_before) = fb.make_item(
            ItemSpec::user("mid_fn", 2).refs(&["cone_trigger"]),
            mid_before_fn,
        );
        let (cone_k, cone_it, cone_f) = fb.make_item(
            ItemSpec::user("cone_trigger", 3).refs(&["core_str_as_bytes"]),
            cone_fn,
        );
        let (as_bytes_k, as_bytes_it, as_bytes_f) =
            fb.make_item(ItemSpec::core("core_str_as_bytes", 4), as_bytes_fn);

        let table = BTreeMap::from([
            (main_k.clone(), main_it),
            (mid_k.clone(), mid_it),
            (cone_k.clone(), cone_it),
            (as_bytes_k.clone(), as_bytes_it),
        ]);
        let funcs_before: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (main_k.clone(), Ok(main_f.clone())),
            (mid_k.clone(), Ok(mid_f_before)),
            (cone_k.clone(), Ok(cone_f.clone())),
            (as_bytes_k.clone(), Ok(as_bytes_f.clone())),
        ]);

        let initial = analyze_plan_with_witnesses_and_snapshot(
            &table,
            &funcs_before,
            &BTreeMap::new(),
            &[],
            BTreeMap::new(),
        );
        assert!(
            matches!(initial.plan, StrProvenancePlan::FatDecoupled { .. }),
            "before edit, plan must be FatDecoupled: {:?}",
            initial.plan
        );
        assert!(
            initial.snapshot.reachable_records[&cone_k]
                .flags
                .has(StrProvItemFlags::IN_MULTI_LEAF_CONE),
            "cone_trigger must be in multi_leaf_cone"
        );
        assert!(
            !initial.snapshot.reachable_records[&mid_k]
                .flags
                .has(StrProvItemFlags::IN_MULTI_LEAF_CONE),
            "mid_fn must NOT yet be in multi_leaf_cone before edit"
        );

        // Full analysis after editing `mid_fn` flips to `FatCoupled` because `mid_fn` enters
        // `multi_leaf_cone` and `main` passes a `from_string` `&str` into `mid_fn`.
        let funcs_after: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (main_k, Ok(main_f)),
            (mid_k.clone(), Ok(mid_after_fn.clone())),
            (cone_k, Ok(cone_f)),
            (as_bytes_k, Ok(as_bytes_f)),
        ]);
        assert!(
            matches!(
                analyze_plan_with_mode(
                    &table,
                    &funcs_after,
                    &BTreeMap::new(),
                    &[],
                    StrProvenanceMode::Auto,
                ),
                StrProvenancePlan::FatObserved { .. }
            ),
            "full analysis after edit must flip to FatObserved"
        );

        // Incremental snapshot verification MUST fail closed (`None`) instead of keeping stale
        // `FatDecoupled` + stale `IN_MULTI_LEAF_CONE = false`.
        let changed_only: BTreeMap<JsName, Result<Func, Decline>> =
            BTreeMap::from([(mid_k.clone(), Ok(mid_after_fn))]);
        assert!(
            try_verify_incremental_snapshot(
                &table,
                &changed_only,
                &[mid_k],
                &initial.snapshot,
                BTreeMap::new(),
            )
            .is_none(),
            "try_verify_incremental_snapshot must fail closed when a changed fn newly enters multi_leaf_cone"
        );
    }
}
