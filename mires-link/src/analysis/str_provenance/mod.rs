//! Whole-program `&str` pointer/offset provenance demand analysis.
//!
//! By default, shared `&str` references lower to primitive JavaScript strings (UTF-16 in dev,
//! byte strings under `js-str=bytes`) for zero-overhead string operations and host FFI. Primitive
//! JS strings have no memory address or parent-slice offset, so slicing `"a + a"` into two `"a"`
//! subslices produces identical values.
//!
//! This analysis determines whether any reachable non-stdlib (`!core && !alloc`) function observes
//! `&str` pointer/offset provenance — e.g. `str::as_ptr() as usize - base.as_ptr() as usize`,
//! `offset_from`, `ptr::eq(a, b)` on `&str`, `(&str)::as_bytes().offset_from(&base.as_bytes())`,
//! `String::as_ptr() == s.as_str().as_ptr()`, or `&mut str -> &str` pointer identity — while
//! ignoring:
//!
//! - Internal `core`/`alloc` stdlib plumbing (`str::eq`, `str::len`, `str::chars`, `str::is_ascii`,
//!   `count_chars`, `align_offset`, `align_to`, `fmt::Display`, etc.);
//! - Pure small-alignment checks (`(ptr as usize) & mask` with `mask <= 63`, `addr % align` with
//!   power-of-two `align <= 64`) and null checks (`ptr == null` / `(ptr as usize) == 0`);
//! - Same-origin byte-slice cursor arithmetic (e.g. inlined `core::slice::Iter` or `memchr`
//!   computing `ptr == end` or `end.offset_from_unsigned(ptr)` on pointers derived from one single
//!   `s.as_bytes()` buffer, where the base address cancels out algebraically).
//!
//! When `analyze_reachable` returns `false`, the link step leaves the default primitive-string
//! lowering untouched (0% speed/size regression, byte-identical output). When it returns `true`,
//! the link step promotes `&str` to `{ $b, $o, $l }` fat slices (`PointerForm::FatSlice`) unified
//! with `&mut str` / `*const str` / `Box<str>`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::ControlFlow;
use std::sync::OnceLock;

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{Func, OpKind, RCallee, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{Body, CastKind, DefinitionId, DropGlue};
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::{AdtKind, RepresentationCandidate, TypeId, TypeKind, TypeTable};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::{
    collect_reachable_items, collect_unsize_vtables_with, intrinsic_never_uses_fallback,
    reachable_blocks,
};
use crate::analysis::reach;
use crate::analysis::std_index::{
    adt_short_name, visit_const_tree_refs, ConstTreeRef, StdCrateIndex,
};
use crate::analysis::type_escape::InternsKey;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::plan::native_types::NativeBody;

mod demand;
mod region;
mod summary;
mod taint;
#[cfg(test)]
mod tests;

pub use region::compute_fat_region;
#[cfg(test)]
pub use region::compute_fat_region_with_mode;

use demand::{
    check_multi_leaf_string_provenance, detect_func_demands, detect_func_monotone_demands,
    DemandHit,
};
use summary::{
    collect_func_summary_deps, compute_all_summaries, ActiveFunc, FuncFacts, SummaryTable,
};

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
    match std::env::var("MIRES_STR_PROVENANCE").ok().as_deref() {
        Some("fat" | "FAT" | "1" | "true") => StrProvenanceMode::Fat,
        Some("off" | "OFF" | "0" | "false") => StrProvenanceMode::Off,
        _ => StrProvenanceMode::Auto,
    }
}

fn str_prov_debug_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(
        || match std::env::var("MIRES_STR_PROV_DEBUG").ok().as_deref() {
            None | Some("" | "0") => 0,
            Some("2" | "verbose") => 2,
            Some(_) => 1,
        },
    )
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
    let (state, trigger_hits) =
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

fn analyze_plan_internal<'a, F: std::borrow::Borrow<Func>>(
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
    mode: StrProvenanceMode,
    include_host_delegated: bool,
    collect_trigger_hits: bool,
) -> (AnalysisState<'a>, Vec<(usize, Vec<DemandHit>)>) {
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
                    active_funcs: Vec::new(),
                    host_delegated_funcs: Vec::new(),
                    summaries: SummaryTable::empty(),
                },
                Vec::new(),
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
                    active_funcs: Vec::new(),
                    host_delegated_funcs: Vec::new(),
                    summaries: SummaryTable::empty(),
                },
                Vec::new(),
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
    if triggered && !string_provenance_observed {
        string_provenance_observed = check_multi_leaf_string_provenance(
            table,
            &active_funcs,
            &summaries,
            &trigger_funcs,
            &func_from_string,
        );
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
            active_funcs,
            host_delegated_funcs,
            summaries,
        },
        trigger_hits,
    )
}

fn is_diverging_thin_fn(item: &LinkItem) -> bool {
    use mires_object::jir::summary::{ItemSummary, ThinFlags, THIN_SUMMARY_FORMAT};
    item.kind == ItemKind::Fn
        && item.jir.has_body()
        && item
            .jir
            .summary()
            .and_then(ItemSummary::thin)
            .is_some_and(|t| {
                t.format == THIN_SUMMARY_FORMAT && t.flags.contains(ThinFlags::IS_DIVERGING)
            })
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
    let mut seen_interns: HashSet<InternsKey> = HashSet::new();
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
            AdtKind::Enum { variants, .. } if variants.len() == 1 => {
                Some(variants[0].fields.as_slice())
            }
            _ => None,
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
) -> BTreeMap<(TypeId, Option<DefinitionId>), &'a JsName> {
    let mut map: BTreeMap<(TypeId, Option<DefinitionId>), &'a JsName> = BTreeMap::new();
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
                    .and_then(|t| t.vtable_fact.as_ref())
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
                                _ => {}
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
                        OpKind::Drop {
                            glue: DropGlue::Direct(target),
                            ..
                        } => {
                            if let Some(s) = interns.str(target.link_name) {
                                reachable_refs.insert(s);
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
                            match value::kind(&interns.types, interns.types.peeled(*from)) {
                                Some(TypeKind::FnDef {
                                    instance: Some(d), ..
                                }) => {
                                    if let Some(s) = interns.str(d.link_name) {
                                        reachable_refs.insert(s);
                                    }
                                }
                                Some(TypeKind::Closure { .. }) => {
                                    has_closure_coercion = true;
                                }
                                _ => {}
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
                        _ => {}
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
    let inner = match value::kind(table, peeled) {
        Some(TypeKind::Reference { pointee, .. }) => table.peeled(*pointee),
        _ => peeled,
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
                int: int.map(|(signed, bits)| IntFacts {
                    signed,
                    width: IntWidth::from_bits(bits).expect("supported integer width"),
                }),
                is_indirect: false,
                needs_clone: false,
                peeled: id,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: matches!(int, Some((false, 8))),
                pointer_form,
                fields: Vec::new(),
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

        #[expect(
            clippy::too_many_arguments,
            reason = "test fixture builder specifies explicit LinkItem metadata fields"
        )]
        fn make_item(
            &self,
            name: &str,
            crate_name: &str,
            crate_id: u64,
            local_hash: u64,
            linkage: Linkage,
            refs: &[&str],
            func: Func,
        ) -> (JsName, LinkItem, Func) {
            let js_name = JsName::new(name.to_owned());
            let ref_set: BTreeSet<JsName> =
                refs.iter().map(|r| JsName::new((*r).to_owned())).collect();
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id,
                        local_hash,
                    },
                    instantiation: 1,
                },
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(body.item()))
                .with_linkage(linkage.clone());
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
                linkage,
                debug_path: format!("{crate_name}::{name}"),
                crate_name: crate_name.to_owned(),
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
                        OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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
            "main",
            "user",
            USER_CRATE_ID,
            1,
            Linkage::exported("main".into()),
            &["decoy_sink", "str_caller"],
            main_fn,
        );
        let (decoy_k, decoy_it, decoy_f) = fb.make_item(
            "decoy_sink",
            "user",
            USER_CRATE_ID,
            2,
            Linkage::internal(),
            &[],
            decoy_fn,
        );
        let (caller_k, caller_it, caller_f) = fb.make_item(
            "str_caller",
            "user",
            USER_CRATE_ID,
            3,
            Linkage::internal(),
            &["core_str_as_bytes", "u8_slice_sink", "unrelated_undecoded"],
            caller_fn,
        );
        let (as_bytes_k, as_bytes_it, as_bytes_f) = fb.make_item(
            "core_str_as_bytes",
            "core",
            CORE_CRATE_ID,
            4,
            Linkage::internal(),
            &[],
            as_bytes_fn,
        );
        let (sink_k, sink_it, sink_f) = fb.make_item(
            "u8_slice_sink",
            "user",
            USER_CRATE_ID,
            5,
            Linkage::internal(),
            &[],
            u8_sink_fn,
        );
        let (undec_k, undec_it, undec_f) = fb.make_item(
            "unrelated_undecoded",
            "user",
            USER_CRATE_ID,
            6,
            Linkage::internal(),
            &[],
            undecoded_fn,
        );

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
            "main",
            "user",
            USER_CRATE_ID,
            1,
            Linkage::exported("main".into()),
            &["pair_caller"],
            main_fn,
        );
        let (caller_k, caller_it, caller_f) = fb.make_item(
            "pair_caller",
            "user",
            USER_CRATE_ID,
            2,
            Linkage::internal(),
            &["core_str_as_bytes", "u8_pair_sink", "unrelated_undecoded"],
            caller_fn,
        );
        let (as_bytes_k, as_bytes_it, as_bytes_f) = fb.make_item(
            "core_str_as_bytes",
            "core",
            CORE_CRATE_ID,
            3,
            Linkage::internal(),
            &[],
            as_bytes_fn,
        );
        let (sink_k, sink_it, sink_f) = fb.make_item(
            "u8_pair_sink",
            "user",
            USER_CRATE_ID,
            4,
            Linkage::internal(),
            &[],
            pair_sink_fn,
        );
        let (undec_k, undec_it, undec_f) = fb.make_item(
            "unrelated_undecoded",
            "user",
            USER_CRATE_ID,
            5,
            Linkage::internal(),
            &[],
            undecoded_fn,
        );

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
                    OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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
            "main",
            "user",
            USER_CRATE_ID,
            1,
            Linkage::exported("main".into()),
            &[
                "decoy_slice_sink",
                "decoy_raw_sink",
                "same_origin_caller",
                "non_monotone_caller",
            ],
            main_fn,
        );
        let (slice_sink_k, slice_sink_it, slice_sink_f) = fb.make_item(
            "decoy_slice_sink",
            "user",
            USER_CRATE_ID,
            2,
            Linkage::internal(),
            &[],
            slice_sink_fn,
        );
        let (raw_sink_k, raw_sink_it, raw_sink_f) = fb.make_item(
            "decoy_raw_sink",
            "user",
            USER_CRATE_ID,
            3,
            Linkage::internal(),
            &[],
            raw_sink_fn,
        );
        let (same_k, same_it, same_f) = fb.make_item(
            "same_origin_caller",
            "user",
            USER_CRATE_ID,
            4,
            Linkage::internal(),
            &["core_str_as_bytes", "decoy_slice_sink"],
            same_origin_fn,
        );
        let (as_bytes_k, as_bytes_it, as_bytes_f) = fb.make_item(
            "core_str_as_bytes",
            "core",
            CORE_CRATE_ID,
            5,
            Linkage::internal(),
            &[],
            as_bytes_fn,
        );
        let (non_mono_k, non_mono_it, non_mono_f) = fb.make_item(
            "non_monotone_caller",
            "user",
            USER_CRATE_ID,
            6,
            Linkage::internal(),
            &[
                "core_str_as_bytes",
                "opaque_passthrough",
                "decoy_slice_sink",
            ],
            non_monotone_fn,
        );
        let (opaque_k, opaque_it, opaque_f) = fb.make_item(
            "opaque_passthrough",
            "user",
            USER_CRATE_ID,
            7,
            Linkage::internal(),
            &[],
            opaque_fn,
        );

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
        use mires_object::jir::summary::{ThinFlags, ThinSummary, THIN_SUMMARY_FORMAT};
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
            "main",
            "user",
            USER_CRATE_ID,
            1,
            Linkage::exported("main".into()),
            &["str_caller"],
            main_fn,
        );
        let (caller_k, caller_it, caller_f) = fb.make_item(
            "str_caller",
            "user",
            USER_CRATE_ID,
            2,
            Linkage::internal(),
            &["core_str_as_bytes", "u8_sink_with_assert"],
            caller_fn,
        );
        let (as_bytes_k, as_bytes_it, as_bytes_f) = fb.make_item(
            "core_str_as_bytes",
            "core",
            CORE_CRATE_ID,
            3,
            Linkage::internal(),
            &[],
            as_bytes_fn,
        );
        let (sink_k, sink_it, sink_f) = fb.make_item(
            "u8_sink_with_assert",
            "user",
            USER_CRATE_ID,
            4,
            Linkage::internal(),
            &["core_panic_stub"],
            sink_with_assert_fn,
        );
        let (panic_k, mut panic_it, _panic_f) = fb.make_item(
            "core_panic_stub",
            "core",
            CORE_CRATE_ID,
            5,
            Linkage::internal(),
            &[],
            panic_fn,
        );

        let mut panic_thin = ThinSummary {
            format: THIN_SUMMARY_FORMAT,
            flags: ThinFlags::IS_DIVERGING,
            inline_hint: InlineHint::Never,
            block_count: 1,
            op_count: 1,
            est_bytes: 16,
            param_count: 0,
            call_edges: Vec::new(),
            dyn_disqualified_traits: Vec::new(),
            vtable_fact: None,
            enum_escape_types: Vec::new(),
            drop_glue_ty: None,
        };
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
}
