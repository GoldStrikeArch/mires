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

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ops::ControlFlow;
use std::sync::OnceLock;

use mires_jir_ssa::repr::{Func, OpKind, RCallee, ValueId};
use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::{CastKind, DropGlue};
use rcgjs_object::jir::types::{RepresentationCandidate, TypeId, TypeKind, TypeTable};
use rcgjs_object::object::ItemKind;

use crate::analysis::byte_views::{
    build_vtable_ref_map, collect_reachable_items, collect_unsize_vtables_with,
    intrinsic_never_uses_fallback, reachable_blocks,
};
use crate::analysis::reach;
use crate::analysis::std_index::{visit_const_tree_refs, ConstTreeRef, StdCrateIndex};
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

/// Override policy controlled by `JSC_STR_PROVENANCE=auto|fat|off`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StrProvenanceMode {
    /// Run whole-program demand analysis (default).
    Auto,
    /// Force fat-slice `&str` lowering unconditionally.
    Fat,
    /// Force primitive-string `&str` lowering unconditionally.
    Off,
}

/// Reads `JSC_STR_PROVENANCE` (`auto`, `fat`, `off`; defaults to `auto`).
pub fn env_mode() -> StrProvenanceMode {
    match std::env::var("JSC_STR_PROVENANCE").ok().as_deref() {
        Some("fat" | "FAT" | "1" | "true") => StrProvenanceMode::Fat,
        Some("off" | "OFF" | "0" | "false") => StrProvenanceMode::Off,
        _ => StrProvenanceMode::Auto,
    }
}

fn str_prov_debug_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(
        || match std::env::var("RCGJS_STR_PROV_DEBUG").ok().as_deref() {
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
    /// `JSC_STR_PROVENANCE=fat`), disabling universal native `{ s, cap }` `String`.
    FatObserved {
        /// Non-stdlib functions that directly observe `&str` provenance (empty when forced via
        /// `JSC_STR_PROVENANCE=fat`).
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
                eprintln!("[str-prov] forced fat_str=true via JSC_STR_PROVENANCE=fat");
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
                eprintln!("[str-prov] forced fat_str=false via JSC_STR_PROVENANCE=off");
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
    complete_candidates: &BTreeSet<JsName>,
    extra_roots: &[String],
    s2_core_and_alloc_ids: &BTreeSet<u64>,
) -> Option<Vec<BTreeSet<JsName>>> {
    let mut std_crate_ids = StdCrateIndex::discover(table).core_and_alloc;
    std_crate_ids.extend(s2_core_and_alloc_ids.iter().copied());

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

    let probe_idx_by_name: BTreeMap<&str, usize> = probe_active
        .iter()
        .enumerate()
        .map(|(idx, af)| (af.name.as_str(), idx))
        .collect();

    // Greatest fixpoint: retain in `complete_indices` ONLY functions whose every reached-block
    // direct callee and coerced `FnDef` target is either also in `complete_indices` or provably
    // absent from full `active_funcs` (non-Fn, no body, host-delegated, or declined) and pinned
    // in `item.refs`.
    let mut complete_indices: BTreeSet<usize> = probe_active
        .iter()
        .enumerate()
        .filter_map(|(idx, af)| complete_candidates.contains(af.name).then_some(idx))
        .collect();
    let deps_by_idx: BTreeMap<usize, (Vec<&str>, Vec<&str>)> = complete_indices
        .iter()
        .map(|&idx| (idx, collect_func_summary_deps(&probe_active[idx])))
        .collect();
    loop {
        let mut to_remove = Vec::new();
        for &idx in &complete_indices {
            let af = &probe_active[idx];
            let Some(item) = table.get(af.name) else {
                to_remove.push(idx);
                continue;
            };
            let (direct, coerced) = &deps_by_idx[&idx];
            let all_closed = direct.iter().chain(coerced.iter()).all(|&dep_name| {
                if probe_idx_by_name
                    .get(dep_name)
                    .is_some_and(|dep_idx| complete_indices.contains(dep_idx))
                {
                    return true;
                }
                if !item.refs.contains(dep_name) {
                    return false;
                }
                match table.get(dep_name) {
                    None => true,
                    Some(dep_item) => {
                        dep_item.kind != ItemKind::Fn
                            || !dep_item.jir.has_body()
                            || reach::is_host_delegated_body(dep_item, true)
                            || matches!(probe_funcs.get(dep_name), Some(Err(_)))
                    }
                }
            });
            if !all_closed {
                to_remove.push(idx);
            }
        }
        if to_remove.is_empty() {
            break;
        }
        for idx in to_remove {
            complete_indices.remove(&idx);
        }
    }

    let mut complete_active: Vec<ActiveFunc<'_>> = Vec::with_capacity(complete_indices.len());
    let mut other_active: Vec<ActiveFunc<'_>> =
        Vec::with_capacity(probe_active.len() - complete_indices.len());
    for (idx, af) in probe_active.into_iter().enumerate() {
        if complete_indices.contains(&idx) {
            complete_active.push(af);
        } else {
            other_active.push(af);
        }
    }

    let mut summaries = SummaryTable::new(&complete_active);
    compute_all_summaries(&complete_active, &std_crate_ids, &mut summaries);

    let mut summary_deps_cache: BTreeMap<usize, (Vec<&str>, Vec<&str>)> = BTreeMap::new();
    let mut candidates: Vec<(&JsName, BTreeSet<JsName>)> = Vec::new();
    for af in complete_active.iter().chain(other_active.iter()) {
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
    (!selected.is_empty()).then_some(selected)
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
    let vtables = build_vtable_ref_map(table);
    let seeds = reach::root_seeds(table, extra_roots, false);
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
            let closed = expand_complete_closure(
                &[trigger_idx],
                MAX_WITNESS_FUNCS,
                table,
                active_funcs,
                summaries,
                &mut deps_cache,
            )?;
            let mut names = BTreeSet::new();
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
        let Some(base_closure) = expand_complete_closure(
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
                summary_funcs,
            ));
        }

        // Tier 1: add only tiny-closure return-flow callees (`<= 16` funcs each, e.g. `as_ptr`).
        let mut tier1 = base_closure.clone();
        for &c_idx in &ret_flow_callees {
            if let Some(sub) = expand_complete_closure(
                &[c_idx],
                TINY_CALLEE_CLOSURE_LIMIT,
                table,
                summary_funcs,
                summaries,
                deps_cache,
            ) {
                if tier1.len() + sub.len() <= MAX_WITNESS_FUNCS {
                    tier1.extend(sub);
                }
            }
        }
        if tier1.len() > base_closure.len()
            && verify_monotone_subset(trigger, &tier1, summary_funcs, summaries, std_crate_ids)
        {
            return Some(indices_to_witness_names(
                trigger.name,
                &tier1,
                summary_funcs,
            ));
        }

        // Tier 2: all return-flow callees of `T` within `MAX_WITNESS_FUNCS`.
        let mut tier2_seeds = sink_seed;
        tier2_seeds.extend(ret_flow_callees.iter().copied());
        if let Some(tier2) = expand_complete_closure(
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
) -> Option<BTreeSet<usize>> {
    let mut visited: BTreeSet<usize> = BTreeSet::new();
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
            }
        }
    }
    Some(visited)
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
    summary_funcs: &[ActiveFunc<'_>],
) -> BTreeSet<JsName> {
    let mut names = BTreeSet::new();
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
