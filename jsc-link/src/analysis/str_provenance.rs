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
//! When [`analyze_reachable`] returns `false`, the link step leaves the default primitive-string
//! lowering untouched (0% speed/size regression, byte-identical output). When it returns `true`,
//! the link step promotes `&str` to `{ $b, $o, $l }` fat slices (`PointerForm::FatSlice`) unified
//! with `&mut str` / `*const str` / `Box<str>`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::OnceLock;

use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::repr::{CellId, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use rcgjs_object::jir::semantic::{
    BinaryOp, BodyKind, BodySemantic, CallSemantic, Callee, CastKind, ConstTree, DropGlue,
    GlobalReference, StandardOperation, UnaryOp, VtableEntry,
};
use rcgjs_object::jir::types::{
    FieldKey, NominalForm, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};

use crate::analysis::byte_views::{
    collect_reachable_items, collect_std_crate_ids, collect_unsize_vtables_with, reachable_blocks,
};
use crate::analysis::reach;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::plan::native_types::NativeBody;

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
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StrProvenancePlan {
    /// Whether any reachable non-stdlib function observes `&str` pointer/offset provenance.
    pub fat_str: bool,
    /// Whether pointer provenance on an owned `String` (e.g. `String::as_ptr`, `String::as_bytes`
    /// on `String`, `ptr::eq` on `&str`, solo exposed address, or `String::as_str()`/`deref()`
    /// feeding a provenance sink) was observed. When `false`, universal native `{ s, cap }`
    /// `String` remains sound even under `fat_str = true`.
    pub string_provenance_observed: bool,
    /// Non-stdlib functions that directly observe `&str` provenance.
    pub trigger_funcs: BTreeSet<JsName>,
}

/// Region-scoped `&str` partitioning result.
///
/// When `enabled == true`, only functions in `fat_only` and `$fstr` clones of `shared_clones`
/// (plus `fat_statics` and `fat_vtables` clones) are lowered with `fat_str = true`, while all
/// remaining functions stay on fast byte-string (`fat_str = false`) lowering (`bstr`, `fmt_kernel`,
/// inline `NativeString` / `fast_str_op` ops, whole-program ASCII elision).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct FatStrRegion {
    /// Whether sound region-scoped partitioning succeeded with at least one function outside `R`.
    pub enabled: bool,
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
    /// Live `BodyKind::Vtable` items referenced exclusively by `R` whose methods may need `$fstr`
    /// remapping.
    pub fat_only_vtables: BTreeSet<JsName>,
    /// Live `BodyKind::Vtable` items shared by both `R` and `!R` whose `&str`-carrying methods
    /// require a `$fstr` vtable clone for `R`.
    pub shared_vtables: BTreeSet<JsName>,
}

/// Computes whether the reachable program requires fat-slice `{ $b, $o, $l }` `&str` provenance.
#[cfg(test)]
#[allow(dead_code, reason = "convenience wrapper for unit tests")]
pub fn analyze_reachable(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
) -> bool {
    analyze_plan(table, funcs, native_bodies, extra_roots).fat_str
}

/// Same as [`analyze_reachable`] with an explicit [`StrProvenanceMode`] (used by tests).
#[cfg(test)]
pub fn analyze_reachable_with_mode(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
    mode: StrProvenanceMode,
) -> bool {
    analyze_plan_with_mode(table, funcs, native_bodies, extra_roots, mode).fat_str
}

/// Computes the whole-program `&str` provenance plan (fat-slice demand + `String` provenance
/// observation) over reachable functions.
pub fn analyze_plan(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
) -> StrProvenancePlan {
    analyze_plan_with_mode(table, funcs, native_bodies, extra_roots, env_mode())
}

/// Same as [`analyze_plan`] with an explicit [`StrProvenanceMode`] (used by tests).
pub fn analyze_plan_with_mode(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
    mode: StrProvenanceMode,
) -> StrProvenancePlan {
    analyze_plan_with_state(table, funcs, native_bodies, extra_roots, mode, false).plan
}

/// Intermediate state produced by [`analyze_plan_with_state`] so [`compute_fat_region_with_mode`]
/// reuses the reachable function facts and converged interprocedural summaries without recomputing
/// them.
struct AnalysisState<'a> {
    plan: StrProvenancePlan,
    std_crate_ids: BTreeSet<u64>,
    active_funcs: Vec<ActiveFunc<'a>>,
    host_delegated_funcs: Vec<ActiveFunc<'a>>,
    summaries: SummaryTable<'a>,
}

fn analyze_plan_with_state<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<Func, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
    mode: StrProvenanceMode,
    include_host_delegated: bool,
) -> AnalysisState<'a> {
    let debug = str_prov_debug_enabled();
    match mode {
        StrProvenanceMode::Fat => {
            if debug {
                eprintln!("[str-prov] forced fat_str=true via JSC_STR_PROVENANCE=fat");
            }
            return AnalysisState {
                plan: StrProvenancePlan {
                    fat_str: true,
                    string_provenance_observed: true,
                    trigger_funcs: BTreeSet::new(),
                },
                std_crate_ids: BTreeSet::new(),
                active_funcs: Vec::new(),
                host_delegated_funcs: Vec::new(),
                summaries: SummaryTable::empty(),
            };
        }
        StrProvenanceMode::Off => {
            if debug {
                eprintln!("[str-prov] forced fat_str=false via JSC_STR_PROVENANCE=off");
            }
            return AnalysisState {
                plan: StrProvenancePlan::default(),
                std_crate_ids: BTreeSet::new(),
                active_funcs: Vec::new(),
                host_delegated_funcs: Vec::new(),
                summaries: SummaryTable::empty(),
            };
        }
        StrProvenanceMode::Auto => {}
    }

    let std_crate_ids = collect_std_crate_ids(table);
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
    let mut string_provenance_observed = false;
    let mut func_from_string: HashMap<&'a str, Vec<bool>> = HashMap::new();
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
    AnalysisState {
        plan: StrProvenancePlan {
            fat_str: triggered,
            string_provenance_observed,
            trigger_funcs,
        },
        std_crate_ids,
        active_funcs,
        host_delegated_funcs,
        summaries,
    }
}

fn build_active_funcs<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<Func, Decline>>,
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
        work.push((key, item, func, interns, host_delegated));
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
                reached,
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

/// Dense summary table keyed by function link name in `O(1)` via `HashMap<&str, usize>` and
/// backed by a contiguous `Vec<FuncSummary>` indexed by `active_funcs` position.
struct SummaryTable<'a> {
    name_to_idx: HashMap<&'a str, usize>,
    entries: Vec<FuncSummary>,
}

impl<'a> SummaryTable<'a> {
    fn empty() -> Self {
        Self {
            name_to_idx: HashMap::new(),
            entries: Vec::new(),
        }
    }

    fn new(active_funcs: &[ActiveFunc<'a>]) -> Self {
        let mut name_to_idx = HashMap::with_capacity(active_funcs.len());
        for (idx, af) in active_funcs.iter().enumerate() {
            name_to_idx.insert(af.name.as_str(), idx);
        }
        Self {
            name_to_idx,
            entries: vec![FuncSummary::default(); active_funcs.len()],
        }
    }

    #[inline]
    fn idx_of(&self, name: &str) -> Option<usize> {
        self.name_to_idx.get(name).copied()
    }

    #[inline]
    fn get(&self, name: &str) -> Option<&FuncSummary> {
        self.idx_of(name).map(|idx| &self.entries[idx])
    }

    #[inline]
    fn get_idx_mut(&mut self, idx: usize) -> &mut FuncSummary {
        &mut self.entries[idx]
    }

    fn insert_default(&mut self, name: &'a str) {
        self.name_to_idx.entry(name).or_insert_with(|| {
            let idx = self.entries.len();
            self.entries.push(FuncSummary::default());
            idx
        });
    }
}

struct SummaryDependents {
    /// For each callee `idx`, sorted deduplicated caller indices that directly call `idx`.
    return_callers: Vec<Vec<usize>>,
    /// For each target `idx`, sorted deduplicated caller indices that either directly call `idx`
    /// or coerce `idx` via `CastKind::PointerCoercion` (`FnDef`), excluding functions that can
    /// never record parameter observations.
    obs_callers: Vec<Vec<usize>>,
}

fn build_summary_dependents(
    active_funcs: &[ActiveFunc<'_>],
    summaries: &SummaryTable<'_>,
) -> SummaryDependents {
    let n = active_funcs.len();
    let per_func = crate::par::map(active_funcs, |af| {
        let ty_table = &af.interns.types;
        let can_obs = !af.func.params.is_empty() && !is_std_alignment_helper(af.name, af.is_std);
        let mut direct_callees: Vec<usize> = Vec::new();
        let mut coerced_fns: Vec<usize> = Vec::new();
        for &b_idx in &af.facts.reached_indices {
            for op in af.func.blocks[b_idx].all_ops() {
                match &op.kind {
                    OpKind::Call {
                        callee: Callee::Direct { link_name, .. },
                        ..
                    } => {
                        if let Some(callee_idx) =
                            af.interns.str(*link_name).and_then(|s| summaries.idx_of(s))
                        {
                            direct_callees.push(callee_idx);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        from,
                        ..
                    } if can_obs => {
                        if let Some(TypeKind::FnDef {
                            instance: Some(inst),
                            ..
                        }) = value::kind(ty_table, ty_table.peeled(*from))
                        {
                            if let Some(target_idx) = af
                                .interns
                                .str(inst.link_name)
                                .and_then(|s| summaries.idx_of(s))
                            {
                                coerced_fns.push(target_idx);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        direct_callees.sort_unstable();
        direct_callees.dedup();
        coerced_fns.sort_unstable();
        coerced_fns.dedup();
        (can_obs, direct_callees, coerced_fns)
    });

    let mut return_callers: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut obs_callers: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (caller_idx, (can_obs, direct_callees, coerced_fns)) in per_func.into_iter().enumerate() {
        for callee_idx in direct_callees {
            return_callers[callee_idx].push(caller_idx);
            if can_obs {
                obs_callers[callee_idx].push(caller_idx);
            }
        }
        if can_obs {
            for target_idx in coerced_fns {
                if obs_callers[target_idx].last().copied() != Some(caller_idx) {
                    obs_callers[target_idx].push(caller_idx);
                }
            }
        }
    }
    SummaryDependents {
        return_callers,
        obs_callers,
    }
}

fn compute_all_summaries(
    active_funcs: &[ActiveFunc<'_>],
    std_crate_ids: &BTreeSet<u64>,
    summaries: &mut SummaryTable<'_>,
) {
    let n = active_funcs.len();
    if n == 0 {
        return;
    }

    let deps = build_summary_dependents(active_funcs, summaries);

    // Cache converged intra-function `(val_taint, addr_taint)` from Phase 1a so Phase 1b does not
    // re-run `propagate_summary_taint` (Phase 1b only mutates `param_solo_obs`/`param_pair_obs`,
    // which `propagate_summary_taint` never reads).
    let mut cached_taint: Vec<(Vec<ParamTaint>, Vec<ParamTaint>)> =
        vec![(Vec::new(), Vec::new()); n];

    // Phase 1a: Fixed-point over return-flow summaries (`param_ret_*`, `returns_str_raw`).
    // Return flow MUST converge before computing observations (`param_solo_obs`, `param_pair_obs`),
    // because an uninitialized `param_ret_passthrough == 0` on iteration 0 makes a same-origin
    // pair `(found, start)` look like `(empty, start)` and would falsely poison `param_solo_obs`.
    const MAX_SUMMARY_ITERS: usize = 32;
    let mut dirty: Vec<usize> = (0..n).collect();
    let mut in_next = vec![false; n];

    for iter in 0..MAX_SUMMARY_ITERS {
        let lookup = if iter == 0 { None } else { Some(&*summaries) };
        let results = crate::par::map(&dirty, |&idx| {
            let af = &active_funcs[idx];
            let (val_taint, addr_taint) =
                propagate_summary_taint(af, &af.facts, std_crate_ids, lookup);
            let (next, _) = collect_summary_obs(
                af,
                &af.facts,
                &val_taint,
                &addr_taint,
                std_crate_ids,
                lookup,
                false,
            );
            let keep_taint =
                !af.func.params.is_empty() && !is_std_alignment_helper(af.name, af.is_std);
            let taint = if keep_taint {
                (val_taint, addr_taint)
            } else {
                (Vec::new(), Vec::new())
            };
            (taint, next)
        });

        let mut next_dirty = Vec::new();
        for (&idx, (taint, next)) in dirty.iter().zip(results) {
            cached_taint[idx] = taint;
            if summaries.get_idx_mut(idx).merge_returns_from(&next) {
                for &caller in &deps.return_callers[idx] {
                    if !in_next[caller] {
                        in_next[caller] = true;
                        next_dirty.push(caller);
                    }
                }
            }
        }
        for &idx in &next_dirty {
            in_next[idx] = false;
        }
        next_dirty.sort_unstable();
        dirty = next_dirty;
        if dirty.is_empty() {
            break;
        }
    }

    // If Phase 1a hit `MAX_SUMMARY_ITERS` with remaining dirty callers, refresh their cached taint
    // against the final post-Phase-1a return summaries before Phase 1b reads them.
    if !dirty.is_empty() {
        let refresh_indices: Vec<usize> = dirty
            .into_iter()
            .filter(|&idx| {
                let af = &active_funcs[idx];
                !af.func.params.is_empty() && !is_std_alignment_helper(af.name, af.is_std)
            })
            .collect();
        let lookup = Some(&*summaries);
        let refreshed = crate::par::map(&refresh_indices, |&idx| {
            let af = &active_funcs[idx];
            propagate_summary_taint(af, &af.facts, std_crate_ids, lookup)
        });
        for (&idx, taint) in refresh_indices.iter().zip(refreshed) {
            cached_taint[idx] = taint;
        }
    }

    // Phase 1b: Fixed-point over observation summaries (`param_solo_obs`, `param_pair_obs`),
    // using the converged return-flow summaries and cached parameter taints from Phase 1a.
    let mut obs_dirty: Vec<usize> = (0..n)
        .filter(|&idx| {
            let af = &active_funcs[idx];
            !af.func.params.is_empty() && !is_std_alignment_helper(af.name, af.is_std)
        })
        .collect();

    for _ in 0..MAX_SUMMARY_ITERS {
        if obs_dirty.is_empty() {
            break;
        }
        let lookup = Some(&*summaries);
        let results = crate::par::map(&obs_dirty, |&idx| {
            let af = &active_funcs[idx];
            let (val_taint, addr_taint) = &cached_taint[idx];
            collect_summary_obs(
                af,
                &af.facts,
                val_taint,
                addr_taint,
                std_crate_ids,
                lookup,
                true,
            )
        });

        let mut next_dirty = Vec::new();
        for (&idx, (next, debug_line)) in obs_dirty.iter().zip(results) {
            if let Some(line) = debug_line {
                eprintln!("{line}");
            }
            if summaries.get_idx_mut(idx).merge_obs_from(&next) {
                for &caller in &deps.obs_callers[idx] {
                    if !in_next[caller] {
                        in_next[caller] = true;
                        next_dirty.push(caller);
                    }
                }
            }
        }
        for &idx in &next_dirty {
            in_next[idx] = false;
        }
        next_dirty.sort_unstable();
        obs_dirty = next_dirty;
    }
}

/// Precomputed metadata for one reachable JIR function analyzed by Phase 1 & Phase 2.
struct ActiveFunc<'a> {
    name: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    reached: BTreeSet<RBlockId>,
    facts: FuncFacts,
    is_std: bool,
}

/// Per-function interprocedural provenance summary.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct FuncSummary {
    /// Bit `i` (`i < 64`): parameter `i`'s pointer provenance/address is observed independently
    /// (not cancelled against the same parameter, and not a pure small-alignment/null check), or
    /// compared against a non-parameter pointer.
    param_solo_obs: u64,
    /// Ordered pairs `(i, j)` (`i < j < 64`): parameters `i` and `j` have their pointers compared
    /// or subtracted (`offset_from*` or `(p_i as usize) - (p_j as usize)`) against each other.
    param_pair_obs: BTreeSet<(u8, u8)>,
    /// Bit `i`: parameter `i` yields a `StrRaw` pointer in the return value (e.g. `str::as_ptr`).
    param_ret_str_raw: u64,
    /// Bit `i`: parameter `i` yields a `StrBytes` slice in the return value (e.g. `str::as_bytes`).
    param_ret_str_bytes: u64,
    /// Bit `i`: parameter `i`'s existing provenance taint passes through to the return value.
    param_ret_passthrough: u64,
    /// Bit `i`: function returns the exposed integer address (`PointerExposeProvenance`) of
    /// parameter `i` without observing it directly (e.g. `core::ptr::addr`,
    /// `memchr::ext::Pointer::as_usize`).
    param_ret_addr: u64,
    /// Function returns a `StrRaw` pointer created internally (e.g. from a `&'static str` const).
    returns_str_raw: bool,
}

impl FuncSummary {
    #[inline]
    fn has_return_flow(&self) -> bool {
        self.returns_str_raw
            || self.param_ret_str_raw != 0
            || self.param_ret_str_bytes != 0
            || self.param_ret_passthrough != 0
            || self.param_ret_addr != 0
    }

    fn merge_returns_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        let raw = self.param_ret_str_raw | other.param_ret_str_raw;
        if raw != self.param_ret_str_raw {
            self.param_ret_str_raw = raw;
            changed = true;
        }
        let bytes = self.param_ret_str_bytes | other.param_ret_str_bytes;
        if bytes != self.param_ret_str_bytes {
            self.param_ret_str_bytes = bytes;
            changed = true;
        }
        let pass = self.param_ret_passthrough | other.param_ret_passthrough;
        if pass != self.param_ret_passthrough {
            self.param_ret_passthrough = pass;
            changed = true;
        }
        let addr = self.param_ret_addr | other.param_ret_addr;
        if addr != self.param_ret_addr {
            self.param_ret_addr = addr;
            changed = true;
        }
        if other.returns_str_raw && !self.returns_str_raw {
            self.returns_str_raw = true;
            changed = true;
        }
        changed
    }

    fn merge_obs_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        let solo = self.param_solo_obs | other.param_solo_obs;
        if solo != self.param_solo_obs {
            self.param_solo_obs = solo;
            changed = true;
        }
        for pair in &other.param_pair_obs {
            if self.param_pair_obs.insert(*pair) {
                changed = true;
            }
        }
        changed
    }
}

fn is_std_item(item: &LinkItem, std_crate_ids: &BTreeSet<u64>) -> bool {
    item.crate_name == "core"
        || item.crate_name == "alloc"
        || item
            .jir
            .body
            .as_ref()
            .is_some_and(|b| std_crate_ids.contains(&b.item.definition.crate_id))
}

fn is_std_alignment_helper(name: &JsName, is_std: bool) -> bool {
    if !is_std {
        return false;
    }
    let s = name.as_str();
    s.contains("align_offset") || s.contains("align_to")
}

fn is_std_adt(table: &TypeTable, ty: TypeId, std_crate_ids: &BTreeSet<u64>) -> bool {
    let Some(desc) = table.get(table.peeled(ty)) else {
        return false;
    };
    matches!(&desc.kind, TypeKind::Adt { def, .. } if std_crate_ids.contains(&def.crate_id))
}

/// Whether `(ty, field_idx)` is the private `template` field of `core::fmt::Arguments`.
///
/// In Rust 1.99, `core::fmt::Arguments::from_str(s)` packs `s.as_ptr()` into `Arguments.template`
/// and `(s.len() << 1) | 1` into `Arguments.args`, and MIR inlining exposes this struct literal at
/// `write!`/`writeln!` call sites targeting `&mut dyn fmt::Write`. Passing `Arguments` to
/// `fmt::Write::write_fmt` only reads the template bytes sequentially (reconstructing a `&str` for
/// `write_str`) and does NOT observe string address provenance; any concrete `impl fmt::Write`
/// that observes `as_ptr()` on `write_str`'s argument is analyzed directly via the vtable.
/// Meanwhile, the `args` field (field 1) still propagates taint so formatting a pointer such as
/// `write!(dyn_writer, "{:p}", s.as_ptr())` continues to fail closed (`fat_str = true`).
fn is_fmt_arguments_template_field(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    field_idx: usize,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    if field_idx != 0 {
        return false;
    }
    let Some(desc) = table.get(table.peeled(ty)) else {
        return false;
    };
    let TypeKind::Adt {
        def,
        form: NominalForm::Struct,
        variants,
        ..
    } = &desc.kind
    else {
        return false;
    };
    if !std_crate_ids.contains(&def.crate_id) {
        return false;
    }
    if let Some(name) = desc.name.and_then(|id| interns.str(id)) {
        if !name.contains("Arguments") {
            return false;
        }
    }
    let [variant] = variants.as_slice() else {
        return false;
    };
    let [f0, f1] = variant.fields.as_slice() else {
        return false;
    };
    let field_name = |key: FieldKey| match key {
        FieldKey::Name(id) => interns.str(id),
        _ => None,
    };
    field_name(f0.key) == Some("template") && field_name(f1.key) == Some("args")
}

fn is_const_str_ref(table: &TypeTable, ty: TypeId) -> bool {
    value::is_const_str_ptr(table, ty)
}

fn is_raw_ptr(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::RawPointer { .. })
    )
}

fn is_byte_slice_ref(table: &TypeTable, ty: TypeId) -> bool {
    match value::kind(table, table.peeled(ty)) {
        Some(TypeKind::Reference { pointee, .. }) => matches!(
            value::kind(table, table.peeled(*pointee)),
            Some(TypeKind::Slice(elem)) if table.byte_element(*elem)
        ),
        _ => false,
    }
}

fn is_owned_string(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(table.peeled(ty))
        .is_some_and(|d| d.meta.candidate == RepresentationCandidate::String)
}

fn is_str_bytes_carrier(table: &TypeTable, ty: TypeId, std_crate_ids: &BTreeSet<u64>) -> bool {
    let peeled = table.peeled(ty);
    if is_const_str_ref(table, peeled) || is_owned_string(table, peeled) {
        return false;
    }
    match value::kind(table, peeled) {
        Some(TypeKind::Adt { def, .. }) => std_crate_ids.contains(&def.crate_id),
        _ => true,
    }
}

fn is_string_or_ref_string(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let inner = match value::kind(table, peeled) {
        Some(TypeKind::Reference { pointee, .. }) => table.peeled(*pointee),
        _ => peeled,
    };
    table
        .get(inner)
        .is_some_and(|d| d.meta.candidate == RepresentationCandidate::String)
}

fn is_ptr_cmp_op(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Cmp
    )
}

fn is_addr_pair_op(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Sub
            | BinaryOp::SubUnchecked
            | BinaryOp::SubWithOverflow
            | BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Cmp
    )
}

fn is_offset_from_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "ptr_offset_from" | "ptr_offset_from_unsigned" | "sub_ptr"
    )
}

fn is_str_raw_transmute_target(table: &TypeTable, to: TypeId) -> bool {
    let peeled = table.peeled(to);
    match value::kind(table, peeled) {
        Some(TypeKind::RawPointer { .. } | TypeKind::Integer { .. }) => true,
        Some(TypeKind::Tuple(elems)) => elems.iter().any(|e| {
            is_raw_ptr(table, *e)
                || matches!(
                    value::kind(table, table.peeled(*e)),
                    Some(TypeKind::Integer { .. })
                )
        }),
        _ => false,
    }
}

/// Precomputed per-function scalar constants, null-pointer flags, cell-pointer aliases, and
/// reverse use lists over reachable blocks.
struct FuncFacts {
    int_consts: Vec<Option<u128>>,
    null_ptrs: Vec<bool>,
    cell_alias: Vec<Option<CellId>>,
    val_alias: Vec<Option<ValueId>>,
    /// For each `ValueId`, the reachable `(block_idx, op_idx)` sites reading it.
    op_uses: Vec<Vec<(RBlockId, usize)>>,
    /// Whether each `ValueId` is read by any reachable block terminator (including `Return` or
    /// `Switch`).
    term_uses: Vec<bool>,
    /// Whether each `ValueId` is returned directly (or via `Copy`/`Move`) by a reachable `Return`.
    returned_vals: Vec<bool>,
    /// Ordered reachable block indices in `func.blocks`.
    reached_indices: Vec<RBlockId>,
}

impl FuncFacts {
    fn build(func: &Func, reached: &BTreeSet<RBlockId>) -> Self {
        let n = func.values.len();
        let mut int_consts: Vec<Option<u128>> = vec![None; n];
        let mut null_ptrs: Vec<bool> = vec![false; n];
        let mut cell_alias: Vec<Option<CellId>> = vec![None; n];
        let mut val_alias: Vec<Option<ValueId>> = vec![None; n];
        let mut op_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); n];
        let mut term_uses: Vec<bool> = vec![false; n];
        let mut returned_vals: Vec<bool> = vec![false; n];
        let mut reached_indices = Vec::new();

        for (b_idx, block) in func.blocks.iter_enumerated() {
            if !reached.contains(&block.id) {
                continue;
            }
            reached_indices.push(b_idx);
            for (o_idx, op) in block.all_ops().enumerate() {
                op.kind.for_each_use(|u| {
                    if let Some(list) = op_uses.get_mut(u.0 as usize) {
                        list.push((b_idx, o_idx));
                    }
                });
                if let Some(res) = op.result {
                    let r = res.0 as usize;
                    match &op.kind {
                        OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                            int_consts[r] = Some(*bits);
                            if *bits == 0 {
                                null_ptrs[r] = true;
                            }
                        }
                        OpKind::Const(ConstTree::Address(0)) => {
                            null_ptrs[r] = true;
                        }
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(c),
                            ..
                        } => {
                            cell_alias[r] = Some(*c);
                        }
                        OpKind::BorrowView {
                            root: Root::Value(v),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(v),
                            ..
                        } => {
                            val_alias[r] = Some(*v);
                        }
                        _ => {}
                    }
                }
            }
            match &block.term {
                RTerm::Return(Some(v)) => {
                    term_uses[v.0 as usize] = true;
                    returned_vals[v.0 as usize] = true;
                }
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    term_uses[scrut.0 as usize] = true;
                    for (_, _, args) in cases {
                        for a in args {
                            term_uses[a.0 as usize] = true;
                        }
                    }
                    for a in &default.1 {
                        term_uses[a.0 as usize] = true;
                    }
                }
                RTerm::Goto(_, args) => {
                    for a in args {
                        term_uses[a.0 as usize] = true;
                    }
                }
                RTerm::Throw(Some(v)) => {
                    term_uses[v.0 as usize] = true;
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    for a in &normal.1 {
                        term_uses[a.0 as usize] = true;
                    }
                    for a in &unwind.1 {
                        term_uses[a.0 as usize] = true;
                    }
                }
                RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
            }
        }

        // Propagate simple constants, null pointers, and cell aliases through copies/casts.
        for _ in 0..4 {
            let mut changed = false;
            for &b_idx in &reached_indices {
                for op in func.blocks[b_idx].all_ops() {
                    let Some(res) = op.result else { continue };
                    let r = res.0 as usize;
                    match &op.kind {
                        OpKind::Copy(v) | OpKind::Move(v) => {
                            let vi = v.0 as usize;
                            if int_consts[r].is_none() && int_consts[vi].is_some() {
                                int_consts[r] = int_consts[vi];
                                changed = true;
                            }
                            if !null_ptrs[r] && null_ptrs[vi] {
                                null_ptrs[r] = true;
                                changed = true;
                            }
                            if cell_alias[r].is_none() && cell_alias[vi].is_some() {
                                cell_alias[r] = cell_alias[vi];
                                changed = true;
                            }
                            if val_alias[r].is_none() && val_alias[vi].is_some() {
                                val_alias[r] = val_alias[vi];
                                changed = true;
                            }
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::IntToInt
                                | CastKind::PtrToPtr
                                | CastKind::PointerWithExposedProvenance,
                            v,
                            ..
                        } => {
                            let vi = v.0 as usize;
                            if int_consts[r].is_none() && int_consts[vi].is_some() {
                                int_consts[r] = int_consts[vi];
                                changed = true;
                            }
                            if !null_ptrs[r] && null_ptrs[vi] {
                                null_ptrs[r] = true;
                                changed = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !changed {
                break;
            }
        }

        Self {
            int_consts,
            null_ptrs,
            cell_alias,
            val_alias,
            op_uses,
            term_uses,
            returned_vals,
            reached_indices,
        }
    }
}

/// Classification of how an exposed integer address (`PointerExposeProvenance` or `param_ret_addr`)
/// is consumed within a function.
struct AddrUseOutcome {
    /// Whether the address escapes or is observed outside pure alignment/null checks and
    /// pair-comparison/subtraction ops (e.g. returned, passed to a call, stored, added, hashed).
    escapes_or_solo: bool,
    /// Whether the address is directly returned via `RTerm::Return` (and nowhere else observed).
    purely_returned: bool,
    /// Partner operands compared or subtracted against this address (`a - b`, `a < b`, etc.).
    pair_partners: Vec<ValueId>,
}

fn classify_exposed_addr_uses(func: &Func, facts: &FuncFacts, addr: ValueId) -> AddrUseOutcome {
    let mut escapes_or_solo = false;
    let mut purely_returned = false;
    let mut has_non_return_obs = false;
    let mut pair_partners = Vec::new();
    let mut visited = BTreeSet::new();
    let mut queue: VecDeque<(ValueId, bool)> = VecDeque::new();
    queue.push_back((addr, false));
    visited.insert((addr, false));

    while let Some((cur, must_mask)) = queue.pop_front() {
        let ci = cur.0 as usize;
        if facts.term_uses[ci] {
            if !must_mask && facts.returned_vals[ci] {
                purely_returned = true;
            } else {
                escapes_or_solo = true;
                has_non_return_obs = true;
            }
        }
        for &(b_idx, o_idx) in &facts.op_uses[ci] {
            let Some(op) = func.blocks[b_idx].op(o_idx) else {
                continue;
            };
            match &op.kind {
                OpKind::Copy(v) | OpKind::Move(v) if *v == cur => {
                    if let Some(res) = op.result {
                        if visited.insert((res, must_mask)) {
                            queue.push_back((res, must_mask));
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v,
                    ..
                } if *v == cur => {
                    if let Some(res) = op.result {
                        if visited.insert((res, must_mask)) {
                            queue.push_back((res, must_mask));
                        }
                    }
                }
                OpKind::Unary {
                    op: UnaryOp::Neg,
                    v,
                    ..
                } if *v == cur => {
                    if let Some(res) = op.result {
                        if visited.insert((res, true)) {
                            queue.push_back((res, true));
                        }
                    }
                }
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l,
                    r,
                    ..
                } => {
                    let other = if *l == cur { *r } else { *l };
                    if facts.int_consts[other.0 as usize].is_some_and(|c| c <= 63) {
                        // Pure small-alignment mask (up to 64-byte alignment): destroys address
                        // provenance. Do not traverse further uses.
                    } else {
                        escapes_or_solo = true;
                        has_non_return_obs = true;
                    }
                }
                OpKind::Binary {
                    op: BinaryOp::Rem,
                    l,
                    r,
                    ..
                } if !must_mask && *l == cur => {
                    if facts.int_consts[r.0 as usize]
                        .is_some_and(|c| (1..=64).contains(&c) && c.is_power_of_two())
                    {
                        // Pure power-of-two alignment modulo <= 64.
                    } else {
                        escapes_or_solo = true;
                        has_non_return_obs = true;
                    }
                }
                OpKind::Binary {
                    op: BinaryOp::Eq | BinaryOp::Ne,
                    l,
                    r,
                    ..
                } if !must_mask => {
                    let other = if *l == cur { *r } else { *l };
                    if facts.int_consts[other.0 as usize] == Some(0) {
                        // Null check `(ptr as usize) == 0` / `!= 0`: not provenance.
                    } else {
                        has_non_return_obs = true;
                        pair_partners.push(other);
                    }
                }
                OpKind::Binary { op: bop, l, r, .. } if !must_mask && is_addr_pair_op(*bop) => {
                    let other = if *l == cur { *r } else { *l };
                    has_non_return_obs = true;
                    pair_partners.push(other);
                }
                _ => {
                    escapes_or_solo = true;
                    has_non_return_obs = true;
                }
            }
        }
    }

    if purely_returned && !has_non_return_obs && pair_partners.is_empty() {
        // Pure address-extraction wrapper (e.g. `core::ptr::addr`, `Pointer::as_usize`).
        return AddrUseOutcome {
            escapes_or_solo: false,
            purely_returned: true,
            pair_partners,
        };
    }

    if purely_returned {
        escapes_or_solo = true;
    }

    AddrUseOutcome {
        escapes_or_solo,
        purely_returned: false,
        pair_partners,
    }
}

// ============================================================================
// Phase 1: Interprocedural Summary Computation
// ============================================================================

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
enum ParamKind {
    #[default]
    Direct,
    StrBytes,
    StrRaw,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct ParamTaint {
    /// Bitmask of parameters (`0..64`) contributing to this value.
    params: u64,
    /// Strongest provenance kind among those parameters.
    kind: ParamKind,
    /// Whether a local/const `StrRaw` pointer (not from a parameter) also contributes.
    local_str_raw: bool,
}

impl ParamTaint {
    const NONE: Self = Self {
        params: 0,
        kind: ParamKind::Direct,
        local_str_raw: false,
    };

    const LOCAL_STR_RAW: Self = Self {
        params: 0,
        kind: ParamKind::Direct,
        local_str_raw: true,
    };

    fn param(idx: u8) -> Self {
        Self {
            params: 1u64 << idx,
            kind: ParamKind::Direct,
            local_str_raw: false,
        }
    }

    fn is_empty(self) -> bool {
        self.params == 0 && !self.local_str_raw
    }

    fn join(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        Self {
            params: self.params | other.params,
            kind: self.kind.max(other.kind),
            local_str_raw: self.local_str_raw | other.local_str_raw,
        }
    }

    fn upgrade_str_raw(self) -> Self {
        if self.params != 0 {
            Self {
                params: self.params,
                kind: ParamKind::StrRaw,
                local_str_raw: self.local_str_raw,
            }
        } else {
            Self::LOCAL_STR_RAW
        }
    }

    fn upgrade_str_bytes(self) -> Self {
        if self.params != 0 {
            Self {
                params: self.params,
                kind: self.kind.max(ParamKind::StrBytes),
                local_str_raw: self.local_str_raw,
            }
        } else {
            self
        }
    }
}

fn for_each_bit(mut mask: u64, mut f: impl FnMut(u8)) {
    while mask != 0 {
        let bit = mask.trailing_zeros() as u8;
        f(bit);
        mask &= mask - 1;
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "single intra-function parameter taint propagation loop over all JIR OpKind variants"
)]
fn propagate_summary_taint(
    af: &ActiveFunc<'_>,
    facts: &FuncFacts,
    std_crate_ids: &BTreeSet<u64>,
    summaries: Option<&SummaryTable<'_>>,
) -> (Vec<ParamTaint>, Vec<ParamTaint>) {
    let func = af.func;
    let interns = af.interns;
    let reached = &af.reached;
    let ty_table = &interns.types;

    let mut val_taint: Vec<ParamTaint> = vec![ParamTaint::NONE; func.values.len()];
    // Tracks the pointer taint of exposed integer addresses so `(a as usize) - (b as usize)` can
    // resolve partner origins cleanly.
    let mut addr_taint: Vec<ParamTaint> = vec![ParamTaint::NONE; func.values.len()];
    let mut cell_taint: Vec<ParamTaint> = vec![ParamTaint::NONE; func.cells.len()];

    for (idx, param) in func.params.iter().enumerate() {
        if idx < 64 {
            val_taint[param.0 as usize] = ParamTaint::param(idx as u8);
        }
    }

    // Intra-function fixed point over SSA values, cells, and block params.
    for _ in 0..8 {
        let mut changed = false;
        for &b_idx in &facts.reached_indices {
            let block = &func.blocks[b_idx];
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        let next = cell_taint[cell.0 as usize].join(val_taint[v.0 as usize]);
                        if next != cell_taint[cell.0 as usize] {
                            cell_taint[cell.0 as usize] = next;
                            changed = true;
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        if let Some(cell) = facts.cell_alias[ptr.0 as usize] {
                            let next = cell_taint[cell.0 as usize].join(val_taint[v.0 as usize]);
                            if next != cell_taint[cell.0 as usize] {
                                cell_taint[cell.0 as usize] = next;
                                changed = true;
                            }
                        }
                        if let Some(base) = facts.val_alias[ptr.0 as usize] {
                            let next = val_taint[base.0 as usize].join(val_taint[v.0 as usize]);
                            if next != val_taint[base.0 as usize] {
                                val_taint[base.0 as usize] = next;
                                changed = true;
                            }
                        }
                    }
                    OpKind::SetField { base, field, v, .. } => {
                        let vt = val_taint[v.0 as usize];
                        if !vt.is_empty() {
                            let base_ty = func.values[*base].ty;
                            if !is_fmt_arguments_template_field(
                                ty_table,
                                interns,
                                base_ty,
                                *field as usize,
                                std_crate_ids,
                            ) {
                                let next = val_taint[base.0 as usize].join(vt);
                                if next != val_taint[base.0 as usize] {
                                    val_taint[base.0 as usize] = next;
                                    changed = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }

                let Some(res) = op.result else { continue };
                let r = res.0 as usize;
                let res_ty = func.values[res].ty;
                let mut next = val_taint[r];
                let mut next_addr = addr_taint[r];

                match &op.kind {
                    OpKind::Copy(v) | OpKind::Move(v) | OpKind::Materialize(v) => {
                        next = next.join(val_taint[v.0 as usize]);
                        next_addr = next_addr.join(addr_taint[v.0 as usize]);
                    }
                    OpKind::CellLoad(c) => {
                        next = next.join(cell_taint[c.0 as usize]);
                    }
                    OpKind::Deref(ptr) | OpKind::Field { base: ptr, .. } => {
                        next = next.join(val_taint[ptr.0 as usize]);
                    }
                    OpKind::BorrowView { root, .. } => {
                        let base = match root {
                            Root::Cell(c) => cell_taint[c.0 as usize],
                            Root::Value(v) => val_taint[v.0 as usize],
                        };
                        next = next.join(base);
                    }
                    OpKind::RawView { root, path, .. } => {
                        let (base_taint, base_ty) = match root {
                            Root::Cell(c) => (cell_taint[c.0 as usize], func.cells[*c].ty),
                            Root::Value(v) => (val_taint[v.0 as usize], func.values[*v].ty),
                        };
                        if is_const_str_ref(ty_table, base_ty)
                            && matches!(path.first(), Some(Proj::Deref))
                        {
                            next = next.join(base_taint.upgrade_str_raw());
                        } else {
                            next = next.join(base_taint);
                        }
                    }
                    OpKind::SliceView { ptr, .. } => {
                        next = next.join(val_taint[ptr.0 as usize]);
                    }
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        ..
                    } => {
                        next = next.join(val_taint[l.0 as usize]);
                    }
                    OpKind::Aggregate { ty, fields, .. } => {
                        // Propagate parameter taints across fields; do not carry `StrBytes` into
                        // user-defined ADTs (e.g. `SliceRead`) or `core::fmt::Arguments.template`.
                        let mut allow_str_bytes: Option<bool> = None;
                        let mut acc = ParamTaint::NONE;
                        for (idx, f) in fields.iter().enumerate() {
                            let ft = val_taint[f.0 as usize];
                            if ft.is_empty() {
                                continue;
                            }
                            if is_fmt_arguments_template_field(
                                ty_table,
                                interns,
                                *ty,
                                idx,
                                std_crate_ids,
                            ) {
                                continue;
                            }
                            if ft.kind == ParamKind::StrBytes
                                && !ft.local_str_raw
                                && !*allow_str_bytes.get_or_insert_with(|| {
                                    is_str_bytes_carrier(ty_table, *ty, std_crate_ids)
                                })
                            {
                                continue;
                            }
                            acc = acc.join(ft);
                        }
                        if !acc.is_empty() {
                            next = next.join(acc);
                        }
                    }
                    OpKind::Cast {
                        kind, v, from, to, ..
                    } => {
                        let vt = val_taint[v.0 as usize];
                        match kind {
                            CastKind::PointerExposeProvenance => {
                                next_addr = next_addr.join(vt);
                            }
                            CastKind::IntToInt => {
                                next_addr = next_addr.join(addr_taint[v.0 as usize]);
                            }
                            CastKind::Transmute => {
                                if is_const_str_ref(ty_table, *from) {
                                    if is_byte_slice_ref(ty_table, *to) {
                                        next = next.join(vt.upgrade_str_bytes());
                                    } else if is_str_raw_transmute_target(ty_table, *to) {
                                        next = next.join(vt.upgrade_str_raw());
                                    } else {
                                        next = next.join(vt);
                                    }
                                } else {
                                    next = next.join(vt);
                                }
                            }
                            _ => {
                                if is_const_str_ref(ty_table, *from) {
                                    if is_raw_ptr(ty_table, *to) {
                                        next = next.join(vt.upgrade_str_raw());
                                    } else if is_byte_slice_ref(ty_table, *to) {
                                        next = next.join(vt.upgrade_str_bytes());
                                    } else {
                                        next = next.join(vt);
                                    }
                                } else {
                                    next = next.join(vt);
                                }
                            }
                        }
                    }
                    OpKind::Intrinsic {
                        name: iname, args, ..
                    } => match interns.str(*iname) {
                        Some("offset" | "arith_offset" | "slice_get_unchecked") => {
                            if let Some(a0) = args.first() {
                                next = next.join(val_taint[a0.0 as usize]);
                            }
                        }
                        Some("transmute") => {
                            if let Some(a0) = args.first() {
                                let from = func.values[*a0].ty;
                                let vt = val_taint[a0.0 as usize];
                                if is_const_str_ref(ty_table, from) {
                                    if is_byte_slice_ref(ty_table, res_ty) {
                                        next = next.join(vt.upgrade_str_bytes());
                                    } else if is_str_raw_transmute_target(ty_table, res_ty) {
                                        next = next.join(vt.upgrade_str_raw());
                                    } else {
                                        next = next.join(vt);
                                    }
                                } else {
                                    next = next.join(vt);
                                }
                            }
                        }
                        _ => {}
                    },
                    OpKind::Call {
                        callee: Callee::Direct { link_name, .. },
                        args,
                        ..
                    } => {
                        if let Some(csum) =
                            summaries.and_then(|s| interns.str(*link_name).and_then(|n| s.get(n)))
                        {
                            if csum.has_return_flow() {
                                if csum.returns_str_raw {
                                    next = next.join(ParamTaint::LOCAL_STR_RAW);
                                }
                                if (csum.param_ret_str_raw
                                    | csum.param_ret_str_bytes
                                    | csum.param_ret_passthrough
                                    | csum.param_ret_addr)
                                    != 0
                                {
                                    for (i, a) in args.iter().enumerate() {
                                        if i >= 64 {
                                            break;
                                        }
                                        let bit = 1u64 << i;
                                        let at = val_taint[a.0 as usize];
                                        if csum.param_ret_str_raw & bit != 0 {
                                            next = next.join(at.upgrade_str_raw());
                                        }
                                        if csum.param_ret_str_bytes & bit != 0 {
                                            next = next.join(at.upgrade_str_bytes());
                                        }
                                        if csum.param_ret_passthrough & bit != 0 {
                                            next = next.join(at);
                                        }
                                        if csum.param_ret_addr & bit != 0 {
                                            next_addr = next_addr.join(at);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }

                // A safe `&str` or freshly-owned `String` is never an escaped raw pointer or
                // raw byte-slice view: downgrade `StrRaw`/`StrBytes` back to `Direct` on `&str`,
                // and clear provenance taint on owned `String`. Also do not carry `StrBytes` into
                // non-stdlib user ADTs (such as `serde_json::SliceRead`).
                if !next.is_empty() {
                    if is_const_str_ref(ty_table, res_ty) {
                        next = ParamTaint {
                            params: next.params,
                            kind: ParamKind::Direct,
                            local_str_raw: false,
                        };
                    } else if is_owned_string(ty_table, res_ty)
                        || (next.kind == ParamKind::StrBytes
                            && !next.local_str_raw
                            && !is_str_bytes_carrier(ty_table, res_ty, std_crate_ids))
                    {
                        next = ParamTaint::NONE;
                    }
                }

                if next != val_taint[r] {
                    val_taint[r] = next;
                    changed = true;
                }
                if next_addr != addr_taint[r] {
                    addr_taint[r] = next_addr;
                    changed = true;
                }
            }

            // Propagate across CFG edges to block parameters.
            let mut propagate_edge = |target: RBlockId, edge_args: &[ValueId]| {
                if edge_args.is_empty() || !reached.contains(&target) {
                    return;
                }
                let Some(tblock) = func.blocks.get(target) else {
                    return;
                };
                for (param, arg) in tblock.params.iter().zip(edge_args.iter()) {
                    let next = val_taint[param.0 as usize].join(val_taint[arg.0 as usize]);
                    if next != val_taint[param.0 as usize] {
                        val_taint[param.0 as usize] = next;
                        changed = true;
                    }
                    let next_a = addr_taint[param.0 as usize].join(addr_taint[arg.0 as usize]);
                    if next_a != addr_taint[param.0 as usize] {
                        addr_taint[param.0 as usize] = next_a;
                        changed = true;
                    }
                }
            };
            match &block.term {
                RTerm::Goto(t, args) => propagate_edge(*t, args),
                RTerm::Switch { cases, default, .. } => {
                    for (_, t, args) in cases {
                        propagate_edge(*t, args);
                    }
                    propagate_edge(default.0, &default.1);
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    propagate_edge(normal.0, &normal.1);
                    propagate_edge(unwind.0, &unwind.1);
                }
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
            }
        }
        if !changed {
            break;
        }
    }

    (val_taint, addr_taint)
}

#[allow(
    clippy::too_many_lines,
    reason = "single-pass observation collector pairs each JIR op kind with summary return recording"
)]
fn collect_summary_obs(
    af: &ActiveFunc<'_>,
    facts: &FuncFacts,
    val_taint: &[ParamTaint],
    addr_taint: &[ParamTaint],
    std_crate_ids: &BTreeSet<u64>,
    summaries: Option<&SummaryTable<'_>>,
    collect_obs: bool,
) -> (FuncSummary, Option<String>) {
    let name = af.name;
    let func = af.func;
    let interns = af.interns;
    let is_std = af.is_std;
    let ty_table = &interns.types;
    let ignore_obs = is_std_alignment_helper(name, is_std);

    let mut out = FuncSummary::default();
    let verbose = collect_obs && str_prov_debug_level() >= 2;
    let mut solo_reason: Option<String> = None;

    // Helper: record a pair comparison / offset_from between two parameter taints.
    let record_pair = |out: &mut FuncSummary,
                       solo_reason: &mut Option<String>,
                       a: ParamTaint,
                       b: ParamTaint,
                       a_is_null: bool,
                       b_is_null: bool,
                       why: &str| {
        if !collect_obs || ignore_obs || a_is_null || b_is_null || (a.is_empty() && b.is_empty()) {
            return;
        }
        let prev_solo = out.param_solo_obs;
        if a.local_str_raw || b.local_str_raw || a.params == 0 || b.params == 0 {
            out.param_solo_obs |= a.params | b.params;
        } else {
            for_each_bit(a.params, |p1| {
                for_each_bit(b.params, |p2| {
                    if p1 == p2 {
                        if a.kind == ParamKind::StrRaw || b.kind == ParamKind::StrRaw {
                            out.param_solo_obs |= 1u64 << p1;
                        }
                        // Otherwise same-parameter subtraction/comparison cancels out!
                    } else {
                        out.param_pair_obs.insert((p1.min(p2), p1.max(p2)));
                    }
                });
            });
        }
        if verbose && prev_solo == 0 && out.param_solo_obs != 0 && solo_reason.is_none() {
            *solo_reason = Some(format!("{why} ({a:?} vs {b:?})"));
        }
    };

    // Collect observations and return summaries across reachable blocks.
    for &b_idx in &facts.reached_indices {
        let block = &func.blocks[b_idx];
        for (o_idx, op) in block.all_ops().enumerate() {
            let prev_solo = out.param_solo_obs;
            match &op.kind {
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v,
                    ..
                } => {
                    if let Some(res) = op.result {
                        let vt = val_taint[v.0 as usize];
                        let can_ret_addr =
                            vt.params != 0 && vt.kind == ParamKind::Direct && !vt.local_str_raw;
                        if collect_obs || can_ret_addr {
                            let use_out = classify_exposed_addr_uses(func, facts, res);
                            if use_out.purely_returned {
                                if can_ret_addr {
                                    out.param_ret_addr |= vt.params;
                                } else if collect_obs && !ignore_obs {
                                    out.param_solo_obs |= vt.params;
                                }
                            } else if collect_obs {
                                if use_out.escapes_or_solo && !ignore_obs {
                                    out.param_solo_obs |= vt.params;
                                }
                                for partner in use_out.pair_partners {
                                    record_pair(
                                        &mut out,
                                        &mut solo_reason,
                                        vt,
                                        addr_taint[partner.0 as usize],
                                        false,
                                        facts.int_consts[partner.0 as usize] == Some(0),
                                        "expose_pair",
                                    );
                                }
                            }
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    from,
                    ..
                } if collect_obs && !ignore_obs => {
                    // Format-argument constructors like `Argument::new_pointer(&p)` coerce
                    // `<*const T as Pointer>::fmt` (which has `param_solo_obs & 1 != 0`) into a
                    // function pointer while storing param 0 (`&p`). Propagate that observation
                    // onto param 0 when param 0 is a reference/pointer.
                    if let Some(TypeKind::FnDef {
                        instance: Some(inst),
                        ..
                    }) = value::kind(ty_table, ty_table.peeled(*from))
                    {
                        if let Some(csum) = summaries
                            .and_then(|s| interns.str(inst.link_name).and_then(|n| s.get(n)))
                        {
                            if csum.param_solo_obs & 1 != 0 && !func.params.is_empty() {
                                let p0_ty = func.values[func.params[0]].ty;
                                if matches!(
                                    value::kind(ty_table, ty_table.peeled(p0_ty)),
                                    Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                                ) && !is_const_str_ref(ty_table, p0_ty)
                                {
                                    out.param_solo_obs |= 1;
                                }
                            }
                        }
                    }
                }
                OpKind::Binary {
                    op: bop, l, r, ty, ..
                } if collect_obs
                    && !ignore_obs
                    && is_ptr_cmp_op(*bop)
                    && is_raw_ptr(ty_table, *ty) =>
                {
                    record_pair(
                        &mut out,
                        &mut solo_reason,
                        val_taint[l.0 as usize],
                        val_taint[r.0 as usize],
                        facts.null_ptrs[l.0 as usize],
                        facts.null_ptrs[r.0 as usize],
                        "ptr_cmp",
                    );
                }
                OpKind::Intrinsic {
                    name: iname, args, ..
                } if collect_obs && !ignore_obs => {
                    if interns.str(*iname).is_some_and(is_offset_from_intrinsic) && args.len() >= 2
                    {
                        record_pair(
                            &mut out,
                            &mut solo_reason,
                            val_taint[args[0].0 as usize],
                            val_taint[args[1].0 as usize],
                            false,
                            false,
                            "offset_from",
                        );
                    }
                }
                OpKind::Call {
                    callee: Callee::Direct { link_name, .. },
                    args,
                    ..
                } => {
                    if let Some(csum) =
                        summaries.and_then(|s| interns.str(*link_name).and_then(|n| s.get(n)))
                    {
                        if collect_obs && !ignore_obs && csum.param_solo_obs != 0 {
                            for (i, a) in args.iter().enumerate() {
                                if i >= 64 {
                                    break;
                                }
                                if csum.param_solo_obs & (1u64 << i) != 0 {
                                    out.param_solo_obs |= val_taint[a.0 as usize].params;
                                }
                            }
                        }
                        if collect_obs && !ignore_obs {
                            for &(i, j) in &csum.param_pair_obs {
                                if let (Some(&ai), Some(&aj)) =
                                    (args.get(i as usize), args.get(j as usize))
                                {
                                    record_pair(
                                        &mut out,
                                        &mut solo_reason,
                                        val_taint[ai.0 as usize],
                                        val_taint[aj.0 as usize],
                                        facts.null_ptrs[ai.0 as usize],
                                        facts.null_ptrs[aj.0 as usize],
                                        interns.str(*link_name).unwrap_or("call_pair"),
                                    );
                                }
                            }
                        }
                        // If callee returned an exposed address via `param_ret_addr`, inspect
                        // how this function consumes that returned address.
                        if let Some(res) = op.result {
                            if csum.param_ret_addr != 0 {
                                let need_uses = collect_obs
                                    || args.iter().enumerate().any(|(i, a)| {
                                        i < 64 && (csum.param_ret_addr & (1u64 << i)) != 0 && {
                                            let at = val_taint[a.0 as usize];
                                            at.params != 0
                                                && at.kind == ParamKind::Direct
                                                && !at.local_str_raw
                                        }
                                    });
                                if need_uses {
                                    let use_out = classify_exposed_addr_uses(func, facts, res);
                                    for (i, a) in args.iter().enumerate() {
                                        if i >= 64 || (csum.param_ret_addr & (1u64 << i)) == 0 {
                                            continue;
                                        }
                                        let at = val_taint[a.0 as usize];
                                        if use_out.purely_returned {
                                            if at.params != 0
                                                && at.kind == ParamKind::Direct
                                                && !at.local_str_raw
                                            {
                                                out.param_ret_addr |= at.params;
                                            }
                                        } else if collect_obs {
                                            if use_out.escapes_or_solo && !ignore_obs {
                                                out.param_solo_obs |= at.params;
                                            }
                                            for partner in &use_out.pair_partners {
                                                record_pair(
                                                    &mut out,
                                                    &mut solo_reason,
                                                    at,
                                                    addr_taint[partner.0 as usize],
                                                    false,
                                                    facts.int_consts[partner.0 as usize] == Some(0),
                                                    "ret_addr_pair",
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            if verbose && prev_solo == 0 && out.param_solo_obs != 0 && solo_reason.is_none() {
                solo_reason = Some(format!("bb{}#op{o_idx}: {:?}", b_idx.0, op.kind));
            }
        }

        if !collect_obs || verbose {
            if let RTerm::Return(Some(ret_v)) = block.term {
                let ret_ty = func.values[ret_v].ty;
                let rt = val_taint[ret_v.0 as usize];
                if rt.params != 0 {
                    if is_const_str_ref(ty_table, ret_ty) {
                        out.param_ret_passthrough |= rt.params;
                    } else if is_owned_string(ty_table, ret_ty) {
                        // Fresh heap allocation; does not alias parameter provenance.
                    } else {
                        match rt.kind {
                            ParamKind::StrRaw => {
                                if is_std && is_byte_slice_ref(ty_table, ret_ty) {
                                    out.param_ret_str_bytes |= rt.params;
                                } else {
                                    out.param_ret_str_raw |= rt.params;
                                }
                            }
                            ParamKind::StrBytes => {
                                if is_str_bytes_carrier(ty_table, ret_ty, std_crate_ids) {
                                    out.param_ret_str_bytes |= rt.params;
                                }
                            }
                            ParamKind::Direct => {
                                for_each_bit(rt.params, |param| {
                                    let bit = 1u64 << param;
                                    // Special case: `String::as_bytes(&self) -> &[u8]` / `String::as_ptr(&self) -> *const u8`
                                    // access `self.vec` directly inside `alloc` without going through `&str`.
                                    let p_ty =
                                        func.params.get(param as usize).map(|v| func.values[*v].ty);
                                    if p_ty.is_some_and(|t| is_string_or_ref_string(ty_table, t)) {
                                        if is_raw_ptr(ty_table, ret_ty) {
                                            out.param_ret_str_raw |= bit;
                                        } else if is_byte_slice_ref(ty_table, ret_ty) {
                                            out.param_ret_str_bytes |= bit;
                                        } else {
                                            out.param_ret_passthrough |= bit;
                                        }
                                    } else {
                                        out.param_ret_passthrough |= bit;
                                    }
                                });
                            }
                        }
                    }
                }
                if rt.local_str_raw
                    && !is_const_str_ref(ty_table, ret_ty)
                    && !is_owned_string(ty_table, ret_ty)
                {
                    out.returns_str_raw = true;
                }
            }
        }
    }

    // Never let internal `core`/`alloc` single-`&str` helpers (like `str::is_ascii`, `count_chars`,
    // `str::len`, `fmt::Display`) claim `param_solo_obs` on a `&str` parameter. Provenance-observing
    // stdlib helpers either take raw pointers (`ptr::eq`, `offset_from`, `Pointer::fmt`) or compare
    // TWO `&str` parameters (`str::substr_range`, recorded in `param_pair_obs`).
    if collect_obs && is_std && out.param_solo_obs != 0 {
        for (i, p) in func.params.iter().enumerate() {
            if i < 64 && is_const_str_ref(ty_table, func.values[*p].ty) {
                out.param_solo_obs &= !(1u64 << i);
            }
        }
    }

    let debug_line = if verbose && out.param_solo_obs != 0 {
        Some(format!(
            "[str-prov:sum] `{}` solo={:#x} pair={:?} ret_pass={:#x} reason={}",
            name.as_str(),
            out.param_solo_obs,
            out.param_pair_obs,
            out.param_ret_passthrough,
            solo_reason.as_deref().unwrap_or("<none>"),
        ))
    } else {
        None
    };

    (out, debug_line)
}

// ============================================================================
// Phase 2: Origin-Sensitive Demand Detection (Non-Stdlib Functions Only)
// ============================================================================

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StrOrigin {
    /// Direct raw pointer from `&str` (or `String::as_ptr`).
    StrRaw(u32),
    /// Byte slice `&[u8]` derived from one specific `str::as_bytes()` / `String::as_bytes()` site.
    StrBytes(u32),
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum DemandTaint {
    #[default]
    None,
    One(StrOrigin),
    Multi,
}

impl DemandTaint {
    fn is_tainted(self) -> bool {
        !matches!(self, Self::None)
    }

    fn is_str_raw_or_multi(self) -> bool {
        matches!(self, Self::One(StrOrigin::StrRaw(_)) | Self::Multi)
    }

    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::None, x) | (x, Self::None) => x,
            (Self::One(a), Self::One(b)) if a == b => Self::One(a),
            _ => Self::Multi,
        }
    }
}

fn same_single_str_bytes(a: DemandTaint, b: DemandTaint) -> bool {
    matches!(
        (a, b),
        (
            DemandTaint::One(StrOrigin::StrBytes(s1)),
            DemandTaint::One(StrOrigin::StrBytes(s2))
        ) if s1 == s2
    )
}

fn site_id(b_idx: RBlockId, o_idx: usize) -> u32 {
    (b_idx.0 << 16) ^ (o_idx as u32)
}

struct DemandHit {
    reason: String,
    may_observe_string: bool,
}

/// Lazily-evaluated per-value boolean flags queried by [`check_demand_op`] only when a demand hit
/// needs to check `from_string` or `const_or_static_str` origin.
enum LazyFlags<'a, 'b> {
    Fixed(&'a [bool]),
    FromString {
        af: &'a ActiveFunc<'b>,
        summaries: &'a SummaryTable<'b>,
        computed: Option<Vec<bool>>,
    },
}

impl LazyFlags<'_, '_> {
    fn get(&mut self, v: ValueId) -> bool {
        match self {
            Self::Fixed(flags) => flags[v.0 as usize],
            Self::FromString {
                af,
                summaries,
                computed,
            } => {
                let flags =
                    computed.get_or_insert_with(|| propagate_from_string(af, &af.facts, summaries));
                flags[v.0 as usize]
            }
        }
    }
}

fn detect_func_demands<'a>(
    af: &ActiveFunc<'a>,
    std_crate_ids: &BTreeSet<u64>,
    summaries: &SummaryTable<'a>,
) -> (Vec<DemandHit>, Option<Vec<bool>>) {
    let func = af.func;
    let interns = af.interns;
    let ty_table = &interns.types;
    let facts = &af.facts;
    let (val_taint, addr_taint) = propagate_demand_taint(af, facts, std_crate_ids, summaries);
    let mut flags = LazyFlags::FromString {
        af,
        summaries,
        computed: None,
    };

    let mut hits = Vec::new();
    // Check demand sinks across all reachable blocks of this non-stdlib function.
    for &b_idx in &facts.reached_indices {
        let block = &func.blocks[b_idx];
        for (o_idx, op) in block.all_ops().enumerate() {
            if let Some(hit) = check_demand_op(
                func,
                interns,
                ty_table,
                facts,
                &val_taint,
                &addr_taint,
                &mut flags,
                summaries,
                b_idx,
                o_idx,
                op,
            ) {
                hits.push(hit);
            }
        }
    }

    let from_string = match flags {
        LazyFlags::FromString { computed, .. } => computed,
        LazyFlags::Fixed(_) => None,
    };
    (hits, from_string)
}

fn propagate_from_string(
    af: &ActiveFunc<'_>,
    facts: &FuncFacts,
    summaries: &SummaryTable<'_>,
) -> Vec<bool> {
    let func = af.func;
    let interns = af.interns;
    let reached = &af.reached;
    let ty_table = &interns.types;

    let mut val_fs = vec![false; func.values.len()];
    let mut cell_fs = vec![false; func.cells.len()];

    for (idx, val) in func.values.iter().enumerate() {
        if is_string_or_ref_string(ty_table, val.ty) {
            val_fs[idx] = true;
        }
    }
    for (idx, cell) in func.cells.iter().enumerate() {
        if is_string_or_ref_string(ty_table, cell.ty) {
            cell_fs[idx] = true;
        }
    }

    for _ in 0..8 {
        let mut changed = false;
        for &b_idx in &facts.reached_indices {
            let block = &func.blocks[b_idx];
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        if val_fs[v.0 as usize] && !cell_fs[cell.0 as usize] {
                            cell_fs[cell.0 as usize] = true;
                            changed = true;
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        if val_fs[v.0 as usize] {
                            if let Some(cell) = facts.cell_alias[ptr.0 as usize] {
                                if !cell_fs[cell.0 as usize] {
                                    cell_fs[cell.0 as usize] = true;
                                    changed = true;
                                }
                            }
                            if let Some(base) = facts.val_alias[ptr.0 as usize] {
                                if !val_fs[base.0 as usize] {
                                    val_fs[base.0 as usize] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    OpKind::SetField { base, v, .. }
                        if val_fs[v.0 as usize] && !val_fs[base.0 as usize] =>
                    {
                        val_fs[base.0 as usize] = true;
                        changed = true;
                    }
                    _ => {}
                }

                let Some(res) = op.result else { continue };
                let r = res.0 as usize;
                if val_fs[r] {
                    continue;
                }
                let next = match &op.kind {
                    OpKind::Copy(v)
                    | OpKind::Move(v)
                    | OpKind::Materialize(v)
                    | OpKind::Deref(v)
                    | OpKind::Field { base: v, .. }
                    | OpKind::SliceView { ptr: v, .. }
                    | OpKind::Cast { v, .. } => val_fs[v.0 as usize],
                    OpKind::CellLoad(c) => cell_fs[c.0 as usize],
                    OpKind::BorrowView { root, .. } | OpKind::RawView { root, .. } => match root {
                        Root::Cell(c) => cell_fs[c.0 as usize],
                        Root::Value(v) => val_fs[v.0 as usize],
                    },
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        ..
                    } => val_fs[l.0 as usize],
                    OpKind::Aggregate { fields, .. } => fields.iter().any(|f| val_fs[f.0 as usize]),
                    OpKind::Intrinsic { name, args, .. } => {
                        matches!(
                            interns.str(*name),
                            Some("offset" | "arith_offset" | "slice_get_unchecked" | "transmute")
                        ) && args.first().is_some_and(|a| val_fs[a.0 as usize])
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if matches!(
                            semantic,
                            CallSemantic::Standard(
                                StandardOperation::StringAsStr | StandardOperation::NativeStrAsStr
                            )
                        ) {
                            true
                        } else if let Callee::Direct { link_name, .. } = callee {
                            if let Some(csum) =
                                interns.str(*link_name).and_then(|s| summaries.get(s))
                            {
                                let flow_mask = csum.param_ret_passthrough
                                    | csum.param_ret_str_raw
                                    | csum.param_ret_str_bytes
                                    | csum.param_ret_addr;
                                args.iter().enumerate().any(|(i, a)| {
                                    i < 64 && (flow_mask & (1u64 << i)) != 0 && val_fs[a.0 as usize]
                                })
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    }
                    _ => false,
                };
                if next {
                    val_fs[r] = true;
                    changed = true;
                }
            }

            let mut propagate_edge = |target: RBlockId, edge_args: &[ValueId]| {
                if edge_args.is_empty() || !reached.contains(&target) {
                    return;
                }
                let Some(tblock) = func.blocks.get(target) else {
                    return;
                };
                for (param, arg) in tblock.params.iter().zip(edge_args.iter()) {
                    if val_fs[arg.0 as usize] && !val_fs[param.0 as usize] {
                        val_fs[param.0 as usize] = true;
                        changed = true;
                    }
                }
            };
            match &block.term {
                RTerm::Goto(t, args) => propagate_edge(*t, args),
                RTerm::Switch { cases, default, .. } => {
                    for (_, t, args) in cases {
                        propagate_edge(*t, args);
                    }
                    propagate_edge(default.0, &default.1);
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    propagate_edge(normal.0, &normal.1);
                    propagate_edge(unwind.0, &unwind.1);
                }
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
            }
        }
        if !changed {
            break;
        }
    }

    val_fs
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StrLeafCount {
    Zero,
    One,
    Many,
}

impl StrLeafCount {
    fn add(self, other: Self) -> Self {
        match (self, other) {
            (Self::Zero, x) | (x, Self::Zero) => x,
            _ => Self::Many,
        }
    }

    fn is_many(self) -> bool {
        self == Self::Many
    }
}

fn count_type_str_leaves(
    table: &TypeTable,
    ty: TypeId,
    seen: &mut BTreeSet<TypeId>,
) -> StrLeafCount {
    let peeled = table.peeled(ty);
    if is_const_str_ref(table, peeled) {
        return StrLeafCount::One;
    }
    if !seen.insert(peeled) {
        return StrLeafCount::Zero;
    }
    let count = match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Str) => StrLeafCount::One,
        Some(TypeKind::Reference { pointee, mutable }) => {
            if *mutable && value::is_str(table, *pointee) {
                StrLeafCount::Zero
            } else {
                count_type_str_leaves(table, *pointee, seen)
            }
        }
        Some(TypeKind::RawPointer { pointee, .. }) => {
            if count_type_str_leaves(table, *pointee, seen) == StrLeafCount::Zero {
                StrLeafCount::Zero
            } else {
                StrLeafCount::Many
            }
        }
        Some(TypeKind::Closure { upvars, .. }) => {
            upvars.iter().fold(StrLeafCount::Zero, |acc, &u| {
                acc.add(count_type_str_leaves(table, u, seen))
            })
        }
        Some(TypeKind::Dynamic { .. }) => StrLeafCount::Many,
        Some(TypeKind::Slice(elem)) => {
            if count_type_str_leaves(table, *elem, seen) == StrLeafCount::Zero {
                StrLeafCount::Zero
            } else {
                StrLeafCount::Many
            }
        }
        Some(TypeKind::Array { element, length }) => {
            if *length == 0 {
                StrLeafCount::Zero
            } else {
                let inner = count_type_str_leaves(table, *element, seen);
                if inner == StrLeafCount::Zero {
                    StrLeafCount::Zero
                } else if *length == 1 {
                    inner
                } else {
                    StrLeafCount::Many
                }
            }
        }
        Some(TypeKind::Tuple(elems)) => elems.iter().fold(StrLeafCount::Zero, |acc, &e| {
            acc.add(count_type_str_leaves(table, e, seen))
        }),
        Some(TypeKind::Adt {
            form,
            variants,
            args,
            ..
        }) => {
            if is_owned_string(table, peeled) {
                StrLeafCount::Zero
            } else if variants.is_empty() {
                args.iter().fold(StrLeafCount::Zero, |acc, &a| {
                    if count_type_str_leaves(table, a, seen) == StrLeafCount::Zero {
                        acc
                    } else {
                        StrLeafCount::Many
                    }
                })
            } else {
                let mut worst = StrLeafCount::Zero;
                for v in variants {
                    let v_count = v.fields.iter().fold(StrLeafCount::Zero, |acc, f| {
                        acc.add(count_type_str_leaves(table, f.ty, seen))
                    });
                    if matches!(form, NominalForm::Union) {
                        worst = worst.add(v_count);
                    } else {
                        worst = match (worst, v_count) {
                            (StrLeafCount::Many, _) | (_, StrLeafCount::Many) => StrLeafCount::Many,
                            (StrLeafCount::One, _) | (_, StrLeafCount::One) => StrLeafCount::One,
                            (StrLeafCount::Zero, StrLeafCount::Zero) => StrLeafCount::Zero,
                        };
                    }
                }
                worst
            }
        }
        _ => StrLeafCount::Zero,
    };
    seen.remove(&peeled);
    count
}

fn func_param_str_leaves(af: &ActiveFunc<'_>) -> StrLeafCount {
    let table = &af.interns.types;
    af.func
        .params
        .iter()
        .fold(StrLeafCount::Zero, |acc, &param| {
            let mut seen = BTreeSet::new();
            acc.add(count_type_str_leaves(
                table,
                af.func.values[param].ty,
                &mut seen,
            ))
        })
}

fn visit_const_fn_refs<'a, F: FnMut(&'a str)>(tree: &ConstTree, interns: &'a Interns, f: &mut F) {
    match tree {
        ConstTree::Global {
            target: GlobalReference::Function { link_name, .. },
            ..
        } => {
            if let Some(name) = interns.str(*link_name) {
                f(name);
            }
        }
        ConstTree::Aggregate(items) | ConstTree::Slice(items) => {
            for item in items {
                visit_const_fn_refs(item, interns, f);
            }
        }
        ConstTree::Variant { fields, .. } => {
            for field in fields {
                visit_const_fn_refs(field, interns, f);
            }
        }
        ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
            visit_const_fn_refs(inner, interns, f);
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

fn collect_const_fn_refs<'a>(tree: &ConstTree, interns: &'a Interns, out: &mut BTreeSet<&'a str>) {
    visit_const_fn_refs(tree, interns, &mut |name| {
        out.insert(name);
    });
}

fn collect_table_address_taken_funcs(table: &BTreeMap<JsName, LinkItem>) -> HashSet<&str> {
    let mut taken = HashSet::new();
    for item in table.values() {
        let (Some(body), Some(interns)) = (item.jir.body.as_ref(), item.jir.interns()) else {
            continue;
        };
        match &body.kind {
            BodyKind::Vtable { entries, .. } => {
                for entry in entries {
                    match entry {
                        VtableEntry::Drop(Some(d)) | VtableEntry::Method(d) => {
                            if let Some(name) = interns.str(d.link_name) {
                                taken.insert(name);
                            }
                        }
                        _ => {}
                    }
                }
            }
            BodyKind::Static { init, .. } => {
                visit_const_fn_refs(init, interns, &mut |name| {
                    taken.insert(name);
                });
            }
            BodyKind::Function { .. } => {}
        }
    }
    taken
}

/// Checks whether any `String`-derived `&str` flows into a multi-`&str`-leaf provenance cone
/// (e.g. `Pair(s1.as_str(), s2.as_str())` passed to a helper that compares `p.0` and `p.1`),
/// or whether any function in that cone is address-taken / indirectly callable.
fn check_multi_leaf_string_provenance<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    active_funcs: &[ActiveFunc<'a>],
    summaries: &SummaryTable<'a>,
    trigger_funcs: &BTreeSet<JsName>,
    func_from_string: &HashMap<&str, Vec<bool>>,
) -> bool {
    let by_name: HashMap<&'a str, &ActiveFunc<'a>> = active_funcs
        .iter()
        .map(|af| (af.name.as_str(), af))
        .collect();
    let mut address_taken = collect_table_address_taken_funcs(table);

    let per_func = crate::par::map(active_funcs, |af| {
        let ty_table = &af.interns.types;
        let mut direct_callees: Vec<&'a str> = Vec::new();
        let mut fn_ptrs: Vec<&'a str> = Vec::new();
        for &b_idx in &af.facts.reached_indices {
            for op in af.func.blocks[b_idx].all_ops() {
                match &op.kind {
                    OpKind::Call {
                        callee: Callee::Direct { link_name, .. },
                        ..
                    } => {
                        if let Some(callee) = af.interns.str(*link_name) {
                            direct_callees.push(callee);
                        }
                    }
                    OpKind::Const(tree) => {
                        visit_const_fn_refs(tree, af.interns, &mut |name| {
                            fn_ptrs.push(name);
                        });
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v,
                        ..
                    } => {
                        let ty = ty_table.peeled(af.func.values[*v].ty);
                        if let Some(TypeKind::FnDef {
                            instance: Some(d), ..
                        }) = ty_table.get(ty).map(|d| &d.kind)
                        {
                            if let Some(name) = af.interns.str(d.link_name) {
                                fn_ptrs.push(name);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        direct_callees.sort_unstable();
        direct_callees.dedup();
        (direct_callees, fn_ptrs)
    });

    let mut callers_of: HashMap<&'a str, Vec<&ActiveFunc<'a>>> = HashMap::new();
    for (af, (direct_callees, fn_ptrs)) in active_funcs.iter().zip(per_func) {
        for callee in direct_callees {
            callers_of.entry(callee).or_default().push(af);
        }
        address_taken.extend(fn_ptrs);
    }

    // Collect every function in the upward provenance cone where parameters can carry multiple
    // `&str` leaves or observed provenance across arguments.
    let mut multi_leaf_cone: HashSet<&str> = HashSet::new();
    let mut queue: VecDeque<&str> = VecDeque::new();
    for name in trigger_funcs {
        if let Some(&af) = by_name.get(name.as_str()) {
            let sum = summaries.get(name.as_str());
            let needs_caller = func_param_str_leaves(af).is_many()
                || sum.is_some_and(|s| s.param_solo_obs != 0 || !s.param_pair_obs.is_empty());
            if needs_caller {
                if address_taken.contains(af.name.as_str()) {
                    return true;
                }
                if multi_leaf_cone.insert(af.name.as_str()) {
                    queue.push_back(af.name.as_str());
                }
            }
        }
    }
    let mut from_string_cache: HashMap<&str, Vec<bool>> = HashMap::new();
    while let Some(callee_name) = queue.pop_front() {
        if let Some(callers) = callers_of.get(callee_name) {
            for &caller in callers {
                let fs: &[bool] = if let Some(v) = func_from_string.get(caller.name.as_str()) {
                    v.as_slice()
                } else {
                    from_string_cache
                        .entry(caller.name.as_str())
                        .or_insert_with(|| propagate_from_string(caller, &caller.facts, summaries))
                        .as_slice()
                };
                // Check if `caller` passes a `from_string` value into `callee_name`.
                for &b_idx in &caller.facts.reached_indices {
                    for op in caller.func.blocks[b_idx].all_ops() {
                        if let OpKind::Call {
                            callee: Callee::Direct { link_name, .. },
                            args,
                            ..
                        } = &op.kind
                        {
                            if caller.interns.str(*link_name) == Some(callee_name)
                                && args.iter().any(|a| fs[a.0 as usize])
                            {
                                return true;
                            }
                        }
                    }
                }
                let sum = summaries.get(caller.name.as_str());
                let needs_caller = func_param_str_leaves(caller).is_many()
                    || sum.is_some_and(|s| s.param_solo_obs != 0 || !s.param_pair_obs.is_empty());
                if needs_caller {
                    if address_taken.contains(caller.name.as_str()) {
                        return true;
                    }
                    if multi_leaf_cone.insert(caller.name.as_str()) {
                        queue.push_back(caller.name.as_str());
                    }
                }
            }
        }
    }

    false
}

fn ty_may_carry_str(table: &TypeTable, ty: TypeId) -> bool {
    fn walk(table: &TypeTable, ty: TypeId, seen: &mut BTreeSet<TypeId>) -> bool {
        let peeled = table.peeled(ty);
        if !seen.insert(peeled) {
            return false;
        }
        if value::is_const_str_ptr(table, peeled) {
            return true;
        }
        let Some(desc) = table.get(peeled) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Dynamic { .. } | TypeKind::FnPtr { .. } => true,
            // Bare unsized `str` (behind `&mut str`, `*const str`, `*mut str`, `Box<str>`,
            // `Rc<str>`, `Arc<str>`, or a DST struct tail) always uses fat-slice representation in
            // both modes; only shared `&str` (`is_const_str_ptr` above) changes across `R`/`!R`.
            TypeKind::Str => false,
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                walk(table, *pointee, seen)
            }
            TypeKind::Tuple(elems) => elems.iter().any(|e| walk(table, *e, seen)),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                walk(table, *element, seen)
            }
            TypeKind::Adt { args, .. } => {
                if is_owned_string(table, peeled) {
                    return false;
                }
                args.iter().any(|a| walk(table, *a, seen))
                    || table
                        .variants(peeled)
                        .iter()
                        .any(|v| v.fields.iter().any(|f| walk(table, f.ty, seen)))
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                upvars.iter().any(|u| walk(table, *u, seen))
            }
            TypeKind::Coroutine {
                upvars,
                saved_locals,
                ..
            } => upvars
                .iter()
                .copied()
                .chain(saved_locals.iter().map(|(_, t)| *t))
                .any(|u| walk(table, u, seen)),
            _ => false,
        }
    }
    walk(table, ty, &mut BTreeSet::new())
}

fn func_has_mut_str_param(af: &ActiveFunc<'_>) -> bool {
    let table = &af.interns.types;
    af.func.params.iter().any(|&p| {
        let ty = table.peeled(af.func.values[p].ty);
        matches!(
            table.get(ty).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, mutable: true } | TypeKind::RawPointer { pointee, mutable: true })
                if ty_may_carry_str(table, *pointee)
        )
    })
}

fn func_sig_may_carry_str(af: &ActiveFunc<'_>) -> bool {
    let table = &af.interns.types;
    ty_may_carry_str(table, af.func.sig.result)
        || af
            .func
            .params
            .iter()
            .any(|&p| ty_may_carry_str(table, af.func.values[p].ty))
}

fn region_disabled_by_env() -> bool {
    std::env::var("JSC_FAT_STR_REGION").ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false"
        )
    })
}

fn collect_const_vtable_and_static_refs<'a>(
    tree: &ConstTree,
    interns: &'a Interns,
    vtables: &mut BTreeSet<&'a str>,
    statics: &mut BTreeSet<&'a str>,
) {
    match tree {
        ConstTree::Dyn { data, vtable, .. } => {
            if let Some(name) = interns.str(*vtable) {
                vtables.insert(name);
            }
            collect_const_vtable_and_static_refs(data, interns, vtables, statics);
        }
        ConstTree::Global {
            target: GlobalReference::Static { link_name, .. },
            ..
        }
        | ConstTree::StaticField {
            target: GlobalReference::Static { link_name, .. },
            ..
        }
        | ConstTree::StaticSlice {
            target: GlobalReference::Static { link_name, .. },
            ..
        } => {
            if let Some(name) = interns.str(*link_name) {
                statics.insert(name);
            }
        }
        ConstTree::Aggregate(items) | ConstTree::Slice(items) => {
            for item in items {
                collect_const_vtable_and_static_refs(item, interns, vtables, statics);
            }
        }
        ConstTree::Variant { fields, .. } => {
            for field in fields {
                collect_const_vtable_and_static_refs(field, interns, vtables, statics);
            }
        }
        ConstTree::Reference(inner) => {
            collect_const_vtable_and_static_refs(inner, interns, vtables, statics);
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

fn collect_unsize_vtables<'a>(
    ty_table: &TypeTable,
    vtables_index: &crate::lower::js::unsize::VtableIndex,
    all_vtable_names: &HashSet<&'a str>,
    src_ty: TypeId,
    dst_ty: TypeId,
    out: &mut BTreeSet<&'a str>,
    depth: u32,
) {
    collect_unsize_vtables_with(
        ty_table,
        src_ty,
        dst_ty,
        &mut |concrete, principal| {
            vtables_index
                .get(&(concrete, principal))
                .and_then(|vname| all_vtable_names.get(vname.as_str()).copied())
        },
        out,
        depth,
    );
}

fn native_body_mentions_any(stmts: &[crate::jsast::Stmt], targets: &BTreeSet<JsName>) -> bool {
    struct Finder<'a> {
        targets: &'a BTreeSet<JsName>,
        found: bool,
    }
    impl crate::jsast::Visit for Finder<'_> {
        fn visit_expr(&mut self, expr: &crate::jsast::Expr) {
            if self.found {
                return;
            }
            if let crate::jsast::Expr::Ident(name) = expr {
                if self.targets.contains(name.as_str()) {
                    self.found = true;
                    return;
                }
            }
            crate::jsast::walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        targets,
        found: false,
    };
    for stmt in stmts {
        crate::jsast::Visit::visit_stmt(&mut finder, stmt);
        if finder.found {
            return true;
        }
    }
    false
}

fn is_pure_non_ptr_scalar(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    if table.is_zst(peeled) {
        return true;
    }
    matches!(
        value::kind(table, peeled),
        Some(
            TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float { .. }
                | TypeKind::Never
        )
    )
}

/// Checks whether any constant `&str` or `static` reference flows into a provenance demand inside
/// any trigger function. Used to prove that a single-`&str`-parameter `$b2f` entry adapter cannot
/// disturb comparisons against module-level constants/statics.
fn any_const_or_static_str_in_demands(
    active_funcs: &[ActiveFunc<'_>],
    trigger_funcs: &BTreeSet<JsName>,
    std_crate_ids: &BTreeSet<u64>,
    summaries: &SummaryTable<'_>,
) -> bool {
    fn tree_has_const_or_static_str(tree: &ConstTree) -> bool {
        match tree {
            ConstTree::Str(_)
            | ConstTree::Global {
                target: GlobalReference::Static { .. },
                ..
            }
            | ConstTree::StaticField {
                target: GlobalReference::Static { .. },
                ..
            }
            | ConstTree::StaticSlice {
                target: GlobalReference::Static { .. },
                ..
            } => true,
            ConstTree::Aggregate(items) | ConstTree::Slice(items) => {
                items.iter().any(tree_has_const_or_static_str)
            }
            ConstTree::Variant { fields, .. } => fields.iter().any(tree_has_const_or_static_str),
            ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
                tree_has_const_or_static_str(inner)
            }
            _ => false,
        }
    }

    for af in active_funcs {
        if !trigger_funcs.contains(af.name) {
            continue;
        }
        let func = af.func;
        let facts = &af.facts;
        let reached = &af.reached;
        let mut val_cs = vec![false; func.values.len()];
        let mut cell_cs = vec![false; func.cells.len()];

        for _ in 0..8 {
            let mut changed = false;
            for &b_idx in &facts.reached_indices {
                let block = &func.blocks[b_idx];
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::CellStore { cell, v } => {
                            if val_cs[v.0 as usize] && !cell_cs[cell.0 as usize] {
                                cell_cs[cell.0 as usize] = true;
                                changed = true;
                            }
                        }
                        OpKind::StoreThrough { ptr, v } => {
                            if val_cs[v.0 as usize] {
                                if let Some(c) = facts.cell_alias[ptr.0 as usize] {
                                    if !cell_cs[c.0 as usize] {
                                        cell_cs[c.0 as usize] = true;
                                        changed = true;
                                    }
                                }
                                if let Some(b) = facts.val_alias[ptr.0 as usize] {
                                    if !val_cs[b.0 as usize] {
                                        val_cs[b.0 as usize] = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                        OpKind::SetField { base, v, .. }
                            if val_cs[v.0 as usize] && !val_cs[base.0 as usize] =>
                        {
                            val_cs[base.0 as usize] = true;
                            changed = true;
                        }
                        _ => {}
                    }
                    let Some(res) = op.result else { continue };
                    let r = res.0 as usize;
                    if val_cs[r] {
                        continue;
                    }
                    let tainted = match &op.kind {
                        OpKind::Const(tree) => tree_has_const_or_static_str(tree),
                        OpKind::Copy(v)
                        | OpKind::Move(v)
                        | OpKind::Materialize(v)
                        | OpKind::Deref(v)
                        | OpKind::Field { base: v, .. }
                        | OpKind::SliceView { ptr: v, .. }
                        | OpKind::Cast { v, .. } => val_cs[v.0 as usize],
                        OpKind::CellLoad(c) => cell_cs[c.0 as usize],
                        OpKind::BorrowView { root, .. } | OpKind::RawView { root, .. } => {
                            match root {
                                Root::Cell(c) => cell_cs[c.0 as usize],
                                Root::Value(v) => val_cs[v.0 as usize],
                            }
                        }
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l,
                            ..
                        } => val_cs[l.0 as usize],
                        OpKind::Aggregate { fields, .. } => {
                            fields.iter().any(|f| val_cs[f.0 as usize])
                        }
                        OpKind::Intrinsic { args, .. } => {
                            args.first().is_some_and(|a| val_cs[a.0 as usize])
                        }
                        OpKind::Call {
                            callee: Callee::Direct { link_name, .. },
                            args,
                            ..
                        } => af
                            .interns
                            .str(*link_name)
                            .and_then(|s| summaries.get(s))
                            .is_some_and(|csum| {
                                let mask = csum.param_ret_passthrough
                                    | csum.param_ret_str_bytes
                                    | csum.param_ret_str_raw
                                    | csum.param_ret_addr;
                                mask != 0
                                    && args.iter().enumerate().any(|(i, a)| {
                                        i < 64 && (mask & (1u64 << i)) != 0 && val_cs[a.0 as usize]
                                    })
                            }),
                        _ => false,
                    };
                    if tainted {
                        val_cs[r] = true;
                        changed = true;
                    }
                }
                let mut prop_edge = |target: RBlockId, edge_args: &[ValueId]| {
                    if edge_args.is_empty() || !reached.contains(&target) {
                        return;
                    }
                    let Some(tb) = func.blocks.get(target) else {
                        return;
                    };
                    for (param, arg) in tb.params.iter().zip(edge_args.iter()) {
                        if val_cs[arg.0 as usize] && !val_cs[param.0 as usize] {
                            val_cs[param.0 as usize] = true;
                            changed = true;
                        }
                    }
                };
                match &block.term {
                    RTerm::Goto(t, args) => prop_edge(*t, args),
                    RTerm::Switch { cases, default, .. } => {
                        for (_, t, args) in cases {
                            prop_edge(*t, args);
                        }
                        prop_edge(default.0, &default.1);
                    }
                    RTerm::Invoke { normal, unwind, .. } => {
                        prop_edge(normal.0, &normal.1);
                        prop_edge(unwind.0, &unwind.1);
                    }
                    RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
                }
            }
            if !changed {
                break;
            }
        }

        let (val_taint, addr_taint) = propagate_demand_taint(af, facts, std_crate_ids, summaries);
        let mut flags = LazyFlags::Fixed(&val_cs);
        for &b_idx in &facts.reached_indices {
            for (o_idx, op) in func.blocks[b_idx].all_ops().enumerate() {
                if let Some(hit) = check_demand_op(
                    func,
                    af.interns,
                    &af.interns.types,
                    facts,
                    &val_taint,
                    &addr_taint,
                    &mut flags,
                    summaries,
                    b_idx,
                    o_idx,
                    op,
                ) {
                    if hit.may_observe_string {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Computes a sound region-scoped `fat_str` partition over the post-Phase-O reachable call graph.
///
/// Fails closed (`FatStrRegion::default()`, `enabled = false`) whenever:
/// - `JSC_STR_PROVENANCE=fat` or `JSC_FAT_STR_REGION=off` is set;
/// - any exported or root item is pulled into `R`;
/// - any non-entry function in `R_up` is address-taken or lacks callers;
/// - any `&str`-carrying non-vtable function pointer or `static` is shared across `R` and `!R`;
/// - any shared downward callee is missing an `Ok(Func)` body or already committed in `native_bodies`;
/// - or no functions remain outside `R`.
#[allow(
    clippy::too_many_lines,
    reason = "single end-to-end sound region closure + fail-closed invariant checker"
)]
pub fn compute_fat_region(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    vtables_index: &crate::lower::js::unsize::VtableIndex,
    extra_roots: &[String],
    native_string_enabled: bool,
    fast_str_hooks_enabled: bool,
) -> FatStrRegion {
    compute_fat_region_with_mode(
        table,
        funcs,
        native_bodies,
        vtables_index,
        extra_roots,
        native_string_enabled,
        fast_str_hooks_enabled,
        env_mode(),
    )
}

struct FuncRegionRefs<'a, 'n> {
    callees: BTreeSet<&'a str>,
    repr_refs: BTreeSet<&'n str>,
    vtables: BTreeSet<&'a str>,
    statics: BTreeSet<&'a str>,
    fn_ptrs: BTreeSet<&'a str>,
}

fn collect_func_region_refs<'a, 'n>(
    active_funcs: &[ActiveFunc<'a>],
    by_name: &HashMap<&'a str, &ActiveFunc<'a>>,
    native_bodies: &'n BTreeMap<JsName, NativeBody>,
    vtables_index: &crate::lower::js::unsize::VtableIndex,
    all_vtable_names: &HashSet<&'a str>,
) -> Vec<FuncRegionRefs<'a, 'n>> {
    crate::par::map(active_funcs, |af| {
        let ty_table = &af.interns.types;
        let mut callees: BTreeSet<&'a str> = BTreeSet::new();
        let mut repr_refs: BTreeSet<&'n str> = BTreeSet::new();
        let mut vtables: BTreeSet<&'a str> = BTreeSet::new();
        let mut statics: BTreeSet<&'a str> = BTreeSet::new();
        let mut fn_ptrs: BTreeSet<&'a str> = BTreeSet::new();
        for &b_idx in &af.facts.reached_indices {
            for op in af.func.blocks[b_idx].all_ops() {
                match &op.kind {
                    OpKind::Call {
                        callee: Callee::Direct { link_name, .. },
                        ..
                    }
                    | OpKind::Drop {
                        glue: DropGlue::Direct { link_name, .. },
                        ..
                    } => {
                        if let Some(callee) = af.interns.str(*link_name) {
                            if by_name.contains_key(callee) {
                                callees.insert(callee);
                            } else if !native_bodies.is_empty() {
                                if let Some((rk, _)) = native_bodies.get_key_value(callee) {
                                    repr_refs.insert(rk.as_str());
                                }
                            }
                        }
                    }
                    OpKind::Const(tree) => {
                        collect_const_vtable_and_static_refs(
                            tree,
                            af.interns,
                            &mut vtables,
                            &mut statics,
                        );
                        collect_const_fn_refs(tree, af.interns, &mut fn_ptrs);
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v,
                        from,
                        to,
                    } => {
                        let src_ty = af.func.values[*v].ty;
                        let peeled_src = ty_table.peeled(src_ty);
                        if let Some(TypeKind::FnDef {
                            instance: Some(d), ..
                        }) = ty_table.get(peeled_src).map(|d| &d.kind)
                        {
                            if let Some(name) = af.interns.str(d.link_name) {
                                fn_ptrs.insert(name);
                            }
                        }
                        collect_unsize_vtables(
                            ty_table,
                            vtables_index,
                            all_vtable_names,
                            *from,
                            *to,
                            &mut vtables,
                            0,
                        );
                    }
                    _ => {}
                }
            }
        }
        FuncRegionRefs {
            callees,
            repr_refs,
            vtables,
            statics,
            fn_ptrs,
        }
    })
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "explicit mode parameter for unit testing region soundness"
)]
pub fn compute_fat_region_with_mode(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    vtables_index: &crate::lower::js::unsize::VtableIndex,
    extra_roots: &[String],
    native_string_enabled: bool,
    fast_str_hooks_enabled: bool,
    mode: StrProvenanceMode,
) -> FatStrRegion {
    if mode != StrProvenanceMode::Auto || region_disabled_by_env() {
        return FatStrRegion::default();
    }
    let debug = str_prov_debug_enabled();
    let AnalysisState {
        plan,
        std_crate_ids,
        active_funcs,
        host_delegated_funcs,
        mut summaries,
    } = analyze_plan_with_state(table, funcs, native_bodies, extra_roots, mode, true);
    if !plan.fat_str || plan.trigger_funcs.is_empty() {
        return FatStrRegion::default();
    }

    for af in &host_delegated_funcs {
        summaries.insert_default(af.name.as_str());
    }
    let active_funcs = merge_sorted_active_funcs(active_funcs, host_delegated_funcs);
    if active_funcs.is_empty() {
        return FatStrRegion::default();
    }

    let by_name: HashMap<&str, &ActiveFunc<'_>> = active_funcs
        .iter()
        .map(|af| (af.name.as_str(), af))
        .collect();

    // Build all live vtable & static metadata, plus address-taken functions from vtables/statics.
    let mut all_vtable_names: HashSet<&str> = HashSet::new();
    let mut all_static_names: HashSet<&str> = HashSet::new();
    let mut address_taken: HashSet<&str> = HashSet::new();
    for (name, item) in table {
        let Some(body) = item.jir.body.as_ref() else {
            continue;
        };
        match &body.kind {
            BodyKind::Vtable { entries, .. } => {
                all_vtable_names.insert(name.as_str());
                if let Some(interns) = item.jir.interns() {
                    for entry in entries {
                        match entry {
                            VtableEntry::Drop(Some(d)) | VtableEntry::Method(d) => {
                                if let Some(mname) = interns.str(d.link_name) {
                                    address_taken.insert(mname);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            BodyKind::Static { init, .. } => {
                all_static_names.insert(name.as_str());
                if let Some(interns) = item.jir.interns() {
                    visit_const_fn_refs(init, interns, &mut |fname| {
                        address_taken.insert(fname);
                    });
                }
            }
            BodyKind::Function { .. } => {}
        }
    }

    // Build call graph (including `DropGlue::Direct`), per-func vtable refs, static refs,
    // bare fn-pointer refs, and address-taken function set in parallel across all active funcs.
    let per_func_refs = collect_func_region_refs(
        &active_funcs,
        &by_name,
        native_bodies,
        vtables_index,
        &all_vtable_names,
    );
    let mut callers_of: HashMap<&str, BTreeSet<&str>> = HashMap::with_capacity(active_funcs.len());
    let mut callees_of: HashMap<&str, BTreeSet<&str>> = HashMap::with_capacity(active_funcs.len());
    let mut func_vtables: HashMap<&str, BTreeSet<&str>> =
        HashMap::with_capacity(active_funcs.len());
    let mut func_statics: HashMap<&str, BTreeSet<&str>> =
        HashMap::with_capacity(active_funcs.len());
    let mut func_fn_ptrs: HashMap<&str, BTreeSet<&str>> =
        HashMap::with_capacity(active_funcs.len());
    let mut func_repr_refs: HashMap<&str, BTreeSet<&str>> =
        HashMap::with_capacity(active_funcs.len());

    for (af, refs) in active_funcs.iter().zip(per_func_refs) {
        let fname = af.name.as_str();
        for &callee in &refs.callees {
            callers_of.entry(callee).or_default().insert(fname);
        }
        if !refs.callees.is_empty() {
            callees_of.insert(fname, refs.callees);
        }
        for &fp in &refs.fn_ptrs {
            address_taken.insert(fp);
        }
        if !refs.vtables.is_empty() {
            func_vtables.insert(fname, refs.vtables);
        }
        if !refs.statics.is_empty() {
            func_statics.insert(fname, refs.statics);
        }
        if !refs.fn_ptrs.is_empty() {
            func_fn_ptrs.insert(fname, refs.fn_ptrs);
        }
        if !refs.repr_refs.is_empty() {
            func_repr_refs.insert(fname, refs.repr_refs);
        }
    }

    // Helper: is `callee` a bridged `NativeString` or `fast_str_op` standard operation whose body
    // is handled per-region without pulling its Rust fallback into `R`?
    let is_bridged_std_op = |name: &str| -> bool {
        let Some(item) = by_name.get(name).and_then(|af| table.get(af.name)) else {
            return false;
        };
        matches!(
            item.jir.body.as_ref().map(|b| b.semantic),
            Some(BodySemantic::Standard(op))
                if (fast_str_hooks_enabled && op.is_fast_str_op())
                    || (native_string_enabled
                        && (op.is_native_string()
                            || matches!(
                                op,
                                StandardOperation::StringAsStr
                                    | StandardOperation::StrToLowercase
                                    | StandardOperation::StrToUppercase
                            )))
        )
    };

    let is_root_or_exported = |name: &str| -> bool {
        extra_roots.iter().any(|r| r == name)
            || by_name
                .get(name)
                .and_then(|af| table.get(af.name))
                .is_some_and(|item| item.linkage.exported)
    };

    let const_str_in_demands = !plan.string_provenance_observed
        && any_const_or_static_str_in_demands(
            &active_funcs,
            &plan.trigger_funcs,
            &std_crate_ids,
            &summaries,
        );

    // Valid `!R -> R` entry check: non-addr-taken, non-exported, zero or one direct `&str` param,
    // zero `&mut` `&str`-carrying params, zero `&str` in return type, and no cross-parameter or
    // absolute-address provenance observations that a `$b2f` entry adapter could alter.
    let entry_direct_str_param = |name: &str| -> Option<Option<usize>> {
        let af = *by_name.get(name)?;
        if address_taken.contains(name) || is_root_or_exported(name) {
            return None;
        }
        if func_has_mut_str_param(af) || func_param_str_leaves(af).is_many() {
            return None;
        }
        if ty_may_carry_str(&af.interns.types, af.func.sig.result) {
            return None;
        }
        if af.func.params.first().is_some_and(|&p| {
            let ty = af.func.values[p].ty;
            af.interns.types.is_zst(ty)
                && matches!(
                    value::kind(&af.interns.types, af.interns.types.peeled(ty)),
                    Some(TypeKind::Closure { .. })
                )
        }) {
            return None;
        }
        let mut str_param_idx = None;
        for (idx, &p) in af.func.params.iter().enumerate() {
            let pty = af.func.values[p].ty;
            if ty_may_carry_str(&af.interns.types, pty) {
                if !is_const_str_ref(&af.interns.types, pty) || str_param_idx.is_some() {
                    return None;
                }
                str_param_idx = Some(idx);
            }
        }
        let sum = summaries.get(af.name.as_str());
        if sum.is_some_and(|s| s.param_pair_obs.iter().any(|&(a, b)| a != b)) {
            return None;
        }
        if let Some(s) = sum {
            if s.param_solo_obs != 0 {
                let single_buffer_internal_only = str_param_idx.is_some_and(|idx| {
                    idx < 64
                        && !plan.string_provenance_observed
                        && !const_str_in_demands
                        && (s.param_solo_obs & !(1u64 << idx)) == 0
                        && s.param_ret_addr == 0
                        && s.param_ret_str_raw == 0
                        && s.param_ret_str_bytes == 0
                        && !s.returns_str_raw
                        && af.func.params.iter().enumerate().all(|(j, &p)| {
                            j == idx
                                || is_pure_non_ptr_scalar(&af.interns.types, af.func.values[p].ty)
                        })
                });
                if !single_buffer_internal_only {
                    if debug {
                        eprintln!(
                            "[str-prov.region] entry reject `{name}`: solo={:#x} pair={:?} const_obs={const_str_in_demands}",
                            s.param_solo_obs, s.param_pair_obs
                        );
                    }
                    return None;
                }
            }
        }
        Some(str_param_idx)
    };

    // Step 1: Upward provenance closure (`r_up`).
    let mut r_up: BTreeSet<&str> = plan
        .trigger_funcs
        .iter()
        .filter_map(|n| by_name.get(n.as_str()).map(|af| af.name.as_str()))
        .collect();
    if r_up.is_empty() {
        return FatStrRegion::default();
    }
    let mut up_q: VecDeque<&str> = r_up.iter().copied().collect();
    while let Some(cur) = up_q.pop_front() {
        if entry_direct_str_param(cur).is_some() {
            continue;
        }
        if address_taken.contains(cur) || is_root_or_exported(cur) {
            if debug {
                eprintln!(
                    "[str-prov.region] fail-closed: non-entry `{cur}` is addr-taken/exported"
                );
            }
            return FatStrRegion::default();
        }
        let Some(callers) = callers_of.get(cur) else {
            if debug {
                eprintln!("[str-prov.region] fail-closed: non-entry `{cur}` has no direct callers");
            }
            return FatStrRegion::default();
        };
        if callers.is_empty() {
            return FatStrRegion::default();
        }
        for &caller in callers {
            if r_up.insert(caller) {
                up_q.push_back(caller);
            }
        }
    }

    // Helper: inspect a vtable item's methods/super-vtables and whether it carries `&str`.
    // Also records `has_unmanaged_str_method` if any `&str`-carrying method is absent from
    // `by_name` (e.g. declined or pre-committed native body) so region analysis fails closed.
    let vtable_info = |vname: &str| -> (bool, bool, Vec<&str>, Vec<&str>) {
        let Some((_, item)) = table.get_key_value(vname) else {
            return (false, false, Vec::new(), Vec::new());
        };
        let (Some(body), Some(interns)) = (item.jir.body.as_ref(), item.jir.interns()) else {
            return (false, false, Vec::new(), Vec::new());
        };
        let BodyKind::Vtable {
            concrete, entries, ..
        } = &body.kind
        else {
            return (false, false, Vec::new(), Vec::new());
        };
        let mut carries_str = ty_may_carry_str(&interns.types, *concrete);
        let mut has_unmanaged_str_method = false;
        let mut methods = Vec::new();
        let mut supers = Vec::new();
        for entry in entries {
            match entry {
                VtableEntry::Method(d) | VtableEntry::Drop(Some(d)) => {
                    if let Some(mname) = interns.str(d.link_name) {
                        if let Some(&maf) = by_name.get(mname) {
                            if func_sig_may_carry_str(maf) {
                                carries_str = true;
                            }
                            methods.push(maf.name.as_str());
                        } else if let Some(mitem) = table.get(mname) {
                            let sig_carries = mitem
                                .jir
                                .body
                                .as_ref()
                                .zip(mitem.jir.interns())
                                .is_some_and(|(mb, mi)| {
                                    ty_may_carry_str(&mi.types, mb.signature.result)
                                        || mb
                                            .signature
                                            .arguments
                                            .iter()
                                            .any(|&a| ty_may_carry_str(&mi.types, a))
                                });
                            if sig_carries {
                                carries_str = true;
                                has_unmanaged_str_method = true;
                            }
                        }
                    }
                }
                VtableEntry::TraitVPtr(sv) => {
                    if let Some(sname) = interns.str(*sv) {
                        if let Some(&k) = all_vtable_names.get(sname) {
                            supers.push(k);
                        }
                    }
                }
                _ => {}
            }
        }
        (carries_str, has_unmanaged_str_method, methods, supers)
    };

    // Step 2: Downward + vtable + fn-ptr closure (`r_all`), with a second pass that keeps large
    // shared single-`&str`-param downward callees outside `R` behind thin `$f2b` adapters instead
    // of duplicating their entire bodies into `shared_clones`.
    const EXIT_ADAPTER_MIN_BLOCKS: usize = 24;
    let exit_direct_str_param = |name: &str| -> Option<usize> {
        let af = *by_name.get(name)?;
        if r_up.contains(name)
            || address_taken.contains(name)
            || is_root_or_exported(name)
            || native_bodies.contains_key(af.name)
            || af.func.blocks.len() < EXIT_ADAPTER_MIN_BLOCKS
            || table
                .get(af.name)
                .is_some_and(|item| reach::is_host_delegated_body(item, true))
        {
            return None;
        }
        if func_has_mut_str_param(af) || func_param_str_leaves(af).is_many() {
            return None;
        }
        if ty_may_carry_str(&af.interns.types, af.func.sig.result) {
            return None;
        }
        if af.func.params.first().is_some_and(|&p| {
            let ty = af.func.values[p].ty;
            af.interns.types.is_zst(ty)
                && matches!(
                    value::kind(&af.interns.types, af.interns.types.peeled(ty)),
                    Some(TypeKind::Closure { .. })
                )
        }) {
            return None;
        }
        let mut str_param_idx = None;
        for (idx, &p) in af.func.params.iter().enumerate() {
            let pty = af.func.values[p].ty;
            if ty_may_carry_str(&af.interns.types, pty) {
                if !is_const_str_ref(&af.interns.types, pty) || str_param_idx.is_some() {
                    return None;
                }
                str_param_idx = Some(idx);
            }
        }
        let idx = str_param_idx?;
        let sum = summaries.get(af.name.as_str())?;
        if sum.param_solo_obs != 0
            || !sum.param_pair_obs.is_empty()
            || sum.param_ret_addr != 0
            || sum.param_ret_str_raw != 0
            || sum.param_ret_str_bytes != 0
            || sum.returns_str_raw
        {
            return None;
        }
        Some(idx)
    };

    let run_downward = |skip_exits: &BTreeSet<&str>| -> (BTreeSet<&str>, BTreeSet<&str>) {
        let mut r_all = r_up.clone();
        let mut fat_vtables_all: BTreeSet<&str> = BTreeSet::new();
        let mut down_q: VecDeque<&str> = r_all.iter().copied().collect();
        while let Some(cur) = down_q.pop_front() {
            if let Some(callees) = callees_of.get(cur) {
                for &callee in callees {
                    if is_bridged_std_op(callee) || skip_exits.contains(callee) {
                        continue;
                    }
                    if by_name
                        .get(callee)
                        .is_some_and(|af| func_sig_may_carry_str(af))
                        && r_all.insert(callee)
                    {
                        down_q.push_back(callee);
                    }
                }
            }
            if let Some(fps) = func_fn_ptrs.get(cur) {
                for &fp in fps {
                    if is_bridged_std_op(fp) || skip_exits.contains(fp) {
                        continue;
                    }
                    if by_name.get(fp).is_some_and(|af| func_sig_may_carry_str(af))
                        && r_all.insert(fp)
                    {
                        down_q.push_back(fp);
                    }
                }
            }
            if let Some(vts) = func_vtables.get(cur) {
                let mut vt_q: VecDeque<&str> = vts.iter().copied().collect();
                while let Some(vt) = vt_q.pop_front() {
                    let (carries_str, _, methods, supers) = vtable_info(vt);
                    if !carries_str {
                        continue;
                    }
                    if fat_vtables_all.insert(vt) {
                        for m in methods {
                            if !is_bridged_std_op(m)
                                && !skip_exits.contains(m)
                                && by_name.get(m).is_some_and(|af| func_sig_may_carry_str(af))
                                && r_all.insert(m)
                            {
                                down_q.push_back(m);
                            }
                        }
                        for sv in supers {
                            vt_q.push_back(sv);
                        }
                    }
                }
            }
        }
        (r_all, fat_vtables_all)
    };

    let (r_all_pass1, fat_vtables_pass1) = run_downward(&BTreeSet::new());
    let mut exit_candidates: BTreeMap<&str, usize> = BTreeMap::new();
    for &f in &r_all_pass1 {
        let called_from_outside = callers_of
            .get(f)
            .is_some_and(|cs| cs.iter().any(|c| !r_all_pass1.contains(c)));
        if called_from_outside {
            if let Some(pidx) = exit_direct_str_param(f) {
                exit_candidates.insert(f, pidx);
            } else if str_prov_debug_level() >= 2
                && by_name.get(f).is_some_and(|af| af.func.blocks.len() >= 24)
            {
                let af = by_name[f];
                eprintln!(
                    "[str-prov.region] exit reject `{f}` (blks={}): r_up={} addr={} mut={} leaves={:?} ret_str={} sum={:?}",
                    af.func.blocks.len(),
                    r_up.contains(f),
                    address_taken.contains(f),
                    func_has_mut_str_param(af),
                    func_param_str_leaves(af),
                    ty_may_carry_str(&af.interns.types, af.func.sig.result),
                    summaries.get(af.name.as_str()),
                );
            }
        }
    }
    let (r_all, fat_vtables_all, exit_str_params) = if exit_candidates.is_empty() {
        (r_all_pass1, fat_vtables_pass1, BTreeMap::new())
    } else {
        let skip_set: BTreeSet<&str> = exit_candidates.keys().copied().collect();
        let (r_all_2, fat_vtables_2) = run_downward(&skip_set);
        let mut live_exits: BTreeMap<JsName, usize> = BTreeMap::new();
        for (&f, &pidx) in &exit_candidates {
            let called_from_r = callers_of
                .get(f)
                .is_some_and(|cs| cs.iter().any(|c| r_all_2.contains(c)));
            if called_from_r && !r_all_2.contains(f) {
                live_exits.insert(by_name[f].name.clone(), pidx);
            }
        }
        (r_all_2, fat_vtables_2, live_exits)
    };

    // Step 3: Fail-closed soundness validation.
    if r_all.len() >= active_funcs.len() {
        return FatStrRegion::default();
    }
    for &f in &r_all {
        if is_root_or_exported(f) {
            if debug {
                eprintln!("[str-prov.region] fail-closed: exported/root `{f}` is in R");
            }
            return FatStrRegion::default();
        }
    }

    // Collect all functions that stay in `!R` (`bstr`), plus their vtables, statics, and bare
    // fn-ptrs. Crucially, any `f ∈ r_all \ r_up` called from `!R` becomes a `shared_clone` whose
    // original body stays in `!R` (`fat_str = false`), so its callees, vtables, statics, and
    // fn-ptrs are ALSO reachable in `!R` and must be closed transitively.
    let mut bstr_funcs: BTreeSet<&str> = BTreeSet::new();
    let mut bstr_q: VecDeque<&str> = VecDeque::new();
    for af in &active_funcs {
        if !r_all.contains(af.name.as_str()) && bstr_funcs.insert(af.name.as_str()) {
            bstr_q.push_back(af.name.as_str());
        }
    }
    let mut bstr_vtables: BTreeSet<&str> = BTreeSet::new();
    let mut bstr_vtable_methods: BTreeSet<&str> = BTreeSet::new();
    let mut bstr_statics: BTreeSet<&str> = BTreeSet::new();
    let mut bstr_fn_ptrs: BTreeSet<&str> = BTreeSet::new();
    let mut bstr_vt_q: VecDeque<&str> = VecDeque::new();
    let mut bstr_st_q: VecDeque<&str> = VecDeque::new();
    loop {
        let mut progressed = false;
        while let Some(cur) = bstr_q.pop_front() {
            progressed = true;
            if let Some(vts) = func_vtables.get(cur) {
                for &vt in vts {
                    if bstr_vtables.insert(vt) {
                        bstr_vt_q.push_back(vt);
                    }
                }
            }
            if let Some(sts) = func_statics.get(cur) {
                for &st in sts {
                    if bstr_statics.insert(st) {
                        bstr_st_q.push_back(st);
                    }
                }
            }
            if let Some(fps) = func_fn_ptrs.get(cur) {
                for &fp in fps {
                    bstr_fn_ptrs.insert(fp);
                    if r_all.contains(fp) && !r_up.contains(fp) && bstr_funcs.insert(fp) {
                        bstr_q.push_back(fp);
                    }
                }
            }
            if let Some(callees) = callees_of.get(cur) {
                for &callee in callees {
                    if r_all.contains(callee) && !r_up.contains(callee) && bstr_funcs.insert(callee)
                    {
                        bstr_q.push_back(callee);
                    }
                }
            }
        }
        while let Some(vt) = bstr_vt_q.pop_front() {
            progressed = true;
            let (_, _, methods, supers) = vtable_info(vt);
            for m in methods {
                bstr_vtable_methods.insert(m);
                if r_all.contains(m) && !r_up.contains(m) && bstr_funcs.insert(m) {
                    bstr_q.push_back(m);
                }
            }
            for sv in supers {
                if bstr_vtables.insert(sv) {
                    bstr_vt_q.push_back(sv);
                }
            }
        }
        while let Some(st) = bstr_st_q.pop_front() {
            progressed = true;
            let Some(st_item) = table.get(st) else {
                continue;
            };
            let Some((body, interns)) = st_item.jir.body.as_ref().zip(st_item.jir.interns()) else {
                continue;
            };
            if let BodyKind::Static { init, .. } = &body.kind {
                let mut init_vts = BTreeSet::new();
                let mut init_sts = BTreeSet::new();
                let mut init_fps = BTreeSet::new();
                collect_const_vtable_and_static_refs(init, interns, &mut init_vts, &mut init_sts);
                collect_const_fn_refs(init, interns, &mut init_fps);
                for vt in init_vts {
                    if let Some(&k) = all_vtable_names.get(vt) {
                        if bstr_vtables.insert(k) {
                            bstr_vt_q.push_back(k);
                        }
                    }
                }
                for sub_st in init_sts {
                    if let Some(&k) = all_static_names.get(sub_st) {
                        if bstr_statics.insert(k) {
                            bstr_st_q.push_back(k);
                        }
                    }
                }
                for fp in init_fps {
                    if let Some(af) = by_name.get(fp) {
                        let k = af.name.as_str();
                        bstr_fn_ptrs.insert(k);
                        if r_all.contains(k) && !r_up.contains(k) && bstr_funcs.insert(k) {
                            bstr_q.push_back(k);
                        }
                    }
                }
            }
        }
        if !progressed {
            break;
        }
    }

    // Check statics whose type carries `&str`: must not be shared between `R` and `!R`, and must
    // not reference uncloned vtables or shared `&str` statics in their own initializer.
    let mut fat_statics_set: BTreeSet<JsName> = BTreeSet::new();
    let mut static_q: VecDeque<&str> = VecDeque::new();
    for &f in &r_all {
        if let Some(sts) = func_statics.get(f) {
            for &st in sts {
                static_q.push_back(st);
            }
        }
    }
    let mut seen_fat_statics: BTreeSet<&str> = BTreeSet::new();
    while let Some(st) = static_q.pop_front() {
        if !seen_fat_statics.insert(st) {
            continue;
        }
        let Some((st_key, st_item)) = table.get_key_value(st) else {
            continue;
        };
        let Some((body, interns)) = st_item.jir.body.as_ref().zip(st_item.jir.interns()) else {
            continue;
        };
        if !ty_may_carry_str(&interns.types, body.signature.result) {
            continue;
        }
        if bstr_statics.contains(st) {
            if debug {
                eprintln!("[str-prov.region] fail-closed: shared `&str` static `{st}`");
            }
            return FatStrRegion::default();
        }
        fat_statics_set.insert(st_key.clone());
        if let BodyKind::Static { init, .. } = &body.kind {
            let mut init_vts = BTreeSet::new();
            let mut init_sts = BTreeSet::new();
            let mut init_fps = BTreeSet::new();
            collect_const_vtable_and_static_refs(init, interns, &mut init_vts, &mut init_sts);
            collect_const_fn_refs(init, interns, &mut init_fps);
            for vt in init_vts {
                let (carries, _, _, _) = vtable_info(vt);
                if carries && !fat_vtables_all.contains(vt) {
                    if debug {
                        eprintln!(
                            "[str-prov.region] fail-closed: fat static `{st}` references vtable `{vt}`"
                        );
                    }
                    return FatStrRegion::default();
                }
            }
            for fp in init_fps {
                if let Some(af) = by_name.get(fp) {
                    if func_sig_may_carry_str(af) && !r_all.contains(af.name.as_str()) {
                        if debug {
                            eprintln!(
                                "[str-prov.region] fail-closed: fat static `{st}` references !R fn `{fp}`"
                            );
                        }
                        return FatStrRegion::default();
                    }
                }
            }
            for sub_st in init_sts {
                if let Some(&k) = all_static_names.get(sub_st) {
                    static_q.push_back(k);
                }
            }
        }
    }

    // Check bridged std ops: fail closed if any bridged op is address-taken in `!R` or `R`.
    for &fp in bstr_fn_ptrs.iter().chain(bstr_vtable_methods.iter()) {
        if is_bridged_std_op(fp) {
            if debug {
                eprintln!("[str-prov.region] fail-closed: bridged op `{fp}` addr-taken in !R");
            }
            return FatStrRegion::default();
        }
    }
    for &f in &r_all {
        if let Some(fps) = func_fn_ptrs.get(f) {
            for &fp in fps {
                if is_bridged_std_op(fp) {
                    if debug {
                        eprintln!(
                            "[str-prov.region] fail-closed: bridged op `{fp}` addr-taken in R"
                        );
                    }
                    return FatStrRegion::default();
                }
            }
        }
    }
    for &vt in &fat_vtables_all {
        let (_, has_unmanaged_str_method, methods, _) = vtable_info(vt);
        if has_unmanaged_str_method {
            if debug {
                eprintln!(
                    "[str-prov.region] fail-closed: unmanaged `&str` method in R vtable `{vt}`"
                );
            }
            return FatStrRegion::default();
        }
        for m in methods {
            if is_bridged_std_op(m) {
                if debug {
                    eprintln!("[str-prov.region] fail-closed: bridged op `{m}` in R vtable `{vt}`");
                }
                return FatStrRegion::default();
            }
        }
    }

    // Check already-committed `native_bodies` (e.g. `NativeMap` / `NativeBox`): they were emitted
    // against `fat_str = true`, so `!R` must never reference one whose signature carries `&str`.
    for af in &active_funcs {
        if !bstr_funcs.contains(af.name.as_str()) {
            continue;
        }
        let Some(rrefs) = func_repr_refs.get(af.name.as_str()) else {
            continue;
        };
        for &rname in rrefs {
            let carries = table
                .get(rname)
                .and_then(|item| item.jir.body.as_ref().zip(item.jir.interns()))
                .is_some_and(|(b, i)| {
                    ty_may_carry_str(&i.types, b.signature.result)
                        || b.signature
                            .arguments
                            .iter()
                            .any(|&a| ty_may_carry_str(&i.types, a))
                });
            if carries {
                if debug {
                    eprintln!(
                        "[str-prov.region] fail-closed: !R `{}` calls `&str`-carrying native body `{rname}`",
                        af.name.as_str()
                    );
                }
                return FatStrRegion::default();
            }
        }
    }

    // Classify every `f ∈ r_all`: `fat_only` vs `shared_clones`, and record `entry_str_params`.
    let mut fat_only: BTreeSet<JsName> = BTreeSet::new();
    let mut shared_clones: BTreeSet<JsName> = BTreeSet::new();
    let mut entry_str_params: BTreeMap<JsName, usize> = BTreeMap::new();

    for &f in &r_all {
        let af = by_name[f];
        let called_from_bstr = bstr_funcs.contains(f)
            || callers_of
                .get(f)
                .is_some_and(|cs| cs.iter().any(|c| bstr_funcs.contains(c)))
            || bstr_vtable_methods.contains(f)
            || bstr_fn_ptrs.contains(f);
        if r_up.contains(f) {
            if called_from_bstr {
                let Some(param_opt) = entry_direct_str_param(f) else {
                    if debug {
                        eprintln!(
                            "[str-prov.region] fail-closed: invalid entry `{f}` called from !R"
                        );
                    }
                    return FatStrRegion::default();
                };
                if let Some(pidx) = param_opt {
                    entry_str_params.insert(af.name.clone(), pidx);
                }
            }
            fat_only.insert(af.name.clone());
        } else if called_from_bstr {
            if native_bodies.contains_key(af.name) || !funcs.get(af.name).is_some_and(Result::is_ok)
            {
                if debug {
                    eprintln!("[str-prov.region] fail-closed: unclonable shared callee `{f}`");
                }
                return FatStrRegion::default();
            }
            shared_clones.insert(af.name.clone());
        } else {
            fat_only.insert(af.name.clone());
        }
    }

    // Guard clone budget to prevent pathological code bloat.
    if shared_clones.len() > 96 {
        if debug {
            eprintln!(
                "[str-prov.region] fail-closed: shared_clones={} exceeds budget",
                shared_clones.len()
            );
        }
        return FatStrRegion::default();
    }

    // Fail closed if any pre-committed `native_bodies` (e.g. `NativeBox` drop glue) directly
    // calls a `shared_clones` item whose `&str` ABI splits across `R` and `!R`.
    if !shared_clones.is_empty() {
        for (rname, body) in native_bodies {
            if native_body_mentions_any(&body.statements, &shared_clones) {
                if debug {
                    eprintln!(
                        "[str-prov.region] fail-closed: native body `{}` references shared clone",
                        rname.as_str()
                    );
                }
                return FatStrRegion::default();
            }
        }
    }

    let mut fat_only_vtables: BTreeSet<JsName> = BTreeSet::new();
    let mut shared_vtables: BTreeSet<JsName> = BTreeSet::new();
    for &vt in &fat_vtables_all {
        if let Some((vt_key, _)) = table.get_key_value(vt) {
            if bstr_vtables.contains(vt) {
                shared_vtables.insert(vt_key.clone());
            } else {
                fat_only_vtables.insert(vt_key.clone());
            }
        }
    }

    // Check that no `fat_only` function is inside a `!R` vtable or `!R` bare fn-ptr.
    for &m in bstr_vtable_methods.iter().chain(bstr_fn_ptrs.iter()) {
        if let Some(af) = by_name.get(m) {
            if fat_only.contains(af.name) {
                if debug {
                    eprintln!("[str-prov.region] fail-closed: fat_only `{m}` in !R vtable/fn-ptr");
                }
                return FatStrRegion::default();
            }
        }
    }

    if debug {
        eprintln!(
            "[str-prov.region] ENABLED: fat_only={} shared_clones={} bstr_funcs={} entry_adapters={} exit_adapters={} fat_vtables={} shared_vtables={} fat_statics={}",
            fat_only.len(),
            shared_clones.len(),
            active_funcs.len() - fat_only.len(),
            entry_str_params.len(),
            exit_str_params.len(),
            fat_only_vtables.len(),
            shared_vtables.len(),
            fat_statics_set.len(),
        );
        if str_prov_debug_level() >= 2 {
            for sc in &shared_clones {
                let blks = funcs
                    .get(sc)
                    .and_then(|r| r.as_ref().ok())
                    .map_or(0, |f| f.blocks.len());
                eprintln!(
                    "[str-prov.region]   shared_clone: {} ({blks} blocks)",
                    sc.as_str()
                );
            }
            for (ex, pidx) in &exit_str_params {
                let blks = funcs
                    .get(ex)
                    .and_then(|r| r.as_ref().ok())
                    .map_or(0, |f| f.blocks.len());
                eprintln!(
                    "[str-prov.region]   exit_adapter: {} (param {pidx}, {blks} blocks)",
                    ex.as_str()
                );
            }
        }
    }

    FatStrRegion {
        enabled: true,
        fat_only,
        shared_clones,
        entry_str_params,
        exit_str_params,
        fat_statics: fat_statics_set,
        fat_only_vtables,
        shared_vtables,
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "single intra-function demand taint propagation loop over all JIR OpKind variants"
)]
fn propagate_demand_taint(
    af: &ActiveFunc<'_>,
    facts: &FuncFacts,
    std_crate_ids: &BTreeSet<u64>,
    summaries: &SummaryTable<'_>,
) -> (Vec<DemandTaint>, Vec<DemandTaint>) {
    let func = af.func;
    let interns = af.interns;
    let reached = &af.reached;
    let ty_table = &interns.types;

    let mut val_taint: Vec<DemandTaint> = vec![DemandTaint::None; func.values.len()];
    let mut addr_taint: Vec<DemandTaint> = vec![DemandTaint::None; func.values.len()];
    let mut cell_taint: Vec<DemandTaint> = vec![DemandTaint::None; func.cells.len()];

    for _ in 0..8 {
        let mut changed = false;
        for &b_idx in &facts.reached_indices {
            let block = &func.blocks[b_idx];
            for (o_idx, op) in block.all_ops().enumerate() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        let next = cell_taint[cell.0 as usize].join(val_taint[v.0 as usize]);
                        if next != cell_taint[cell.0 as usize] {
                            cell_taint[cell.0 as usize] = next;
                            changed = true;
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        if let Some(cell) = facts.cell_alias[ptr.0 as usize] {
                            let next = cell_taint[cell.0 as usize].join(val_taint[v.0 as usize]);
                            if next != cell_taint[cell.0 as usize] {
                                cell_taint[cell.0 as usize] = next;
                                changed = true;
                            }
                        }
                        if let Some(base) = facts.val_alias[ptr.0 as usize] {
                            let next = val_taint[base.0 as usize].join(val_taint[v.0 as usize]);
                            if next != val_taint[base.0 as usize] {
                                val_taint[base.0 as usize] = next;
                                changed = true;
                            }
                        }
                    }
                    OpKind::SetField { base, field, v, .. } => {
                        let vt = val_taint[v.0 as usize];
                        if vt.is_tainted() {
                            let base_ty = func.values[*base].ty;
                            if !is_fmt_arguments_template_field(
                                ty_table,
                                interns,
                                base_ty,
                                *field as usize,
                                std_crate_ids,
                            ) {
                                let next = val_taint[base.0 as usize].join(vt);
                                if next != val_taint[base.0 as usize] {
                                    val_taint[base.0 as usize] = next;
                                    changed = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }

                let Some(res) = op.result else { continue };
                let r = res.0 as usize;
                let res_ty = func.values[res].ty;
                let site = site_id(b_idx, o_idx);
                let mut next = val_taint[r];
                let mut next_addr = addr_taint[r];

                match &op.kind {
                    OpKind::Copy(v) | OpKind::Move(v) | OpKind::Materialize(v) => {
                        next = next.join(val_taint[v.0 as usize]);
                        next_addr = next_addr.join(addr_taint[v.0 as usize]);
                    }
                    OpKind::CellLoad(c) => {
                        next = next.join(cell_taint[c.0 as usize]);
                    }
                    OpKind::Deref(ptr) | OpKind::Field { base: ptr, .. } => {
                        next = next.join(val_taint[ptr.0 as usize]);
                    }
                    OpKind::BorrowView { root, .. } => {
                        let base = match root {
                            Root::Cell(c) => cell_taint[c.0 as usize],
                            Root::Value(v) => val_taint[v.0 as usize],
                        };
                        next = next.join(base);
                    }
                    OpKind::RawView { root, path, .. } => {
                        let (base_taint, base_ty) = match root {
                            Root::Cell(c) => (cell_taint[c.0 as usize], func.cells[*c].ty),
                            Root::Value(v) => (val_taint[v.0 as usize], func.values[*v].ty),
                        };
                        if is_const_str_ref(ty_table, base_ty)
                            && matches!(path.first(), Some(Proj::Deref))
                        {
                            next = next.join(DemandTaint::One(StrOrigin::StrRaw(site)));
                        } else {
                            next = next.join(base_taint);
                        }
                    }
                    OpKind::SliceView { ptr, .. } => {
                        next = next.join(val_taint[ptr.0 as usize]);
                    }
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        ..
                    } => {
                        next = next.join(val_taint[l.0 as usize]);
                    }
                    OpKind::Aggregate { ty, fields, .. } => {
                        // Propagate `StrRaw` through any aggregate (tuples, NonNull, Option, user
                        // structs) except `core::fmt::Arguments.template`. Propagate `StrBytes`
                        // ONLY through stdlib ADTs (`NonNull`, `slice::Iter`, `Chars`, `Option`,
                        // `Result`) and tuples/slices — NOT user structs (such as
                        // `serde_json::SliceRead`), where a single `s.as_bytes()` view is stored
                        // once and parsed internally.
                        let mut allow_str_bytes: Option<bool> = None;
                        let mut acc = DemandTaint::None;
                        for (idx, f) in fields.iter().enumerate() {
                            let ft = val_taint[f.0 as usize];
                            if !ft.is_tainted() {
                                continue;
                            }
                            if is_fmt_arguments_template_field(
                                ty_table,
                                interns,
                                *ty,
                                idx,
                                std_crate_ids,
                            ) {
                                continue;
                            }
                            if ft.is_str_raw_or_multi()
                                || *allow_str_bytes.get_or_insert_with(|| {
                                    is_std_adt(ty_table, *ty, std_crate_ids)
                                        || matches!(
                                            value::kind(ty_table, ty_table.peeled(*ty)),
                                            Some(TypeKind::Tuple(_) | TypeKind::Array { .. })
                                        )
                                })
                            {
                                acc = acc.join(ft);
                            }
                        }
                        next = next.join(acc);
                    }
                    OpKind::Cast {
                        kind, v, from, to, ..
                    } => {
                        let vt = val_taint[v.0 as usize];
                        match kind {
                            CastKind::PointerExposeProvenance => {
                                next_addr = next_addr.join(vt);
                            }
                            CastKind::IntToInt => {
                                next_addr = next_addr.join(addr_taint[v.0 as usize]);
                            }
                            CastKind::Transmute => {
                                if is_const_str_ref(ty_table, *from) {
                                    if is_byte_slice_ref(ty_table, *to) {
                                        next =
                                            next.join(DemandTaint::One(StrOrigin::StrBytes(site)));
                                    } else if is_str_raw_transmute_target(ty_table, *to) {
                                        next = next.join(DemandTaint::One(StrOrigin::StrRaw(site)));
                                    } else {
                                        next = next.join(vt);
                                    }
                                } else {
                                    next = next.join(vt);
                                }
                            }
                            _ => {
                                if is_const_str_ref(ty_table, *from) {
                                    if is_raw_ptr(ty_table, *to) {
                                        next = next.join(DemandTaint::One(StrOrigin::StrRaw(site)));
                                    } else if is_byte_slice_ref(ty_table, *to) {
                                        next =
                                            next.join(DemandTaint::One(StrOrigin::StrBytes(site)));
                                    } else {
                                        next = next.join(vt);
                                    }
                                } else {
                                    next = next.join(vt);
                                }
                            }
                        }
                    }
                    OpKind::Intrinsic {
                        name: iname, args, ..
                    } => match interns.str(*iname) {
                        Some("offset" | "arith_offset" | "slice_get_unchecked") => {
                            if let Some(a0) = args.first() {
                                next = next.join(val_taint[a0.0 as usize]);
                            }
                        }
                        Some("transmute") => {
                            if let Some(a0) = args.first() {
                                let from = func.values[*a0].ty;
                                let vt = val_taint[a0.0 as usize];
                                if is_const_str_ref(ty_table, from) {
                                    if is_byte_slice_ref(ty_table, res_ty) {
                                        next =
                                            next.join(DemandTaint::One(StrOrigin::StrBytes(site)));
                                    } else if is_str_raw_transmute_target(ty_table, res_ty) {
                                        next = next.join(DemandTaint::One(StrOrigin::StrRaw(site)));
                                    } else {
                                        next = next.join(vt);
                                    }
                                } else {
                                    next = next.join(vt);
                                }
                            }
                        }
                        _ => {}
                    },
                    OpKind::Call {
                        callee: Callee::Direct { link_name, .. },
                        args,
                        ..
                    } => {
                        if let Some(csum) = interns.str(*link_name).and_then(|s| summaries.get(s)) {
                            if csum.has_return_flow() {
                                if csum.returns_str_raw {
                                    next = next.join(DemandTaint::One(StrOrigin::StrRaw(site)));
                                }
                                if (csum.param_ret_str_raw
                                    | csum.param_ret_str_bytes
                                    | csum.param_ret_passthrough
                                    | csum.param_ret_addr)
                                    != 0
                                {
                                    for (i, a) in args.iter().enumerate() {
                                        if i >= 64 {
                                            break;
                                        }
                                        let bit = 1u64 << i;
                                        let at = val_taint[a.0 as usize];
                                        let a_ty = func.values[*a].ty;
                                        if csum.param_ret_str_raw & bit != 0
                                            && (is_const_str_ref(ty_table, a_ty)
                                                || is_string_or_ref_string(ty_table, a_ty)
                                                || at.is_tainted())
                                        {
                                            next = next
                                                .join(DemandTaint::One(StrOrigin::StrRaw(site)));
                                        }
                                        if csum.param_ret_str_bytes & bit != 0
                                            && (is_const_str_ref(ty_table, a_ty)
                                                || is_string_or_ref_string(ty_table, a_ty)
                                                || at.is_tainted())
                                        {
                                            next = next
                                                .join(DemandTaint::One(StrOrigin::StrBytes(site)));
                                        }
                                        if csum.param_ret_passthrough & bit != 0 {
                                            next = next.join(at);
                                        }
                                        if csum.param_ret_addr & bit != 0 {
                                            next_addr = next_addr.join(at);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }

                // A safe `&str` or owned `String` is never an escaped raw pointer or byte-slice
                // view; any subsequent `.as_ptr()` / `.as_bytes()` creates its own origin site.
                if next.is_tainted()
                    && (is_const_str_ref(ty_table, res_ty)
                        || is_owned_string(ty_table, res_ty)
                        || (matches!(next, DemandTaint::One(StrOrigin::StrBytes(_)))
                            && !is_str_bytes_carrier(ty_table, res_ty, std_crate_ids)))
                {
                    next = DemandTaint::None;
                }

                if next != val_taint[r] {
                    val_taint[r] = next;
                    changed = true;
                }
                if next_addr != addr_taint[r] {
                    addr_taint[r] = next_addr;
                    changed = true;
                }
            }

            let mut propagate_edge = |target: RBlockId, edge_args: &[ValueId]| {
                if edge_args.is_empty() || !reached.contains(&target) {
                    return;
                }
                let Some(tblock) = func.blocks.get(target) else {
                    return;
                };
                for (param, arg) in tblock.params.iter().zip(edge_args.iter()) {
                    let next = val_taint[param.0 as usize].join(val_taint[arg.0 as usize]);
                    if next != val_taint[param.0 as usize] {
                        val_taint[param.0 as usize] = next;
                        changed = true;
                    }
                    let next_a = addr_taint[param.0 as usize].join(addr_taint[arg.0 as usize]);
                    if next_a != addr_taint[param.0 as usize] {
                        addr_taint[param.0 as usize] = next_a;
                        changed = true;
                    }
                }
            };
            match &block.term {
                RTerm::Goto(t, args) => propagate_edge(*t, args),
                RTerm::Switch { cases, default, .. } => {
                    for (_, t, args) in cases {
                        propagate_edge(*t, args);
                    }
                    propagate_edge(default.0, &default.1);
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    propagate_edge(normal.0, &normal.1);
                    propagate_edge(unwind.0, &unwind.1);
                }
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
            }
        }
        if !changed {
            break;
        }
    }

    (val_taint, addr_taint)
}

#[allow(
    clippy::too_many_arguments,
    reason = "single-op demand sink check reads the enclosing function tables directly"
)]
fn check_demand_op(
    func: &Func,
    interns: &Interns,
    ty_table: &TypeTable,
    facts: &FuncFacts,
    val_taint: &[DemandTaint],
    addr_taint: &[DemandTaint],
    flags: &mut LazyFlags<'_, '_>,
    summaries: &SummaryTable<'_>,
    b_idx: RBlockId,
    o_idx: usize,
    op: &Op,
) -> Option<DemandHit> {
    let b_num = b_idx.0;
    let check_pair = |flags: &mut LazyFlags<'_, '_>,
                      a: DemandTaint,
                      b: DemandTaint,
                      a_val: ValueId,
                      b_val: ValueId,
                      a_is_null: bool,
                      b_is_null: bool,
                      force_str_obs: bool,
                      label: &str|
     -> Option<DemandHit> {
        if a_is_null || b_is_null {
            return None;
        }
        if (a.is_tainted() || b.is_tainted()) && !same_single_str_bytes(a, b) {
            let may_observe_string = force_str_obs
                || a.is_str_raw_or_multi()
                || b.is_str_raw_or_multi()
                || flags.get(a_val)
                || flags.get(b_val);
            return Some(DemandHit {
                reason: format!("bb{b_num}#op{o_idx}: {label} ({a:?} vs {b:?})"),
                may_observe_string,
            });
        }
        None
    };

    match &op.kind {
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v,
            ..
        } => {
            let vt = val_taint[v.0 as usize];
            if !vt.is_tainted() {
                return None;
            }
            let res = op.result?;
            let use_out = classify_exposed_addr_uses(func, facts, res);
            if use_out.escapes_or_solo || use_out.purely_returned {
                return Some(DemandHit {
                    reason: format!("bb{b_num}#op{o_idx}: PointerExposeProvenance on {vt:?}"),
                    may_observe_string: true,
                });
            }
            for partner in use_out.pair_partners {
                if let Some(hit) = check_pair(
                    flags,
                    vt,
                    addr_taint[partner.0 as usize],
                    *v,
                    partner,
                    false,
                    facts.int_consts[partner.0 as usize] == Some(0),
                    false,
                    "exposed-address arithmetic/comparison",
                ) {
                    return Some(hit);
                }
            }
            None
        }
        OpKind::Binary {
            op: bop, l, r, ty, ..
        } if is_ptr_cmp_op(*bop) && is_raw_ptr(ty_table, *ty) => check_pair(
            flags,
            val_taint[l.0 as usize],
            val_taint[r.0 as usize],
            *l,
            *r,
            facts.null_ptrs[l.0 as usize],
            facts.null_ptrs[r.0 as usize],
            true,
            "raw pointer comparison",
        ),
        OpKind::Intrinsic {
            name: iname, args, ..
        } => {
            if let Some(s) = interns.str(*iname) {
                if is_offset_from_intrinsic(s) && args.len() >= 2 {
                    return check_pair(
                        flags,
                        val_taint[args[0].0 as usize],
                        val_taint[args[1].0 as usize],
                        args[0],
                        args[1],
                        false,
                        false,
                        false,
                        s,
                    );
                }
            }
            None
        }
        OpKind::Call { callee, args, .. } => match callee {
            Callee::Direct { link_name, .. } => {
                let callee_name = interns.str(*link_name).unwrap_or("<direct>");
                let Some(csum) = summaries.get(callee_name) else {
                    // External/missing body: trigger if a direct `StrRaw` pointer escapes.
                    if args
                        .iter()
                        .any(|a| val_taint[a.0 as usize].is_str_raw_or_multi())
                    {
                        return Some(DemandHit {
                            reason: format!(
                                "bb{b_num}#op{o_idx}: StrRaw passed to unsummarized `{callee_name}`"
                            ),
                            may_observe_string: true,
                        });
                    }
                    return None;
                };
                if csum.param_solo_obs != 0 {
                    for (i, a) in args.iter().enumerate() {
                        if i >= 64 {
                            break;
                        }
                        if csum.param_solo_obs & (1u64 << i) != 0 {
                            let at = val_taint[a.0 as usize];
                            if at.is_tainted() {
                                return Some(DemandHit {
                                    reason: format!(
                                        "bb{b_num}#op{o_idx}: call `{callee_name}` solo-observes arg{i} ({at:?})"
                                    ),
                                    may_observe_string: true,
                                });
                            }
                        }
                    }
                }
                for &(i, j) in &csum.param_pair_obs {
                    if let (Some(&ai), Some(&aj)) = (args.get(i as usize), args.get(j as usize)) {
                        let ti = val_taint[ai.0 as usize];
                        let tj = val_taint[aj.0 as usize];
                        if let Some(hit) = check_pair(
                            flags,
                            ti,
                            tj,
                            ai,
                            aj,
                            facts.null_ptrs[ai.0 as usize],
                            facts.null_ptrs[aj.0 as usize],
                            false,
                            &format!("call `{callee_name}` pair({i},{j})"),
                        ) {
                            return Some(hit);
                        }
                        // Also catch direct `(&str, &str)` provenance helpers like `str::substr_range`.
                        let ai_str = is_const_str_ref(ty_table, func.values[ai].ty);
                        let aj_str = is_const_str_ref(ty_table, func.values[aj].ty);
                        if ai_str || aj_str {
                            return Some(DemandHit {
                                reason: format!(
                                    "bb{b_num}#op{o_idx}: call `{callee_name}` compares `&str` provenance pair({i},{j})"
                                ),
                                may_observe_string: flags.get(ai) || flags.get(aj),
                            });
                        }
                    }
                }
                // If callee returned an exposed address via `param_ret_addr`, inspect its uses.
                if let Some(res) = op.result {
                    if csum.param_ret_addr != 0 {
                        let use_out = classify_exposed_addr_uses(func, facts, res);
                        for (i, a) in args.iter().enumerate() {
                            if i >= 64 || (csum.param_ret_addr & (1u64 << i)) == 0 {
                                continue;
                            }
                            let at = val_taint[a.0 as usize];
                            if !at.is_tainted() {
                                continue;
                            }
                            if use_out.escapes_or_solo || use_out.purely_returned {
                                return Some(DemandHit {
                                    reason: format!(
                                        "bb{b_num}#op{o_idx}: exposed address from `{callee_name}` on {at:?}"
                                    ),
                                    may_observe_string: true,
                                });
                            }
                            for partner in &use_out.pair_partners {
                                if let Some(hit) = check_pair(
                                    flags,
                                    at,
                                    addr_taint[partner.0 as usize],
                                    *a,
                                    *partner,
                                    false,
                                    facts.int_consts[partner.0 as usize] == Some(0),
                                    false,
                                    &format!("exposed address from `{callee_name}` pair"),
                                ) {
                                    return Some(hit);
                                }
                            }
                        }
                    }
                }
                None
            }
            Callee::Indirect { .. } | Callee::Virtual { .. } | Callee::Foreign { .. } => {
                // Only `StrRaw` (an explicit raw pointer extracted from `&str`) escaping to an
                // indirect/foreign call triggers; `StrBytes` (`s.as_bytes()`) passed to `dyn
                // io::Write` / `Hasher::write` is ordinary byte I/O and must NOT trigger.
                if args
                    .iter()
                    .any(|a| val_taint[a.0 as usize].is_str_raw_or_multi())
                {
                    return Some(DemandHit {
                        reason: format!(
                            "bb{b_num}#op{o_idx}: StrRaw passed to indirect/foreign callee"
                        ),
                        may_observe_string: true,
                    });
                }
                None
            }
            Callee::Intrinsic { .. } | Callee::Runtime { .. } | Callee::Nop => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::{
        AllocatorProvider, ItemKind, ItemMap, LinkJir, Linkage, OptimizationInfo,
    };
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::origin::{CallerLocation, OriginId};
    use rcgjs_object::jir::repr::{Carrier, RBlock, ValueDef};
    use rcgjs_object::jir::semantic::{
        AbiSignature, Body, BodyKind, BodySemantic, CallSemantic, DefinitionId, ItemId, Signature,
    };
    use rcgjs_object::jir::types::{
        FieldDescriptor, IntFacts, IntRepr, JsFacts, LayoutFacts, NominalForm, PointerForm,
        TypeDescriptor, TypeMeta, VariantDescriptor,
    };

    struct FixtureBuilder {
        interns: Interns,
        u8_ty: TypeId,
        usize_ty: TypeId,
        bool_ty: TypeId,
        unit_ty: TypeId,
        ref_str_ty: TypeId,
        ref_slice_u8_ty: TypeId,
        ptr_u8_ty: TypeId,
        ptr_str_ty: TypeId,
        user_struct_ty: TypeId,
        std_iter_ty: TypeId,
    }

    fn make_desc(
        id: u128,
        kind: TypeKind,
        size: Option<u64>,
        int: Option<(bool, u32)>,
        pointer_form: Option<PointerForm>,
        is_indirect: bool,
    ) -> TypeDescriptor {
        let id = TypeId(id);
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts {
                size,
                align: Some(size.unwrap_or(1).max(1)),
                sized: size.is_some(),
                zst: size == Some(0),
                ..LayoutFacts::default()
            },
            js: JsFacts {
                int: int.map(|(signed, bits)| IntFacts {
                    signed,
                    bits,
                    repr: if bits > 32 {
                        IntRepr::BigInt
                    } else {
                        IntRepr::Number
                    },
                }),
                is_indirect,
                needs_clone: false,
                peeled: id,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                is_primitive_enum: false,
                unsized_tail: None,
                byte_element: matches!(int, Some((false, 8))),
                pointer_form,
                fields: Vec::new(),
            },
            meta: TypeMeta::default(),
        }
    }

    impl FixtureBuilder {
        fn new() -> Self {
            let mut interns = Interns::new();
            let u8_ty = TypeId(0);
            let usize_ty = TypeId(1);
            let bool_ty = TypeId(2);
            let unit_ty = TypeId(3);
            let str_ty = TypeId(4);
            let ref_str_ty = TypeId(5);
            let slice_u8_ty = TypeId(6);
            let ref_slice_u8_ty = TypeId(7);
            let ptr_u8_ty = TypeId(8);
            let ptr_str_ty = TypeId(9);
            let user_struct_ty = TypeId(10);
            let std_iter_ty = TypeId(11);

            let mut types = TypeTable::new();
            types.insert(make_desc(
                0,
                TypeKind::Integer {
                    bits: 8,
                    signed: false,
                },
                Some(1),
                Some((false, 8)),
                None,
                false,
            ));
            types.insert(make_desc(
                1,
                TypeKind::Integer {
                    bits: 32,
                    signed: false,
                },
                Some(4),
                Some((false, 32)),
                None,
                false,
            ));
            types.insert(make_desc(2, TypeKind::Bool, Some(1), None, None, false));
            types.insert(make_desc(
                3,
                TypeKind::Tuple(Vec::new()),
                Some(0),
                None,
                None,
                false,
            ));
            types.insert(make_desc(4, TypeKind::Str, None, None, None, false));
            types.insert(make_desc(
                5,
                TypeKind::Reference {
                    pointee: str_ty,
                    mutable: false,
                },
                Some(8),
                None,
                Some(PointerForm::Str),
                false,
            ));
            types.insert(make_desc(
                6,
                TypeKind::Slice(u8_ty),
                None,
                None,
                None,
                false,
            ));
            types.insert(make_desc(
                7,
                TypeKind::Reference {
                    pointee: slice_u8_ty,
                    mutable: false,
                },
                Some(8),
                None,
                Some(PointerForm::FatSlice),
                false,
            ));
            types.insert(make_desc(
                8,
                TypeKind::RawPointer {
                    pointee: u8_ty,
                    mutable: false,
                },
                Some(4),
                None,
                Some(PointerForm::Slot),
                false,
            ));
            types.insert(make_desc(
                9,
                TypeKind::RawPointer {
                    pointee: str_ty,
                    mutable: false,
                },
                Some(8),
                None,
                Some(PointerForm::FatSlice),
                false,
            ));
            types.insert(make_desc(
                10,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 99,
                        local_hash: 1,
                    },
                    form: NominalForm::Struct,
                    args: Vec::new(),
                    variants: Vec::new(),
                    niche: None,
                },
                Some(8),
                None,
                None,
                true,
            ));
            types.insert(make_desc(
                11,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    form: NominalForm::Struct,
                    args: Vec::new(),
                    variants: Vec::new(),
                    niche: None,
                },
                Some(8),
                None,
                None,
                true,
            ));
            interns.types = types;
            Self {
                interns,
                u8_ty,
                usize_ty,
                bool_ty,
                unit_ty,
                ref_str_ty,
                ref_slice_u8_ty,
                ptr_u8_ty,
                ptr_str_ty,
                user_struct_ty,
                std_iter_ty,
            }
        }

        #[allow(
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
            let mut ref_set = BTreeSet::new();
            for r in refs {
                ref_set.insert(JsName::new((*r).to_owned()));
            }
            let body = Body {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id,
                        local_hash,
                    },
                    instantiation: 1,
                },
                kind: BodyKind::Function {
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                },
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            };
            let mut jir = LinkJir::default();
            jir.use_interns(self.interns.clone());
            jir.body = Some(body);
            let item = LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: ref_set,
                zombies: Vec::new(),
                linkage,
                debug_path: name.to_owned(),
                crate_name: crate_name.to_owned(),
                order: None,
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Default,
                jir,
            };
            (js_name, item, func)
        }
    }

    fn val_def(ty: TypeId) -> ValueDef {
        ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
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
        let mut values = Vec::new();
        let mut params = Vec::new();
        for ty in &param_tys {
            let id = ValueId(values.len() as u32);
            params.push(id);
            values.push(val_def(*ty));
        }
        for ty in extra_tys {
            values.push(val_def(ty));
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
            params: params.clone(),
            values: IndexVec::from(values),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                id: RBlockId(0),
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

    fn run_program(items: Vec<(JsName, LinkItem, Func)>, mode: StrProvenanceMode) -> bool {
        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        for (name, item, func) in items {
            table.insert(name.clone(), item);
            funcs.insert(name, Ok(func));
        }
        analyze_reachable_with_mode(&table, &funcs, &BTreeMap::new(), &[], mode)
    }

    #[test]
    fn direct_str_as_ptr_sub_triggers_fat_str() {
        let fb = FixtureBuilder::new();
        let func = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.ref_str_ty],
            fb.usize_ty,
            vec![
                fb.ptr_u8_ty,
                fb.ptr_u8_ty,
                fb.usize_ty,
                fb.usize_ty,
                fb.usize_ty,
            ],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: fb.ref_str_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(2),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(3),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(6),
                    OpKind::Binary {
                        op: BinaryOp::Sub,
                        l: ValueId(4),
                        r: ValueId(5),
                        ty: fb.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(6))),
        );
        let item = fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &[],
            func,
        );
        assert!(run_program(vec![item.clone()], StrProvenanceMode::Auto));
        assert!(!run_program(vec![item], StrProvenanceMode::Off));
    }

    #[test]
    fn pest_ptr_eq_on_str_triggers_fat_str() {
        let fb = FixtureBuilder::new();
        let func = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.ref_str_ty],
            fb.bool_ty,
            vec![fb.ptr_str_ty, fb.ptr_str_ty, fb.bool_ty],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ptr_str_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: fb.ref_str_ty,
                        to: fb.ptr_str_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: ValueId(2),
                        r: ValueId(3),
                        ty: fb.ptr_str_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(4))),
        );
        let item = fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &[],
            func,
        );
        assert!(run_program(vec![item], StrProvenanceMode::Auto));
    }

    #[test]
    fn winnow_two_as_bytes_offset_from_triggers_fat_str() {
        let mut fb = FixtureBuilder::new();
        let offset_sym = fb.interns.intern_str("winnow_offset_from");
        let offset_fn = make_func(
            99,
            2,
            vec![fb.ref_slice_u8_ty, fb.ref_slice_u8_ty],
            fb.usize_ty,
            vec![
                fb.ptr_u8_ty,
                fb.ptr_u8_ty,
                fb.usize_ty,
                fb.usize_ty,
                fb.usize_ty,
            ],
            vec![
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
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: fb.ref_slice_u8_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(2),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(3),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(6),
                    OpKind::Binary {
                        op: BinaryOp::Sub,
                        l: ValueId(4),
                        r: ValueId(5),
                        ty: fb.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(6))),
        );
        let main_fn = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.ref_slice_u8_ty, fb.ref_slice_u8_ty, fb.usize_ty],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(1),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 99,
                                    local_hash: 2,
                                },
                                instantiation: 1,
                            },
                            link_name: offset_sym,
                        },
                        function: None,
                        args: vec![ValueId(2), ValueId(3)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(4))),
        );
        let items = vec![
            fb.make_item(
                "main",
                "user",
                99,
                1,
                Linkage::exported("main".into()),
                &["winnow_offset_from"],
                main_fn,
            ),
            fb.make_item(
                "winnow_offset_from",
                "user",
                99,
                2,
                Linkage::internal(),
                &[],
                offset_fn,
            ),
        ];
        assert!(run_program(items, StrProvenanceMode::Auto));
    }

    #[test]
    fn single_as_bytes_slice_iter_does_not_trigger() {
        let mut fb = FixtureBuilder::new();
        let off_name = fb.interns.intern_str("ptr_offset_from_unsigned");
        let func = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.usize_ty],
            fb.usize_ty,
            vec![
                fb.ref_slice_u8_ty, // 2: b = s.as_bytes()
                fb.ptr_u8_ty,       // 3: ptr = b.as_ptr()
                fb.ptr_u8_ty,       // 4: end = ptr.offset(len)
                fb.std_iter_ty,     // 5: Iter { ptr, end }
                fb.ptr_u8_ty,       // 6: iter.ptr
                fb.ptr_u8_ty,       // 7: iter.end
                fb.bool_ty,         // 8: iter.ptr == iter.end
                fb.usize_ty,        // 9: ptr as usize
                fb.usize_ty,        // 10: const 7
                fb.usize_ty,        // 11: addr & 7
                fb.usize_ty,        // 12: offset_from_unsigned(end, ptr)
            ],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: fb.ref_slice_u8_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(3),
                        r: ValueId(1),
                        ty: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Aggregate {
                        ty: fb.std_iter_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(3), ValueId(4)],
                    },
                ),
                op(
                    Some(6),
                    OpKind::Field {
                        base: ValueId(5),
                        variant: None,
                        field: 0,
                    },
                ),
                op(
                    Some(7),
                    OpKind::Field {
                        base: ValueId(5),
                        variant: None,
                        field: 1,
                    },
                ),
                op(
                    Some(8),
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: ValueId(6),
                        r: ValueId(7),
                        ty: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(9),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(6),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(10),
                    OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
                ),
                op(
                    Some(11),
                    OpKind::Binary {
                        op: BinaryOp::BitAnd,
                        l: ValueId(9),
                        r: ValueId(10),
                        ty: fb.usize_ty,
                    },
                ),
                op(
                    Some(12),
                    OpKind::Intrinsic {
                        name: off_name,
                        types: vec![fb.u8_ty],
                        fallback: None,
                        args: vec![ValueId(7), ValueId(6)],
                        track_caller: CallerLocation::None,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(12))),
        );
        let core_dummy = make_func(
            1,
            0,
            vec![],
            fb.unit_ty,
            vec![],
            vec![],
            RTerm::Return(None),
        );
        let items = vec![
            fb.make_item(
                "main",
                "user",
                99,
                1,
                Linkage::exported("main".into()),
                &[],
                func,
            ),
            fb.make_item(
                "core_dummy",
                "core",
                1,
                0,
                Linkage::internal(),
                &[],
                core_dummy,
            ),
        ];
        assert!(!run_program(items.clone(), StrProvenanceMode::Auto));
        assert!(run_program(items, StrProvenanceMode::Fat));
    }

    #[test]
    fn memchr_single_slice_distance_and_align_does_not_trigger() {
        let mut fb = FixtureBuilder::new();
        let memchr_sym = fb.interns.intern_str("memchr_scan");
        let as_usize_sym = fb.interns.intern_str("ptr_as_usize");
        let off_name = fb.interns.intern_str("ptr_offset_from");

        let as_usize_fn = make_func(
            99,
            3,
            vec![fb.ptr_u8_ty],
            fb.usize_ty,
            vec![fb.usize_ty],
            vec![op(
                Some(1),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(0),
                    from: fb.ptr_u8_ty,
                    to: fb.usize_ty,
                },
            )],
            RTerm::Return(Some(ValueId(1))),
        );

        let memchr_fn = make_func(
            99,
            2,
            vec![fb.ref_slice_u8_ty, fb.usize_ty],
            fb.usize_ty,
            vec![
                fb.ptr_u8_ty,
                fb.ptr_u8_ty,
                fb.usize_ty,
                fb.usize_ty,
                fb.usize_ty,
                fb.usize_ty,
            ],
            vec![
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
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(2),
                        r: ValueId(1),
                        ty: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 99,
                                    local_hash: 3,
                                },
                                instantiation: 1,
                            },
                            link_name: as_usize_sym,
                        },
                        function: None,
                        args: vec![ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Const(ConstTree::Scalar { bits: 15, bytes: 4 }),
                ),
                op(
                    Some(6),
                    OpKind::Binary {
                        op: BinaryOp::BitAnd,
                        l: ValueId(4),
                        r: ValueId(5),
                        ty: fb.usize_ty,
                    },
                ),
                op(
                    Some(7),
                    OpKind::Intrinsic {
                        name: off_name,
                        types: vec![fb.u8_ty],
                        fallback: None,
                        args: vec![ValueId(3), ValueId(2)],
                        track_caller: CallerLocation::None,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(7))),
        );

        let main_fn = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.usize_ty],
            fb.usize_ty,
            vec![fb.ref_slice_u8_ty, fb.usize_ty],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 99,
                                    local_hash: 2,
                                },
                                instantiation: 1,
                            },
                            link_name: memchr_sym,
                        },
                        function: None,
                        args: vec![ValueId(2), ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(3))),
        );

        let items = vec![
            fb.make_item(
                "main",
                "user",
                99,
                1,
                Linkage::exported("main".into()),
                &["memchr_scan"],
                main_fn,
            ),
            fb.make_item(
                "memchr_scan",
                "user",
                99,
                2,
                Linkage::internal(),
                &["ptr_as_usize"],
                memchr_fn,
            ),
            fb.make_item(
                "ptr_as_usize",
                "user",
                99,
                3,
                Linkage::internal(),
                &[],
                as_usize_fn,
            ),
        ];
        assert!(!run_program(items, StrProvenanceMode::Auto));
    }

    #[test]
    fn serde_json_slice_read_struct_does_not_trigger() {
        let fb = FixtureBuilder::new();
        let func = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.ptr_u8_ty],
            fb.bool_ty,
            vec![
                fb.ref_slice_u8_ty,
                fb.user_struct_ty,
                fb.ref_slice_u8_ty,
                fb.ptr_u8_ty,
                fb.bool_ty,
            ],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Aggregate {
                        ty: fb.user_struct_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(2)],
                    },
                ),
                op(
                    Some(4),
                    OpKind::Field {
                        base: ValueId(3),
                        variant: None,
                        field: 0,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(4),
                        from: fb.ref_slice_u8_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(6),
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: ValueId(5),
                        r: ValueId(1),
                        ty: fb.ptr_u8_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(6))),
        );
        let item = fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &[],
            func,
        );
        assert!(!run_program(vec![item], StrProvenanceMode::Auto));
    }

    #[test]
    fn core_internal_provenance_does_not_trigger_normal_programs() {
        let mut fb = FixtureBuilder::new();
        let core_fn_sym = fb.interns.intern_str("core_str_internal");
        let core_fn = make_func(
            1,
            10,
            vec![fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.ptr_u8_ty, fb.usize_ty],
            vec![
                op(
                    Some(1),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(1),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(2))),
        );
        let main_fn = make_func(
            99,
            1,
            vec![fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.usize_ty],
            vec![op(
                Some(1),
                OpKind::Call {
                    callee: Callee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 10,
                            },
                            instantiation: 1,
                        },
                        link_name: core_fn_sym,
                    },
                    function: None,
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
            )],
            RTerm::Return(Some(ValueId(1))),
        );
        let items = vec![
            fb.make_item(
                "main",
                "user",
                99,
                1,
                Linkage::exported("main".into()),
                &["core_str_internal"],
                main_fn,
            ),
            fb.make_item(
                "core_str_internal",
                "core",
                1,
                10,
                Linkage::internal(),
                &[],
                core_fn,
            ),
        ];
        assert!(!run_program(items, StrProvenanceMode::Auto));
    }

    fn build_fmt_arguments_test(args_crate_id: u64, taint_args_field: bool) -> bool {
        let mut fb = FixtureBuilder::new();
        let template_key = fb.interns.intern_str("template");
        let args_key = fb.interns.intern_str("args");
        let variant_name = fb.interns.intern_str("Arguments");
        let mut args_desc = make_desc(
            20,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: args_crate_id,
                    local_hash: 42,
                },
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: variant_name,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(template_key),
                            ty: fb.ptr_u8_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(args_key),
                            ty: fb.ptr_u8_ty,
                            offset: 4,
                        },
                    ],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            Some(8),
            None,
            None,
            true,
        );
        args_desc.name = Some(fb.interns.intern_str("core::fmt::Arguments"));
        let args_ty = TypeId(20);
        fb.interns.types.insert(args_desc);

        // Register crate_id = 1 as stdlib (`core`) via a reachable dummy core item.
        let core_noop_sym = fb.interns.intern_str("core_noop");
        let core_noop = make_func(
            1,
            10,
            vec![],
            fb.unit_ty,
            vec![],
            vec![],
            RTerm::Return(None),
        );

        let (template_field, args_field) = if taint_args_field {
            (ValueId(1), ValueId(2))
        } else {
            (ValueId(2), ValueId(1))
        };
        let main_fn = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.ptr_u8_ty],
            fb.unit_ty,
            vec![fb.ptr_u8_ty, args_ty, fb.unit_ty, fb.unit_ty],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Aggregate {
                        ty: args_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![template_field, args_field],
                    },
                ),
                op(
                    Some(4),
                    OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 10,
                                },
                                instantiation: 1,
                            },
                            link_name: core_noop_sym,
                        },
                        function: None,
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Call {
                        callee: Callee::Virtual {
                            slot: 3,
                            receiver: fb.ptr_u8_ty,
                        },
                        function: None,
                        args: vec![ValueId(1), ValueId(3)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                ),
            ],
            RTerm::Return(None),
        );
        let items = vec![
            fb.make_item(
                "main",
                "user",
                99,
                1,
                Linkage::exported("main".into()),
                &["core_noop"],
                main_fn,
            ),
            fb.make_item(
                "core_noop",
                "core",
                1,
                10,
                Linkage::internal(),
                &[],
                core_noop,
            ),
        ];
        run_program(items, StrProvenanceMode::Auto)
    }

    #[test]
    fn fmt_arguments_from_str_to_dyn_write_does_not_trigger() {
        assert!(
            !build_fmt_arguments_test(1, false),
            "core::fmt::Arguments::from_str template pointer passed to dyn fmt::Write must not force fat_str"
        );
    }

    #[test]
    fn fmt_arguments_with_str_raw_in_args_field_still_triggers() {
        assert!(
            build_fmt_arguments_test(1, true),
            "StrRaw passed via core::fmt::Arguments.args (e.g. write!(w, \"{{:p}}\", s.as_ptr())) must fail closed"
        );
    }

    #[test]
    fn user_struct_named_arguments_still_triggers() {
        assert!(
            build_fmt_arguments_test(99, false),
            "non-stdlib struct with template/args fields must still fail closed"
        );
    }

    fn run_plan(items: Vec<(JsName, LinkItem, Func)>) -> StrProvenancePlan {
        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        for (name, item, func) in items {
            table.insert(name.clone(), item);
            funcs.insert(name, Ok(func));
        }
        analyze_plan_with_mode(
            &table,
            &funcs,
            &BTreeMap::new(),
            &[],
            StrProvenanceMode::Auto,
        )
    }

    fn run_region(items: Vec<(JsName, LinkItem, Func)>) -> FatStrRegion {
        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        for (name, item, func) in items {
            table.insert(name.clone(), item);
            funcs.insert(name, Ok(func));
        }
        compute_fat_region_with_mode(
            &table,
            &funcs,
            &BTreeMap::new(),
            &crate::lower::js::unsize::VtableIndex::new(),
            &[],
            true,
            true,
            StrProvenanceMode::Auto,
        )
    }

    #[test]
    fn decoupled_str_prov_winnow_subslice_offset_does_not_observe_string() {
        let fb = FixtureBuilder::new();
        // Relative offset between two `&[u8]` slices derived from `&str` parameters (winnow pattern):
        // triggers `fat_str = true`, but does NOT observe owned `String` provenance.
        let func = make_func(
            99,
            1,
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
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(1),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                ),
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
                        op: BinaryOp::Sub,
                        l: ValueId(7),
                        r: ValueId(6),
                        ty: fb.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(8))),
        );
        let plan = run_plan(vec![fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &[],
            func,
        )]);
        assert!(
            plan.fat_str,
            "winnow-style relative subslice offset must enable fat_str"
        );
        assert!(
            !plan.string_provenance_observed,
            "pure &str relative offset without String must keep string_provenance_observed = false"
        );
    }

    #[test]
    fn decoupled_str_prov_string_as_ptr_and_ptr_eq_fail_closed() {
        // Case 1: `ptr::eq(s1.as_ptr(), s2.as_ptr())` on `&str` -> `string_provenance_observed = true`.
        let fb = FixtureBuilder::new();
        let ptr_eq_fn = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.ref_str_ty],
            fb.bool_ty,
            vec![fb.ptr_u8_ty, fb.ptr_u8_ty, fb.bool_ty],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: fb.ref_str_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: ValueId(2),
                        r: ValueId(3),
                        ty: fb.ptr_u8_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(4))),
        );
        let plan_eq = run_plan(vec![fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &[],
            ptr_eq_fn,
        )]);
        assert!(plan_eq.fat_str && plan_eq.string_provenance_observed);

        // Case 2: `String` feeding relative `offset_from` -> `string_provenance_observed = true`.
        let mut fb2 = FixtureBuilder::new();
        let string_ty = TypeId(40);
        let ref_string_ty = TypeId(41);
        let mut s_desc = make_desc(
            40,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 40,
                },
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: Vec::new(),
                niche: None,
            },
            Some(12),
            None,
            None,
            true,
        );
        s_desc.meta.candidate = rcgjs_object::jir::types::RepresentationCandidate::String;
        fb2.interns.types.insert(s_desc);
        fb2.interns.types.insert(make_desc(
            41,
            TypeKind::Reference {
                pointee: string_ty,
                mutable: false,
            },
            Some(4),
            None,
            Some(PointerForm::Thin),
            false,
        ));
        let str_from_string = make_func(
            99,
            2,
            vec![ref_string_ty, fb2.ref_str_ty],
            fb2.usize_ty,
            vec![
                fb2.ref_slice_u8_ty,
                fb2.ref_slice_u8_ty,
                fb2.ptr_u8_ty,
                fb2.ptr_u8_ty,
                fb2.usize_ty,
                fb2.usize_ty,
                fb2.usize_ty,
            ],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: ref_string_ty,
                        to: fb2.ref_slice_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(1),
                        from: fb2.ref_str_ty,
                        to: fb2.ref_slice_u8_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: fb2.ref_slice_u8_ty,
                        to: fb2.ptr_u8_ty,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(3),
                        from: fb2.ref_slice_u8_ty,
                        to: fb2.ptr_u8_ty,
                    },
                ),
                op(
                    Some(6),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(4),
                        from: fb2.ptr_u8_ty,
                        to: fb2.usize_ty,
                    },
                ),
                op(
                    Some(7),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(5),
                        from: fb2.ptr_u8_ty,
                        to: fb2.usize_ty,
                    },
                ),
                op(
                    Some(8),
                    OpKind::Binary {
                        op: BinaryOp::Sub,
                        l: ValueId(7),
                        r: ValueId(6),
                        ty: fb2.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(8))),
        );
        let plan_str = run_plan(vec![fb2.make_item(
            "main",
            "user",
            99,
            2,
            Linkage::exported("main".into()),
            &[],
            str_from_string,
        )]);
        assert!(
            plan_str.fat_str && plan_str.string_provenance_observed,
            "String-derived bytes reaching offset_from must fail closed"
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "builds 4-function region graph fixture inline for both small clone and large exit cases"
    )]
    fn fat_region_isolates_single_str_entry_shared_clones_and_large_exit_adapters() {
        let build_graph = |shared_blocks: usize| -> FatStrRegion {
            let mut fb = FixtureBuilder::new();
            let parse_sym = fb.interns.intern_str("parse_entry");
            let trigger_sym = fb.interns.intern_str("winnow_trigger");
            let shared_sym = fb.interns.intern_str("shared_helper");

            // `main(s: &str) -> usize` (exported, stays in !R): calls `parse_entry(s)` and `shared_helper(s)`.
            let main_fn = make_func(
                99,
                1,
                vec![fb.ref_str_ty],
                fb.usize_ty,
                vec![fb.usize_ty, fb.usize_ty, fb.usize_ty],
                vec![
                    op(
                        Some(1),
                        OpKind::Call {
                            callee: Callee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 99,
                                        local_hash: 2,
                                    },
                                    instantiation: 1,
                                },
                                link_name: parse_sym,
                            },
                            function: None,
                            args: vec![ValueId(0)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                            host: None,
                        },
                    ),
                    op(
                        Some(2),
                        OpKind::Call {
                            callee: Callee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 99,
                                        local_hash: 4,
                                    },
                                    instantiation: 1,
                                },
                                link_name: shared_sym,
                            },
                            function: None,
                            args: vec![ValueId(0)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                            host: None,
                        },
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

            // `parse_entry(s: &str) -> usize` (single-&str entry boundary for R).
            let parse_fn = make_func(
                99,
                2,
                vec![fb.ref_str_ty],
                fb.usize_ty,
                vec![fb.usize_ty, fb.usize_ty, fb.usize_ty],
                vec![
                    op(
                        Some(1),
                        OpKind::Call {
                            callee: Callee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 99,
                                        local_hash: 3,
                                    },
                                    instantiation: 1,
                                },
                                link_name: trigger_sym,
                            },
                            function: None,
                            args: vec![ValueId(0), ValueId(0)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                            host: None,
                        },
                    ),
                    op(
                        Some(2),
                        OpKind::Call {
                            callee: Callee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 99,
                                        local_hash: 4,
                                    },
                                    instantiation: 1,
                                },
                                link_name: shared_sym,
                            },
                            function: None,
                            args: vec![ValueId(0)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                            host: None,
                        },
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

            // `winnow_trigger(a: &str, b: &str) -> usize` (relative subslice offset).
            let trigger_fn = make_func(
                99,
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
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(0),
                            from: fb.ref_str_ty,
                            to: fb.ref_slice_u8_ty,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(1),
                            from: fb.ref_str_ty,
                            to: fb.ref_slice_u8_ty,
                        },
                    ),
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
                            op: BinaryOp::Sub,
                            l: ValueId(7),
                            r: ValueId(6),
                            ty: fb.usize_ty,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(8))),
            );

            // `shared_helper(s: &str) -> usize` with `shared_blocks` chained blocks.
            let mut blocks = IndexVec::new();
            for bi in 0..shared_blocks {
                let term = if bi + 1 < shared_blocks {
                    RTerm::Goto(RBlockId((bi + 1) as u32), Vec::new())
                } else {
                    RTerm::Return(Some(ValueId(1)))
                };
                let plain_ops = if bi == 0 {
                    vec![op(
                        Some(1),
                        OpKind::Unary {
                            op: rcgjs_object::jir::semantic::UnaryOp::PtrMetadata,
                            v: ValueId(0),
                            ty: fb.ref_str_ty,
                        },
                    )]
                } else {
                    Vec::new()
                };
                blocks.push(RBlock {
                    id: RBlockId(bi as u32),
                    params: if bi == 0 {
                        vec![ValueId(0)]
                    } else {
                        Vec::new()
                    },
                    plain_ops,
                    term,
                });
            }
            let shared_fn = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 99,
                        local_hash: 4,
                    },
                    instantiation: 1,
                },
                sig: Signature {
                    arguments: vec![fb.ref_str_ty],
                    result: fb.usize_ty,
                    abi: AbiSignature::default(),
                },
                params: vec![ValueId(0)],
                cells: IndexVec::new(),
                values: IndexVec::from(vec![
                    ValueDef {
                        ty: fb.ref_str_ty,
                        origin: OriginId(0),
                        carrier: Carrier::Baseline,
                    },
                    ValueDef {
                        ty: fb.usize_ty,
                        origin: OriginId(0),
                        carrier: Carrier::Baseline,
                    },
                ]),
                blocks,
            };

            run_region(vec![
                fb.make_item(
                    "main",
                    "user",
                    99,
                    1,
                    Linkage::exported("main".into()),
                    &["parse_entry", "shared_helper"],
                    main_fn,
                ),
                fb.make_item(
                    "parse_entry",
                    "user",
                    99,
                    2,
                    Linkage::internal(),
                    &["winnow_trigger", "shared_helper"],
                    parse_fn,
                ),
                fb.make_item(
                    "winnow_trigger",
                    "user",
                    99,
                    3,
                    Linkage::internal(),
                    &[],
                    trigger_fn,
                ),
                fb.make_item(
                    "shared_helper",
                    "user",
                    99,
                    4,
                    Linkage::internal(),
                    &[],
                    shared_fn,
                ),
            ])
        };

        // Small shared downward helper (< 24 blocks) -> cloned into `shared_clones`.
        let small = build_graph(2);
        assert!(small.enabled, "region partitioning must succeed");
        assert!(small.fat_only.contains(&JsName::new("parse_entry".into())));
        assert!(small
            .fat_only
            .contains(&JsName::new("winnow_trigger".into())));
        assert!(!small.fat_only.contains(&JsName::new("main".into())));
        assert_eq!(
            small
                .entry_str_params
                .get(&JsName::new("parse_entry".into())),
            Some(&0)
        );
        assert!(small
            .shared_clones
            .contains(&JsName::new("shared_helper".into())));
        assert!(small.exit_str_params.is_empty());

        // Large shared downward helper (>= 24 blocks) -> routed through `$f2b` exit adapter.
        let large = build_graph(26);
        assert!(
            large.enabled,
            "region partitioning with exit adapter must succeed"
        );
        assert!(
            large.shared_clones.is_empty(),
            "large shared single-&str callee must use exit adapter rather than cloning"
        );
        assert_eq!(
            large
                .exit_str_params
                .get(&JsName::new("shared_helper".into())),
            Some(&0)
        );
    }

    #[test]
    fn fat_region_ty_may_carry_str_excludes_owned_arc_str_and_fails_closed_on_exported_trigger() {
        let mut fb = FixtureBuilder::new();
        let str_ty = TypeId(4);
        let box_str_ty = TypeId(45);
        let arc_name = fb.interns.intern_str("Arc");
        fb.interns.types.insert(make_desc(
            45,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 45,
                },
                form: NominalForm::Struct,
                args: vec![str_ty],
                variants: vec![VariantDescriptor {
                    name: arc_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: fb.ptr_str_ty,
                        offset: 0,
                    }],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            Some(8),
            None,
            None,
            true,
        ));
        assert!(
            !ty_may_carry_str(&fb.interns.types, box_str_ty),
            "Arc<str>/Box<str> (raw *const str, not &str) must not poison region boundary checks"
        );
        assert!(ty_may_carry_str(&fb.interns.types, fb.ref_str_ty));

        // Exporting the trigger function directly leaves zero functions in !R -> must fail closed.
        let exported_trigger = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.ref_str_ty],
            fb.usize_ty,
            vec![
                fb.ptr_u8_ty,
                fb.ptr_u8_ty,
                fb.usize_ty,
                fb.usize_ty,
                fb.usize_ty,
            ],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: fb.ref_str_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(2),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(3),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(6),
                    OpKind::Binary {
                        op: BinaryOp::Sub,
                        l: ValueId(5),
                        r: ValueId(4),
                        ty: fb.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(6))),
        );
        let region = run_region(vec![fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &[],
            exported_trigger,
        )]);
        assert!(!region.enabled, "exported trigger must fail closed");
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "self-contained fixture constructing functions, types, and vtable for inlined-unsize region test"
    )]
    fn fat_region_follows_inlined_unsize_vtable_and_fails_closed_on_declined_method() {
        let mut fb = FixtureBuilder::new();
        let trait_def = DefinitionId {
            crate_id: 1,
            local_hash: 700,
        };
        let dyn_write_ty = TypeId(70);
        let ref_mut_buf_ty = TypeId(71);
        let ref_mut_dyn_ty = TypeId(72);
        fb.interns.types.insert(make_desc(
            70,
            TypeKind::Dynamic {
                principal: Some(trait_def),
                auto: Vec::new(),
            },
            None,
            None,
            None,
            true,
        ));
        fb.interns.types.insert(make_desc(
            71,
            TypeKind::Reference {
                pointee: fb.user_struct_ty,
                mutable: true,
            },
            Some(4),
            None,
            Some(PointerForm::Thin),
            false,
        ));
        fb.interns.types.insert(make_desc(
            72,
            TypeKind::Reference {
                pointee: dyn_write_ty,
                mutable: true,
            },
            Some(8),
            None,
            Some(PointerForm::FatDyn),
            false,
        ));

        let entry_sym = fb.interns.intern_str("fat_entry");
        let write_str_sym = fb.interns.intern_str("buf_write_str");
        let push_str_sym = fb.interns.intern_str("buf_push_str");
        let lit_sym = fb.interns.intern_str("hello");
        let vtable_name = JsName::new("vtable$user$Buf$Write$h1".to_owned());

        // Exported `main(buf: &mut Buf) -> usize` (stays in !R) calls `fat_entry(buf)`.
        let main_fn = make_func(
            99,
            1,
            vec![ref_mut_buf_ty],
            fb.usize_ty,
            vec![fb.usize_ty],
            vec![op(
                Some(1),
                OpKind::Call {
                    callee: Callee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 99,
                                local_hash: 2,
                            },
                            instantiation: 1,
                        },
                        link_name: entry_sym,
                    },
                    function: None,
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
            )],
            RTerm::Return(Some(ValueId(1))),
        );

        // `fat_entry(buf: &mut Buf) -> usize`:
        // 1) triggers `fat_str` via an internal `&str` literal's ptr address sub, AND
        // 2) contains an inlined `CastKind::PointerCoercion` (&mut Buf -> &mut dyn Write),
        //    with EMPTY pre-inline `item.refs` (simulating Phase O inlining `Write::write_fmt`).
        let fat_entry_fn = make_func(
            99,
            2,
            vec![ref_mut_buf_ty],
            fb.usize_ty,
            vec![
                fb.ref_str_ty,
                fb.ptr_u8_ty,
                fb.usize_ty,
                fb.usize_ty,
                ref_mut_dyn_ty,
            ],
            vec![
                op(Some(1), OpKind::Const(ConstTree::Str(lit_sym))),
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: fb.ref_str_ty,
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
                op(
                    Some(4),
                    OpKind::Binary {
                        op: BinaryOp::Sub,
                        l: ValueId(3),
                        r: ValueId(3),
                        ty: fb.usize_ty,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: ref_mut_buf_ty,
                        to: ref_mut_dyn_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(4))),
        );

        // Vtable method `buf_write_str(&mut Buf, &str)` calls `buf_push_str(&mut Buf, &str)`.
        let write_str_fn = make_func(
            99,
            3,
            vec![ref_mut_buf_ty, fb.ref_str_ty],
            fb.unit_ty,
            vec![fb.unit_ty],
            vec![op(
                Some(2),
                OpKind::Call {
                    callee: Callee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 99,
                                local_hash: 4,
                            },
                            instantiation: 1,
                        },
                        link_name: push_str_sym,
                    },
                    function: None,
                    args: vec![ValueId(0), ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
            )],
            RTerm::Return(None),
        );
        let push_str_fn = make_func(
            99,
            4,
            vec![ref_mut_buf_ty, fb.ref_str_ty],
            fb.unit_ty,
            vec![],
            vec![],
            RTerm::Return(None),
        );

        // Vtable item referencing `buf_write_str`.
        let mut vt_refs = BTreeSet::new();
        vt_refs.insert(JsName::new("buf_write_str".to_owned()));
        let mut vt_jir = LinkJir::default();
        vt_jir.use_interns(fb.interns.clone());
        vt_jir.body = Some(Body {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 99,
                    local_hash: 5,
                },
                instantiation: 1,
            },
            kind: BodyKind::Vtable {
                concrete: fb.user_struct_ty,
                trait_ref: Some(trait_def),
                entries: vec![VtableEntry::Method(
                    rcgjs_object::jir::semantic::DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 99,
                                local_hash: 3,
                            },
                            instantiation: 1,
                        },
                        link_name: write_str_sym,
                    },
                )],
            },
            semantic: BodySemantic::Ordinary,
            signature: rcgjs_object::jir::semantic::Signature {
                arguments: Vec::new(),
                result: fb.unit_ty,
                abi: push_str_fn.sig.abi,
            },
        });
        let vt_item = LinkItem {
            name: vtable_name.clone(),
            kind: ItemKind::Vtable,
            js: String::new(),
            refs: vt_refs,
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: vtable_name.as_str().to_owned(),
            crate_name: "user".to_owned(),
            order: None,
            map: ItemMap::default(),
            dts: None,
            optimization: OptimizationInfo::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: vt_jir,
        };

        let mut vtables = crate::lower::js::unsize::VtableIndex::new();
        vtables.insert(
            (fb.user_struct_ty, Some(trait_def)),
            vtable_name.as_str().to_owned(),
        );

        let (main_k, main_item, main_f) = fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &["fat_entry"],
            main_fn,
        );
        // Deliberately pass `&[]` for `fat_entry`'s pre-inline `item.refs` so the vtable is
        // ONLY discoverable through `OpKind::Cast { PointerCoercion }`.
        let (entry_k, entry_item, entry_f) = fb.make_item(
            "fat_entry",
            "user",
            99,
            2,
            Linkage::internal(),
            &[],
            fat_entry_fn,
        );
        let (write_k, write_item, write_f) = fb.make_item(
            "buf_write_str",
            "user",
            99,
            3,
            Linkage::internal(),
            &["buf_push_str"],
            write_str_fn,
        );
        let (push_k, push_item, push_f) = fb.make_item(
            "buf_push_str",
            "user",
            99,
            4,
            Linkage::internal(),
            &[],
            push_str_fn,
        );

        let mut table = BTreeMap::new();
        table.insert(main_k.clone(), main_item);
        table.insert(entry_k.clone(), entry_item);
        table.insert(write_k.clone(), write_item);
        table.insert(push_k.clone(), push_item);
        table.insert(vtable_name.clone(), vt_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(main_k, Ok(main_f));
        funcs.insert(entry_k, Ok(entry_f));
        funcs.insert(write_k.clone(), Ok(write_f));
        funcs.insert(push_k.clone(), Ok(push_f));

        let region = compute_fat_region_with_mode(
            &table,
            &funcs,
            &BTreeMap::new(),
            &vtables,
            &[],
            false,
            true,
            StrProvenanceMode::Auto,
        );
        assert!(region.enabled, "region should activate around fat_entry");
        assert!(
            region.fat_only_vtables.contains(&vtable_name),
            "inlined unsize vtable must enter fat_only_vtables"
        );
        assert!(
            region.fat_only.contains(&write_k),
            "vtable write_str method must enter fat_only"
        );
        assert!(
            region.fat_only.contains(&push_k),
            "transitive callee buf_push_str must enter fat_only instead of staying in !R"
        );

        // If the `&str`-carrying vtable method is missing from `funcs` (e.g. declined),
        // region partitioning must fail closed instead of leaving a fat->bstr vtable mismatch.
        funcs.remove(&write_k);
        let declined_region = compute_fat_region_with_mode(
            &table,
            &funcs,
            &BTreeMap::new(),
            &vtables,
            &[],
            false,
            true,
            StrProvenanceMode::Auto,
        );
        assert!(
            !declined_region.enabled,
            "vtable with unmanaged &str method must fail closed"
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "self-contained fixture constructing functions and nested statics for transitive !R static closure test"
    )]
    fn region_fails_closed_when_bstr_static_transitively_references_fat_str_static() {
        // `!R` (`main`) references `OUTER_STATIC` whose initializer points to `INNER_STR_STATIC`
        // (carrying `&str`). `R` (`fat_entry`) directly references `INNER_STR_STATIC`. Transitive
        // `!R` static closure must detect that `INNER_STR_STATIC` is shared between `R` and `!R`
        // and fail closed instead of emitting `INNER_STR_STATIC` as a fat-slice object for `!R`.
        let run_case = |outer_refs_inner: bool| -> FatStrRegion {
            let mut fb = FixtureBuilder::new();
            let ref_inner_ty = TypeId(401);
            fb.interns.types.insert(make_desc(
                401,
                TypeKind::Reference {
                    pointee: fb.ref_str_ty,
                    mutable: false,
                },
                Some(4),
                None,
                Some(PointerForm::Thin),
                false,
            ));

            let inner_name = JsName::new("INNER_STR_STATIC".to_owned());
            let outer_name = JsName::new("OUTER_STATIC".to_owned());
            let inner_sym = fb.interns.intern_str(inner_name.as_str());
            let outer_sym = fb.interns.intern_str(outer_name.as_str());
            let entry_sym = fb.interns.intern_str("fat_entry");
            let shared_sym = fb.interns.intern_str("shared");
            let inner_def = DefinitionId {
                crate_id: 99,
                local_hash: 10,
            };
            let outer_def = DefinitionId {
                crate_id: 99,
                local_hash: 11,
            };

            // `fat_entry() -> usize`: observes `&str` pointer provenance via sub AND reads
            // `INNER_STR_STATIC`.
            let fat_entry_fn = make_func(
                99,
                2,
                vec![],
                fb.usize_ty,
                vec![fb.ref_str_ty, fb.ptr_u8_ty, fb.usize_ty, fb.usize_ty],
                vec![
                    op(
                        Some(0),
                        OpKind::Const(ConstTree::Global {
                            target: GlobalReference::Static {
                                definition: inner_def,
                                link_name: inner_sym,
                            },
                            offset: 0,
                        }),
                    ),
                    op(
                        Some(1),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: fb.ref_str_ty,
                            to: fb.ptr_u8_ty,
                        },
                    ),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(1),
                            from: fb.ptr_u8_ty,
                            to: fb.usize_ty,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Binary {
                            op: BinaryOp::Sub,
                            l: ValueId(2),
                            r: ValueId(2),
                            ty: fb.usize_ty,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(3))),
            );

            // Exported `main() -> usize` (stays in !R): reads `OUTER_STATIC` and calls `fat_entry`.
            let main_fn = make_func(
                99,
                1,
                vec![],
                fb.usize_ty,
                vec![ref_inner_ty, fb.usize_ty],
                vec![
                    op(
                        Some(0),
                        OpKind::Const(ConstTree::Global {
                            target: GlobalReference::Static {
                                definition: outer_def,
                                link_name: outer_sym,
                            },
                            offset: 0,
                        }),
                    ),
                    op(
                        Some(1),
                        OpKind::Call {
                            callee: Callee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 99,
                                        local_hash: 2,
                                    },
                                    instantiation: 1,
                                },
                                link_name: entry_sym,
                            },
                            function: None,
                            args: vec![],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                            host: None,
                        },
                    ),
                ],
                RTerm::Return(Some(ValueId(1))),
            );

            let abi = main_fn.sig.abi;
            let make_static_item = |name: &JsName,
                                    def: DefinitionId,
                                    ty: TypeId,
                                    init: ConstTree,
                                    refs: &[&str],
                                    interns: &Interns|
             -> LinkItem {
                let mut jir = LinkJir::default();
                jir.use_interns(interns.clone());
                jir.body = Some(Body {
                    item: ItemId {
                        definition: def,
                        instantiation: 1,
                    },
                    kind: BodyKind::Static {
                        mutable: false,
                        init,
                    },
                    semantic: BodySemantic::Ordinary,
                    signature: rcgjs_object::jir::semantic::Signature {
                        arguments: Vec::new(),
                        result: ty,
                        abi,
                    },
                });
                LinkItem {
                    name: name.clone(),
                    kind: ItemKind::Static,
                    js: String::new(),
                    refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: name.as_str().to_owned(),
                    crate_name: "user".to_owned(),
                    order: None,
                    map: ItemMap::default(),
                    dts: None,
                    optimization: OptimizationInfo::default(),
                    allocator_provider: AllocatorProvider::Default,
                    jir,
                }
            };

            let inner_item = make_static_item(
                &inner_name,
                inner_def,
                fb.ref_str_ty,
                ConstTree::Str(shared_sym),
                &[],
                &fb.interns,
            );
            let outer_item = if outer_refs_inner {
                make_static_item(
                    &outer_name,
                    outer_def,
                    ref_inner_ty,
                    ConstTree::Global {
                        target: GlobalReference::Static {
                            definition: inner_def,
                            link_name: inner_sym,
                        },
                        offset: 0,
                    },
                    &["INNER_STR_STATIC"],
                    &fb.interns,
                )
            } else {
                make_static_item(
                    &outer_name,
                    outer_def,
                    fb.unit_ty,
                    ConstTree::Unit,
                    &[],
                    &fb.interns,
                )
            };

            let (main_k, main_item, main_f) = fb.make_item(
                "main",
                "user",
                99,
                1,
                Linkage::exported("main".into()),
                &["fat_entry", "OUTER_STATIC"],
                main_fn,
            );
            let (entry_k, entry_item, entry_f) = fb.make_item(
                "fat_entry",
                "user",
                99,
                2,
                Linkage::internal(),
                &["INNER_STR_STATIC"],
                fat_entry_fn,
            );

            let mut table = BTreeMap::new();
            table.insert(main_k.clone(), main_item);
            table.insert(entry_k.clone(), entry_item);
            table.insert(inner_name, inner_item);
            table.insert(outer_name, outer_item);

            let mut funcs = BTreeMap::new();
            funcs.insert(main_k, Ok(main_f));
            funcs.insert(entry_k, Ok(entry_f));

            compute_fat_region_with_mode(
                &table,
                &funcs,
                &BTreeMap::new(),
                &crate::lower::js::unsize::VtableIndex::new(),
                &[],
                false,
                true,
                StrProvenanceMode::Auto,
            )
        };

        assert!(
            run_case(false).enabled,
            "control case: disjoint statics should keep fat region enabled"
        );
        assert!(
            !run_case(true).enabled,
            "shared `&str` static reached transitively through `!R` outer static must fail closed"
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "self-contained fixture constructing functions for transitive shared_clones region test"
    )]
    fn shared_clone_callee_propagates_transitively_into_shared_clones() {
        // Regression test for the `DebugTuple` region-leak bug (`coretests::result::test_fmt_default`):
        // When `!R` (`main`) calls `shared_mid` (which is also called from `R_up` `fat_entry`, so
        // `shared_mid` enters `shared_clones` with its original copy remaining in `!R`), any
        // `R \ R_up` callee `shared_leaf` reachable only from `shared_mid` is transitively
        // reachable from `!R` and MUST also be classified into `shared_clones` rather than
        // `fat_only`.
        let mut fb = FixtureBuilder::new();
        let entry_sym = fb.interns.intern_str("fat_entry");
        let mid_sym = fb.interns.intern_str("shared_mid");
        let leaf_sym = fb.interns.intern_str("shared_leaf");
        let lit_sym = fb.interns.intern_str("hello");

        // Exported `main()` (!R) calls both `fat_entry()` and `shared_mid("hello")`.
        let main_fn = make_func(
            99,
            1,
            vec![],
            fb.usize_ty,
            vec![fb.usize_ty, fb.ref_str_ty, fb.unit_ty],
            vec![
                op(
                    Some(0),
                    OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 99,
                                    local_hash: 2,
                                },
                                instantiation: 1,
                            },
                            link_name: entry_sym,
                        },
                        function: None,
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                ),
                op(Some(1), OpKind::Const(ConstTree::Str(lit_sym))),
                op(
                    Some(2),
                    OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 99,
                                    local_hash: 3,
                                },
                                instantiation: 1,
                            },
                            link_name: mid_sym,
                        },
                        function: None,
                        args: vec![ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(0))),
        );

        // `fat_entry()` is in `R_up` (triggers fat_str via ptr sub) and calls `shared_mid("hello")`.
        let fat_entry_fn = make_func(
            99,
            2,
            vec![],
            fb.usize_ty,
            vec![
                fb.ref_str_ty,
                fb.ptr_u8_ty,
                fb.usize_ty,
                fb.usize_ty,
                fb.unit_ty,
            ],
            vec![
                op(Some(0), OpKind::Const(ConstTree::Str(lit_sym))),
                op(
                    Some(1),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(1),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Binary {
                        op: BinaryOp::Sub,
                        l: ValueId(2),
                        r: ValueId(2),
                        ty: fb.usize_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 99,
                                    local_hash: 3,
                                },
                                instantiation: 1,
                            },
                            link_name: mid_sym,
                        },
                        function: None,
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(3))),
        );

        // `shared_mid(&str)` is called from both `main` (!R) and `fat_entry` (R_up), and calls
        // `shared_leaf(&str)` (which has NO direct caller in pure !R).
        let shared_mid_fn = make_func(
            99,
            3,
            vec![fb.ref_str_ty],
            fb.unit_ty,
            vec![fb.unit_ty],
            vec![op(
                Some(1),
                OpKind::Call {
                    callee: Callee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 99,
                                local_hash: 4,
                            },
                            instantiation: 1,
                        },
                        link_name: leaf_sym,
                    },
                    function: None,
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
            )],
            RTerm::Return(None),
        );

        let shared_leaf_fn = make_func(
            99,
            4,
            vec![fb.ref_str_ty],
            fb.unit_ty,
            vec![],
            vec![],
            RTerm::Return(None),
        );

        let (main_k, main_item, main_f) = fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &["fat_entry", "shared_mid"],
            main_fn,
        );
        let (entry_k, entry_item, entry_f) = fb.make_item(
            "fat_entry",
            "user",
            99,
            2,
            Linkage::internal(),
            &["shared_mid"],
            fat_entry_fn,
        );
        let (mid_k, mid_item, mid_f) = fb.make_item(
            "shared_mid",
            "user",
            99,
            3,
            Linkage::internal(),
            &["shared_leaf"],
            shared_mid_fn,
        );
        let (leaf_k, leaf_item, leaf_f) = fb.make_item(
            "shared_leaf",
            "user",
            99,
            4,
            Linkage::internal(),
            &[],
            shared_leaf_fn,
        );

        let mut table = BTreeMap::new();
        table.insert(main_k.clone(), main_item);
        table.insert(entry_k.clone(), entry_item);
        table.insert(mid_k.clone(), mid_item);
        table.insert(leaf_k.clone(), leaf_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(main_k, Ok(main_f));
        funcs.insert(entry_k.clone(), Ok(entry_f));
        funcs.insert(mid_k.clone(), Ok(mid_f));
        funcs.insert(leaf_k.clone(), Ok(leaf_f));

        let region = compute_fat_region_with_mode(
            &table,
            &funcs,
            &BTreeMap::new(),
            &crate::lower::js::unsize::VtableIndex::new(),
            &[],
            false,
            true,
            StrProvenanceMode::Auto,
        );
        assert!(region.enabled, "region should activate around fat_entry");
        assert!(region.fat_only.contains(&entry_k));
        assert!(
            region.shared_clones.contains(&mid_k),
            "shared_mid must be in shared_clones"
        );
        assert!(
            region.shared_clones.contains(&leaf_k),
            "shared_leaf (called only by shared_mid) must transitively enter shared_clones"
        );
        assert!(
            !region.fat_only.contains(&leaf_k),
            "shared_leaf must NOT be misclassified as fat_only"
        );
    }
}
