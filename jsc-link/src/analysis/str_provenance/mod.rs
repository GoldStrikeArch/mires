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

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;

use mires_jir_ssa::repr::{Func, ValueId};
use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::types::{RepresentationCandidate, TypeId, TypeKind, TypeTable};

use crate::analysis::byte_views::{collect_reachable_items, reachable_blocks};
use crate::analysis::reach;
use crate::analysis::std_index::StdCrateIndex;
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

use demand::{check_multi_leaf_string_provenance, detect_func_demands};
use summary::{compute_all_summaries, ActiveFunc, FuncFacts, SummaryTable};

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
    let debug = str_prov_debug_enabled();
    match mode {
        StrProvenanceMode::Fat => {
            if debug {
                eprintln!("[str-prov] forced fat_str=true via JSC_STR_PROVENANCE=fat");
            }
            return AnalysisState {
                plan: StrProvenancePlan::FatObserved {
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
                plan: StrProvenancePlan::Primitive,
                std_crate_ids: BTreeSet::new(),
                active_funcs: Vec::new(),
                host_delegated_funcs: Vec::new(),
                summaries: SummaryTable::empty(),
            };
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
    AnalysisState {
        plan,
        std_crate_ids,
        active_funcs,
        host_delegated_funcs,
        summaries,
    }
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
