//! Keeping a shared byte slice on a JS string requires two proofs. The callee
//! must preserve the read-only view, and each specialized caller must supply a
//! compatible backing string. When only some sites qualify, retarget those calls
//! to a clone and preserve the original ABI for the rest.

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlockId, RCallee, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::OriginId;
use mires_object::jir::semantic::{BodySemantic, DefinitionId, ItemId, TypeId};
use mires_object::jir::types::{IntWidth, TypeKind, TypeTable};
use mires_object::object::ItemKind;

use crate::item::{JsName, LinkItem, Linkage};
use crate::lower::js::byte_view_analysis::{
    analyze_with, func_may_have_byte_view_seed, is_immutable_byte_slice_pub,
    pre_probe_may_produce_byte_view_seed,
};
use crate::lower::js::{ByteView, ByteViewMode};
use crate::opts::Opts;
use crate::plan::abi_flat::{ByteStrParam, FlatParam, FlatReturnMode, FlatSig, PlannedAbi};
use crate::plan::names::NamePool;
use crate::ptr_key::TypeTableKey;

/// Maximum number of active/candidate [`ProbedFunc`] entries retained inside [`BstrPlanner`]
/// across Phases 0–3 to avoid redundant `optimize_for_probe` + `fuse::plan_raw` re-runs while
/// keeping peak memory strictly bounded on very large programs.
const MAX_CACHED_PROBES: usize = 512;

/// Which items lower under `StrWireRepr::HostUtf16` (skipping `byte_view_analysis` in Phase C).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum HostStrMask<'a> {
    #[default]
    None,
    WholeProgram,
    Partition(&'a BTreeSet<JsName>),
}

impl HostStrMask<'_> {
    #[inline]
    pub(crate) fn is_host(self, name: &JsName) -> bool {
        match self {
            Self::None => false,
            Self::WholeProgram => true,
            Self::Partition(items) => items.contains(name),
        }
    }
}

/// Read-only program inputs handed to [`augment_plan`].
pub(crate) struct BstrAugmentCx<'a, F> {
    pub table: &'a BTreeMap<JsName, LinkItem>,
    pub funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub opts: &'a Opts,
    pub excluded: &'a BTreeSet<ItemId>,
    pub ineligible: &'a BTreeSet<ItemId>,
    pub pinned_by_tracked_caller: &'a BTreeSet<ItemId>,
    pub fat_str: bool,
    pub host_str: HostStrMask<'a>,
}

/// Which `ByteStrParam` modes a `(callee, param_idx)` parameter safely accepts in the callee body,
/// replacing parallel `(safe_sub, safe_full)` sets.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ByteStrSafety {
    FullOnly,
    SubOnly,
    Both,
}

impl ByteStrSafety {
    #[inline]
    const fn supports_sub(self) -> bool {
        matches!(self, Self::SubOnly | Self::Both)
    }

    #[inline]
    const fn supports_full(self) -> bool {
        matches!(self, Self::FullOnly | Self::Both)
    }

    #[inline]
    const fn preferred_accept(self) -> ByteStrParam {
        match self {
            Self::SubOnly | Self::Both => ByteStrParam::Sub,
            Self::FullOnly => ByteStrParam::Full,
        }
    }

    #[inline]
    const fn without(self, mode: ByteStrParam) -> Option<Self> {
        match (self, mode) {
            (Self::Both, ByteStrParam::Sub) => Some(Self::FullOnly),
            (Self::Both, ByteStrParam::Full) => Some(Self::SubOnly),
            (Self::SubOnly, ByteStrParam::Sub) | (Self::FullOnly, ByteStrParam::Full) => None,
            (other, _) => Some(other),
        }
    }

    #[inline]
    const fn select_for_view(self, mode: ByteViewMode) -> Option<ByteStrParam> {
        match mode {
            ByteViewMode::FullSlice => Some(if self.supports_full() {
                ByteStrParam::Full
            } else {
                ByteStrParam::Sub
            }),
            ByteViewMode::VarSlice => Some(if self.supports_sub() {
                ByteStrParam::Sub
            } else {
                ByteStrParam::Full
            }),
            ByteViewMode::ThinPtr => None,
        }
    }
}

type SafetyMap = BTreeMap<(ItemId, usize), ByteStrSafety>;

/// How a candidate callee may be specialized in place vs cloned, replacing the correlated
/// `(abi_clone: Option<JsName>, in_place_eligible: bool)` pair.
enum CandidatePlacement {
    /// Cannot specialize in place (exported, ineligible, or pinned by a tracked caller).
    CloneOnly,
    /// Internal unpinned callee whose canonical body may be replaced directly in place.
    InPlaceCanonical,
    /// Callee already has a private `abi_flat` clone that may be specialized in place while
    /// retaining its canonical body.
    InPlaceAbiClone,
}

impl CandidatePlacement {
    #[inline]
    const fn in_place_eligible(&self) -> bool {
        matches!(self, Self::InPlaceCanonical | Self::InPlaceAbiClone)
    }

    #[inline]
    const fn replaces_canonical_when_in_place(&self) -> bool {
        matches!(self, Self::InPlaceCanonical)
    }
}

struct Candidate<'a> {
    name: JsName,
    item: ItemId,
    func: &'a Func,
    interns: &'a Interns,
    usize_ty: TypeId,
    byte_slice_params: Vec<(usize, TypeId)>,
    placement: CandidatePlacement,
}

struct ProbedFunc {
    scratch: Func,
    probe_plan: crate::lower::plan::Plan,
    /// Original `(CallSiteKey, callee_item)` indexed by stamped `op.origin.0`.
    orig_sites: Vec<(CallSiteKey, ItemId)>,
}

enum ProbedRef<'a> {
    Borrowed(&'a ProbedFunc),
    Owned(Box<ProbedFunc>),
}

impl std::ops::Deref for ProbedRef<'_> {
    type Target = ProbedFunc;

    #[inline]
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(probed) => probed,
            Self::Owned(probed) => probed,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum SliceViewMode {
    Full,
    Sub,
}

impl SliceViewMode {
    #[inline]
    const fn from_byte_view_mode(mode: ByteViewMode) -> Option<Self> {
        match mode {
            ByteViewMode::FullSlice => Some(Self::Full),
            ByteViewMode::VarSlice => Some(Self::Sub),
            ByteViewMode::ThinPtr => None,
        }
    }

    #[inline]
    const fn into_byte_view_mode(self) -> ByteViewMode {
        match self {
            Self::Full => ByteViewMode::FullSlice,
            Self::Sub => ByteViewMode::VarSlice,
        }
    }
}

struct CandSafetySummary {
    init_safety: BTreeMap<usize, ByteStrSafety>,
    deps: BTreeSet<(ItemId, usize)>,
}

struct CanonMatchedSite {
    site: CallSiteKey,
    callee: ItemId,
    ok_params: Vec<usize>,
}

enum CanonCallerSummary {
    Inert,
    Active {
        deps: BTreeSet<(ItemId, usize)>,
        demand_edges: BTreeSet<(ItemId, usize, SliceViewMode)>,
        sites: Vec<CanonMatchedSite>,
    },
}

/// Compact per-function summary extracted from a temporary [`ProbedFunc`] so cloned `Func`s and
/// `fuse::Plan`s are dropped inside each worker instead of retained across the whole program.
struct FuncSummary {
    item: ItemId,
    called_cands: BTreeSet<ItemId>,
    cand_safety: Option<CandSafetySummary>,
    canon_caller: CanonCallerSummary,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct CallSiteKey {
    block: RBlockId,
    op_idx: usize,
}

struct DirectCallSite {
    caller_name: JsName,
    site: CallSiteKey,
    tracked_caller: bool,
}

type SelectedMap = BTreeMap<ItemId, BTreeMap<usize, ByteStrParam>>;

struct ConsistencyMatches {
    canon_matches: BTreeMap<(JsName, CallSiteKey), ItemId>,
    clone_matches: BTreeMap<(ItemId, CallSiteKey), ItemId>,
    matched_by_callee_canon: BTreeMap<ItemId, BTreeSet<(JsName, CallSiteKey)>>,
    matched_by_callee_spec: BTreeMap<ItemId, BTreeSet<(ItemId, CallSiteKey)>>,
}

struct ConsistencySolution {
    selected: SelectedMap,
    in_place_set: BTreeSet<ItemId>,
    all_sites_by_callee: BTreeMap<ItemId, Vec<DirectCallSite>>,
    canon_matches: BTreeMap<(JsName, CallSiteKey), ItemId>,
    clone_matches: BTreeMap<(ItemId, CallSiteKey), ItemId>,
}

fn remove_selected_params(selected: &mut SelectedMap, drop_params: Vec<(ItemId, usize)>) {
    for (item, pos) in drop_params {
        if let Some(map) = selected.get_mut(&item) {
            map.remove(&pos);
            if map.is_empty() {
                selected.remove(&item);
            }
        }
    }
}

pub(crate) fn augment_plan<F: std::borrow::Borrow<Func> + Sync>(
    cx: BstrAugmentCx<'_, F>,
    pool: &mut NamePool,
    plan: &mut PlannedAbi,
) {
    if !cx.opts.is_optimized()
        || cx.fat_str
        || matches!(cx.host_str, HostStrMask::WholeProgram)
        || crate::link::is_chunked(cx.opts, cx.table)
    {
        return;
    }

    let mut planner = BstrPlanner::new(cx, plan);
    if planner.cands.is_empty() {
        return;
    }
    planner.scan_summaries();

    let safety = planner.solve_callee_safety_gfp();
    if safety.is_empty() {
        return;
    }

    let selected = planner.solve_demand_lfp(&safety);
    if selected.is_empty() {
        return;
    }

    let solution = planner.solve_consistency_fixpoint(selected);
    if solution.selected.is_empty() {
        return;
    }

    planner.commit_to_plan(solution, pool, plan);
}

struct BstrPlanner<'a, F> {
    cx: BstrAugmentCx<'a, F>,
    probe_opts: Opts,
    name_to_item: BTreeMap<JsName, ItemId>,
    interns_map: BTreeMap<JsName, &'a Interns>,
    abi_clone_by_source: BTreeMap<JsName, JsName>,
    cands: BTreeMap<ItemId, Candidate<'a>>,
    summaries: BTreeMap<JsName, FuncSummary>,
    probed_cache: BTreeMap<JsName, ProbedFunc>,
}

impl<'a, F: std::borrow::Borrow<Func> + Sync> BstrPlanner<'a, F> {
    fn new(cx: BstrAugmentCx<'a, F>, plan: &PlannedAbi) -> Self {
        let probe_opts = cx
            .opts
            .clone()
            .with_optimizer(cx.opts.optimizer().enabled());
        let mut planner = Self {
            cx,
            probe_opts,
            name_to_item: BTreeMap::new(),
            interns_map: BTreeMap::new(),
            abi_clone_by_source: BTreeMap::new(),
            cands: BTreeMap::new(),
            summaries: BTreeMap::new(),
            probed_cache: BTreeMap::new(),
        };
        planner.collect_candidates(plan);
        planner
    }

    /// 1. Collect all lowered candidate callees that take at least one immutable `&[u8]` param.
    fn collect_candidates(&mut self, plan: &PlannedAbi) {
        self.abi_clone_by_source = plan
            .clones()
            .iter()
            .map(|(clone, source)| (source.clone(), clone.clone()))
            .collect();

        let mut usize_ty_cache: BTreeMap<TypeTableKey<'a>, Option<TypeId>> = BTreeMap::new();
        for (name, res) in self.cx.funcs {
            let Ok(func) = res else { continue };
            let func: &'a Func = func.borrow();
            self.name_to_item.insert(name.clone(), func.item);
            let Some(link_item) = self.cx.table.get(name) else {
                continue;
            };
            let Some(interns) = link_item.jir.interns() else {
                continue;
            };
            self.interns_map.insert(name.clone(), interns);

            if self.cx.host_str.is_host(name)
                || self.cx.excluded.contains(&func.item)
                || func.blocks.is_empty()
            {
                continue;
            }
            if func.sig.abi.spread.is_some() || func.sig.abi.caller_location {
                continue;
            }
            if link_item.kind == ItemKind::Import {
                continue;
            }
            let semantic = link_item.jir.semantic();
            if !bstr_semantic_allowed(semantic) {
                continue;
            }
            let types = &interns.types;
            let byte_slice_params: Vec<(usize, TypeId)> = func
                .params()
                .iter()
                .enumerate()
                .filter_map(|(pos, &param)| {
                    let val = &func.values[param];
                    (val.carrier == Carrier::Baseline && is_immutable_byte_slice_pub(types, val.ty))
                        .then_some((pos, val.ty))
                })
                .collect();
            if byte_slice_params.is_empty() {
                continue;
            }
            let Some(usize_ty) = *usize_ty_cache
                .entry(TypeTableKey::of(types))
                .or_insert_with(|| find_usize_ty(types))
            else {
                continue;
            };

            let placement = if self.cx.pinned_by_tracked_caller.contains(&func.item) {
                CandidatePlacement::CloneOnly
            } else if self.abi_clone_by_source.contains_key(name) {
                CandidatePlacement::InPlaceAbiClone
            } else if link_item.linkage == Linkage::internal()
                && !self.cx.ineligible.contains(&func.item)
            {
                CandidatePlacement::InPlaceCanonical
            } else {
                CandidatePlacement::CloneOnly
            };

            self.cands.insert(
                func.item,
                Candidate {
                    name: name.clone(),
                    item: func.item,
                    func,
                    interns,
                    usize_ty,
                    byte_slice_params,
                    placement,
                },
            );
        }
    }

    fn probe_one(&self, name: &JsName) -> Option<(ProbedRef<'_>, &'a Interns)> {
        let &interns = self.interns_map.get(name)?;
        if let Some(cached) = self.probed_cache.get(name) {
            return Some((ProbedRef::Borrowed(cached), interns));
        }
        let func: &Func = self.cx.funcs.get(name)?.as_ref().ok()?.borrow();
        Some((
            ProbedRef::Owned(Box::new(probe_one_func(
                func,
                interns,
                &self.probe_opts,
                &self.cands,
            ))),
            interns,
        ))
    }

    /// Streams each candidate and non-inert direct caller through the intra-procedural probe
    /// optimizer in parallel, extracting compact summary facts and retaining up to
    /// [`MAX_CACHED_PROBES`] active/candidate [`ProbedFunc`]s so Phases 1–3 avoid redundant
    /// re-optimization.
    fn scan_summaries(&mut self) {
        let mut work: Vec<(&JsName, &Func, &Interns, bool)> = Vec::new();
        for (name, res) in self.cx.funcs {
            let Ok(func) = res else { continue };
            let func: &Func = func.borrow();
            if func.sig.abi.caller_location {
                continue;
            }
            let Some(&interns) = self.interns_map.get(name) else {
                continue;
            };
            let is_cand = self.cands.contains_key(&func.item);
            if !is_cand {
                let called_cands = collect_called_cands(func, &self.cands);
                if called_cands.is_empty() {
                    continue;
                }
                if self.cx.host_str.is_host(name)
                    || !pre_probe_may_produce_byte_view_seed(func, &interns.types, interns)
                {
                    self.summaries.insert(
                        name.clone(),
                        FuncSummary {
                            item: func.item,
                            called_cands,
                            cand_safety: None,
                            canon_caller: CanonCallerSummary::Inert,
                        },
                    );
                    continue;
                }
            }
            work.push((name, func, interns, is_cand));
        }
        // Probe largest functions first so dynamic work-stealing avoids tail-straggler stalls.
        work.sort_by(|a, b| {
            b.1.blocks
                .len()
                .cmp(&a.1.blocks.len())
                .then_with(|| a.0.cmp(b.0))
        });
        let cands = &self.cands;
        let probe_opts = &self.probe_opts;
        let host_str = self.cx.host_str;
        let entries = crate::par::map(&work, |&(name, func, interns, is_cand)| {
            let (scratch, orig_sites) = run_probe_optimizer(func, interns, probe_opts, cands);
            // Non-candidate callers whose post-probe IR has zero byte-view seeds under empty
            // `param_roots` are guaranteed `Inert` without inspecting `fuse::Plan`.
            if !is_cand && !func_may_have_byte_view_seed(&scratch, &interns.types, interns, &[]) {
                let called_cands = collect_called_cands(&scratch, cands);
                let item = scratch.item;
                drop(scratch);
                return (
                    name.clone(),
                    FuncSummary {
                        item,
                        called_cands,
                        cand_safety: None,
                        canon_caller: CanonCallerSummary::Inert,
                    },
                    None,
                );
            }
            let probe_plan =
                crate::lower::fuse::plan_raw(&scratch, None, &interns.types, interns, probe_opts);
            let probed = ProbedFunc {
                scratch,
                probe_plan,
                orig_sites,
            };
            let mut summary = summarize_probed_func(&probed, interns, cands);
            if host_str.is_host(name) {
                summary.canon_caller = CanonCallerSummary::Inert;
            }
            let keep_probe = summary
                .cand_safety
                .as_ref()
                .is_some_and(|cs| !cs.init_safety.is_empty())
                || matches!(summary.canon_caller, CanonCallerSummary::Active { .. });
            let kept = if keep_probe {
                Some(probed)
            } else {
                drop(probed);
                None
            };
            (name.clone(), summary, kept)
        });
        let mut kept: Vec<(JsName, ProbedFunc)> = Vec::new();
        for (name, summary, probed_opt) in entries {
            self.summaries.insert(name.clone(), summary);
            if let Some(probed) = probed_opt {
                kept.push((name, probed));
            }
        }
        if kept.len() > MAX_CACHED_PROBES {
            kept.sort_by(|a, b| {
                b.1.scratch
                    .blocks
                    .len()
                    .cmp(&a.1.scratch.blocks.len())
                    .then_with(|| a.0.cmp(&b.0))
            });
            kept.truncate(MAX_CACHED_PROBES);
        }
        for (name, probed) in kept {
            self.probed_cache.insert(name, probed);
        }
    }

    /// 2. Phase 1: Greatest fixpoint for callee safety (`ByteStrSafety`), seeded from each
    ///    candidate's optimistic Phase 0 summary and propagated along the reverse candidate
    ///    callgraph via a deterministic `BTreeSet` worklist.
    fn solve_callee_safety_gfp(&self) -> SafetyMap {
        let mut safety: SafetyMap = BTreeMap::new();
        let mut cand_callers_of: BTreeMap<ItemId, BTreeSet<ItemId>> = BTreeMap::new();
        for cand in self.cands.values() {
            let summary = &self.summaries[&cand.name];
            let cs = summary
                .cand_safety
                .as_ref()
                .expect("invariant: candidate has safety summary");
            for (&pos, &mode) in &cs.init_safety {
                safety.insert((cand.item, pos), mode);
            }
            for &callee in &summary.called_cands {
                cand_callers_of.entry(callee).or_default().insert(cand.item);
            }
        }

        // Only re-probe candidates that still have safe params AND whose optimistic Phase 0
        // `accepts` dependencies changed once initial per-candidate weakenings took effect.
        let mut dirty: BTreeSet<ItemId> = BTreeSet::new();
        for cand in self.cands.values() {
            let has_remaining = cand
                .byte_slice_params
                .iter()
                .any(|&(pos, _)| safety.contains_key(&(cand.item, pos)));
            if !has_remaining {
                continue;
            }
            let cs = self.summaries[&cand.name]
                .cand_safety
                .as_ref()
                .expect("invariant: candidate has safety summary");
            if cs
                .deps
                .iter()
                .any(|k| safety.get(k).map(|s| s.preferred_accept()) != Some(ByteStrParam::Sub))
            {
                dirty.insert(cand.item);
            }
        }

        while let Some(cand_item) = dirty.pop_first() {
            let cand = &self.cands[&cand_item];
            if !cand
                .byte_slice_params
                .iter()
                .any(|&(pos, _)| safety.contains_key(&(cand.item, pos)))
            {
                continue;
            }
            let (cand_probed, _) = self
                .probe_one(&cand.name)
                .expect("invariant: candidate func exists");
            let cand_scratch = &cand_probed.scratch;
            let cand_plan = Some(&cand_probed.probe_plan);

            let mut weaken: Vec<(usize, ByteStrParam)> = Vec::new();
            {
                let accepts = |op: &Op, arg_idx: usize| -> Option<ByteStrParam> {
                    let OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        semantic,
                        ..
                    } = &op.kind
                    else {
                        return None;
                    };
                    if semantic.is_host() {
                        return None;
                    }
                    safety
                        .get(&(*item, arg_idx))
                        .copied()
                        .map(ByteStrSafety::preferred_accept)
                };

                for (mode, expected) in [
                    (ByteStrParam::Sub, ByteViewMode::VarSlice),
                    (ByteStrParam::Full, ByteViewMode::FullSlice),
                ] {
                    let seeds: Vec<(usize, ByteStrParam)> = cand
                        .byte_slice_params
                        .iter()
                        .filter(|&&(pos, _)| {
                            safety.get(&(cand.item, pos)).is_some_and(|s| match mode {
                                ByteStrParam::Sub => s.supports_sub(),
                                ByteStrParam::Full => s.supports_full(),
                            })
                        })
                        .map(|&(pos, _)| (pos, mode))
                        .collect();
                    if seeds.is_empty() {
                        continue;
                    }
                    let views = analyze_with(
                        cand_scratch,
                        cand_plan,
                        &cand.interns.types,
                        cand.interns,
                        &seeds,
                        false,
                        &accepts,
                    );
                    for &(pos, _) in &seeds {
                        let param = cand_scratch.params()[pos];
                        if views.get(&param).map(|v| v.mode()) != Some(expected) {
                            weaken.push((pos, mode));
                        }
                    }
                }
            }
            drop(cand_probed);

            let mut changed_here = false;
            for (pos, mode) in weaken {
                let key = (cand.item, pos);
                if let Some(&cur) = safety.get(&key) {
                    let next = cur.without(mode);
                    if next != Some(cur) {
                        match next {
                            Some(updated) => {
                                safety.insert(key, updated);
                            }
                            None => {
                                safety.remove(&key);
                            }
                        }
                        changed_here = true;
                    }
                }
            }
            if changed_here {
                dirty.insert(cand_item);
                if let Some(callers) = cand_callers_of.get(&cand_item) {
                    dirty.extend(callers.iter().copied());
                }
            }
        }
        safety
    }

    fn apply_demand_edge(
        &self,
        callee: ItemId,
        arg_idx: usize,
        mode: SliceViewMode,
        safety: &SafetyMap,
        demand: &mut BTreeMap<(ItemId, usize), ByteStrParam>,
        dirty: &mut BTreeSet<JsName>,
    ) {
        let Some(callee_cand) = self.cands.get(&callee) else {
            return;
        };
        let key = (callee, arg_idx);
        let Some(&param_safety) = safety.get(&key) else {
            return;
        };
        let Some(desired) = param_safety.select_for_view(mode.into_byte_view_mode()) else {
            return;
        };
        let changed = match demand.get_mut(&key) {
            Some(cur) => {
                let joined = cur.join(desired);
                let next = if joined == ByteStrParam::Sub && !param_safety.supports_sub() {
                    ByteStrParam::Full
                } else {
                    joined
                };
                if next != *cur {
                    *cur = next;
                    true
                } else {
                    false
                }
            }
            None => {
                demand.insert(key, desired);
                true
            }
        };
        if changed {
            dirty.insert(callee_cand.name.clone());
        }
    }

    /// 3. Phase 2: Least fixpoint for caller provenance & mode (`Full` vs `Sub`), using a
    ///    deterministic `BTreeSet` dirty worklist and precomputed canonical summaries so inert
    ///    and dependency-invariant callers avoid re-probing.
    fn solve_demand_lfp(&self, safety: &SafetyMap) -> SelectedMap {
        let mut demand: BTreeMap<(ItemId, usize), ByteStrParam> = BTreeMap::new();
        let accepts_safe = |op: &Op, arg_idx: usize| -> Option<ByteStrParam> {
            let OpKind::Call {
                callee: RCallee::Direct { item, .. },
                semantic,
                ..
            } = &op.kind
            else {
                return None;
            };
            if semantic.is_host() {
                return None;
            }
            safety
                .get(&(*item, arg_idx))
                .copied()
                .map(ByteStrSafety::preferred_accept)
        };

        // Callers with `CanonCallerSummary::Inert` cannot produce demand with empty seeds;
        // candidate callers enter `dirty` on demand if a caller later seeds their parameters.
        let mut dirty: BTreeSet<JsName> = self
            .summaries
            .iter()
            .filter(|(_, summary)| {
                matches!(summary.canon_caller, CanonCallerSummary::Active { .. })
            })
            .map(|(name, _)| name.clone())
            .collect();

        while let Some(caller_name) = dirty.pop_first() {
            let Some(summary) = self.summaries.get(&caller_name) else {
                continue;
            };
            if summary.called_cands.is_empty() {
                continue;
            }
            let caller_seeds: Vec<(usize, ByteStrParam)> = self
                .cands
                .get(&summary.item)
                .map(|cand| {
                    cand.byte_slice_params
                        .iter()
                        .filter_map(|&(pos, _)| {
                            demand.get(&(summary.item, pos)).map(|&mode| (pos, mode))
                        })
                        .collect()
                })
                .unwrap_or_default();

            if caller_seeds.is_empty() {
                match &summary.canon_caller {
                    CanonCallerSummary::Inert => continue,
                    CanonCallerSummary::Active {
                        deps, demand_edges, ..
                    } if deps.iter().all(|k| {
                        safety.get(k).map(|s| s.preferred_accept()) == Some(ByteStrParam::Sub)
                    }) =>
                    {
                        for &(callee, arg_idx, mode) in demand_edges {
                            self.apply_demand_edge(
                                callee,
                                arg_idx,
                                mode,
                                safety,
                                &mut demand,
                                &mut dirty,
                            );
                        }
                        continue;
                    }
                    CanonCallerSummary::Active { .. } => {}
                }
            }

            let Some((probed_caller, caller_interns)) = self.probe_one(&caller_name) else {
                continue;
            };
            let caller_func = &probed_caller.scratch;
            let views = analyze_with(
                caller_func,
                Some(&probed_caller.probe_plan),
                &caller_interns.types,
                caller_interns,
                &caller_seeds,
                false,
                &accepts_safe,
            );
            if !views.is_empty() {
                for block in &caller_func.blocks {
                    for op in block.all_ops() {
                        let OpKind::Call {
                            callee: RCallee::Direct { item: callee, .. },
                            semantic,
                            args,
                            ..
                        } = &op.kind
                        else {
                            continue;
                        };
                        if semantic.is_host() {
                            continue;
                        }
                        for (arg_idx, &arg) in args.iter().enumerate() {
                            let Some(mode) = views
                                .get(&arg)
                                .and_then(|bv| SliceViewMode::from_byte_view_mode(bv.mode()))
                            else {
                                continue;
                            };
                            self.apply_demand_edge(
                                *callee,
                                arg_idx,
                                mode,
                                safety,
                                &mut demand,
                                &mut dirty,
                            );
                        }
                    }
                }
            }
            drop(probed_caller);
        }

        let mut selected: SelectedMap = BTreeMap::new();
        for ((item, pos), mode) in demand {
            selected.entry(item).or_default().insert(pos, mode);
        }
        selected
    }

    /// 4. Phase 3: Consistency fixpoint over selected callees, in-place vs clone decisions, and
    ///    matched call sites, streaming on-demand probes across workers without retaining any
    ///    `ProbedFunc` map.
    fn solve_consistency_fixpoint(&self, mut selected: SelectedMap) -> ConsistencySolution {
        let all_sites_by_callee = self.collect_all_direct_sites();
        let mut in_place_set: BTreeSet<ItemId>;
        let mut canon_matches: BTreeMap<(JsName, CallSiteKey), ItemId>;
        let mut clone_matches: BTreeMap<(ItemId, CallSiteKey), ItemId>;

        loop {
            // 4a. Re-verify every selected callee's body under ONLY `selected` callees.
            let to_remove_params = self.verify_selected_bodies(&selected);
            if !to_remove_params.is_empty() {
                remove_selected_params(&mut selected, to_remove_params);
                continue;
            }

            // 4b. Compute matched call sites in canonical bodies (no seeded params) AND in
            // specialized bodies (with `selected[caller]` seeded).
            let matches = self.collect_consistency_matches(&selected);
            canon_matches = matches.canon_matches;
            clone_matches = matches.clone_matches;

            // 4c. Maximal in-place set (greatest fixpoint).
            in_place_set = self.solve_in_place_gfp(
                &selected,
                &all_sites_by_callee,
                &matches.matched_by_callee_canon,
                &matches.matched_by_callee_spec,
            );

            // 4d. Prune any selected callee that is neither in-place nor has >= 1 matched site.
            let mut drop_callees = Vec::new();
            for &callee in selected.keys() {
                if in_place_set.contains(&callee) {
                    continue;
                }
                let has_canon_match = matches
                    .matched_by_callee_canon
                    .get(&callee)
                    .is_some_and(|s| !s.is_empty());
                let has_spec_match = matches
                    .matched_by_callee_spec
                    .get(&callee)
                    .is_some_and(|s| !s.is_empty());
                if !has_canon_match && !has_spec_match {
                    drop_callees.push(callee);
                }
            }
            if !drop_callees.is_empty() {
                for callee in drop_callees {
                    selected.remove(&callee);
                }
                continue;
            }

            // 4e. Re-verify every selected callee that calls a cloned selected callee under the
            // exact sites Phase C will retarget (`in_place_set` or `clone_matches`).
            let drop_params =
                self.verify_retargeted_bodies(&selected, &in_place_set, &clone_matches);
            if !drop_params.is_empty() {
                remove_selected_params(&mut selected, drop_params);
                continue;
            }
            break;
        }

        ConsistencySolution {
            selected,
            in_place_set,
            all_sites_by_callee,
            canon_matches,
            clone_matches,
        }
    }

    fn verify_selected_bodies(&self, selected: &SelectedMap) -> Vec<(ItemId, usize)> {
        let accepts_sel = |op: &Op, arg_idx: usize| -> Option<ByteStrParam> {
            let OpKind::Call {
                callee: RCallee::Direct { item, .. },
                semantic,
                ..
            } = &op.kind
            else {
                return None;
            };
            if semantic.is_host() {
                return None;
            }
            selected.get(item)?.get(&arg_idx).copied()
        };
        let sel_items: Vec<ItemId> = selected.keys().copied().collect();
        crate::par::map(&sel_items, |&item| {
            let params = &selected[&item];
            let cand = &self.cands[&item];
            let (cand_probed, _) = self
                .probe_one(&cand.name)
                .expect("invariant: selected candidate exists");
            let cand_scratch = &cand_probed.scratch;
            let seeds: Vec<(usize, ByteStrParam)> = params.iter().map(|(&p, &m)| (p, m)).collect();
            let views = analyze_with(
                cand_scratch,
                Some(&cand_probed.probe_plan),
                &cand.interns.types,
                cand.interns,
                &seeds,
                false,
                &accepts_sel,
            );
            let mut failed = Vec::new();
            for &(pos, mode) in &seeds {
                let param = cand_scratch.params()[pos];
                let expected = match mode {
                    ByteStrParam::Full => ByteViewMode::FullSlice,
                    ByteStrParam::Sub => ByteViewMode::VarSlice,
                };
                if views.get(&param).map(|v| v.mode()) != Some(expected) {
                    failed.push((item, pos));
                }
            }
            drop(cand_probed);
            failed
        })
        .into_iter()
        .flatten()
        .collect()
    }

    fn collect_consistency_matches(&self, selected: &SelectedMap) -> ConsistencyMatches {
        let accepts_sel = |op: &Op, arg_idx: usize| -> Option<ByteStrParam> {
            let OpKind::Call {
                callee: RCallee::Direct { item, .. },
                semantic,
                ..
            } = &op.kind
            else {
                return None;
            };
            if semantic.is_host() {
                return None;
            }
            selected.get(item)?.get(&arg_idx).copied()
        };

        let mut canon_matches: BTreeMap<(JsName, CallSiteKey), ItemId> = BTreeMap::new();
        let mut clone_matches: BTreeMap<(ItemId, CallSiteKey), ItemId> = BTreeMap::new();
        let mut matched_by_callee_canon: BTreeMap<ItemId, BTreeSet<(JsName, CallSiteKey)>> =
            BTreeMap::new();
        let mut matched_by_callee_spec: BTreeMap<ItemId, BTreeSet<(ItemId, CallSiteKey)>> =
            BTreeMap::new();

        let mut probe_tasks: Vec<(&JsName, ItemId, bool, bool)> = Vec::new();
        for (caller_name, summary) in &self.summaries {
            if summary.called_cands.is_empty() {
                continue;
            }
            let need_canon = match &summary.canon_caller {
                CanonCallerSummary::Inert => false,
                CanonCallerSummary::Active { deps, sites, .. } => {
                    let potential: Vec<(CallSiteKey, ItemId)> = sites
                        .iter()
                        .filter(|s| {
                            selected
                                .get(&s.callee)
                                .is_some_and(|req| req.keys().all(|p| s.ok_params.contains(p)))
                        })
                        .map(|s| (s.site, s.callee))
                        .collect();
                    if potential.is_empty() {
                        false
                    } else if deps.iter().all(|(c, p)| {
                        selected.get(c).and_then(|m| m.get(p)) == Some(&ByteStrParam::Sub)
                    }) {
                        for (site, callee) in potential {
                            canon_matches.insert((caller_name.clone(), site), callee);
                            matched_by_callee_canon
                                .entry(callee)
                                .or_default()
                                .insert((caller_name.clone(), site));
                        }
                        false
                    } else {
                        true
                    }
                }
            };
            let need_spec = selected.contains_key(&summary.item)
                && summary
                    .called_cands
                    .iter()
                    .any(|c| selected.contains_key(c));
            if need_canon || need_spec {
                probe_tasks.push((caller_name, summary.item, need_canon, need_spec));
            }
        }

        let probe_results = crate::par::map(
            &probe_tasks,
            |&(caller_name, caller_item, need_canon, need_spec)| {
                let Some((probed_caller, caller_interns)) = self.probe_one(caller_name) else {
                    return (caller_name, caller_item, Vec::new(), Vec::new());
                };
                let caller_func = &probed_caller.scratch;
                let canon = if need_canon {
                    let canon_views = analyze_with(
                        caller_func,
                        Some(&probed_caller.probe_plan),
                        &caller_interns.types,
                        caller_interns,
                        &[],
                        false,
                        &accepts_sel,
                    );
                    collect_matched_sites(&probed_caller, &canon_views, selected)
                } else {
                    Vec::new()
                };
                let spec = if need_spec {
                    if let Some(caller_params) = selected.get(&caller_item) {
                        let seeds: Vec<(usize, ByteStrParam)> =
                            caller_params.iter().map(|(&p, &m)| (p, m)).collect();
                        let spec_views = analyze_with(
                            caller_func,
                            Some(&probed_caller.probe_plan),
                            &caller_interns.types,
                            caller_interns,
                            &seeds,
                            false,
                            &accepts_sel,
                        );
                        collect_matched_sites(&probed_caller, &spec_views, selected)
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                drop(probed_caller);
                (caller_name, caller_item, canon, spec)
            },
        );
        for (caller_name, caller_item, canon, spec) in probe_results {
            for (site, callee) in canon {
                canon_matches.insert((caller_name.clone(), site), callee);
                matched_by_callee_canon
                    .entry(callee)
                    .or_default()
                    .insert((caller_name.clone(), site));
            }
            for (site, callee) in spec {
                clone_matches.insert((caller_item, site), callee);
                matched_by_callee_spec
                    .entry(callee)
                    .or_default()
                    .insert((caller_item, site));
            }
        }

        ConsistencyMatches {
            canon_matches,
            clone_matches,
            matched_by_callee_canon,
            matched_by_callee_spec,
        }
    }

    fn verify_retargeted_bodies(
        &self,
        selected: &SelectedMap,
        in_place_set: &BTreeSet<ItemId>,
        clone_matches: &BTreeMap<(ItemId, CallSiteKey), ItemId>,
    ) -> Vec<(ItemId, usize)> {
        // Selected callees that only call in-place or unselected callees already see identical
        // `accepts` behavior to step 4a.
        let check_items: Vec<ItemId> = selected
            .keys()
            .copied()
            .filter(|item| {
                let cand = &self.cands[item];
                self.summaries[&cand.name]
                    .called_cands
                    .iter()
                    .any(|c| selected.contains_key(c) && !in_place_set.contains(c))
            })
            .collect();
        crate::par::map(&check_items, |&item| {
            let params = &selected[&item];
            let cand = &self.cands[&item];
            let (cand_probed, _) = self
                .probe_one(&cand.name)
                .expect("invariant: selected candidate exists");
            let cand_scratch = &cand_probed.scratch;
            let accepts_actual = |op: &Op, arg_idx: usize| -> Option<ByteStrParam> {
                let OpKind::Call {
                    callee: RCallee::Direct { item: callee, .. },
                    semantic,
                    ..
                } = &op.kind
                else {
                    return None;
                };
                if semantic.is_host() {
                    return None;
                }
                let sidx = op.origin.0 as usize;
                let retargeted = in_place_set.contains(callee)
                    || cand_probed
                        .orig_sites
                        .get(sidx)
                        .is_some_and(|&(site, orig_callee)| {
                            orig_callee == *callee && clone_matches.contains_key(&(item, site))
                        });
                if !retargeted {
                    return None;
                }
                selected.get(callee)?.get(&arg_idx).copied()
            };
            let seeds: Vec<(usize, ByteStrParam)> = params.iter().map(|(&p, &m)| (p, m)).collect();
            let views = analyze_with(
                cand_scratch,
                Some(&cand_probed.probe_plan),
                &cand.interns.types,
                cand.interns,
                &seeds,
                false,
                &accepts_actual,
            );
            let mut failed = Vec::new();
            for &(pos, mode) in &seeds {
                let param = cand_scratch.params()[pos];
                let expected = match mode {
                    ByteStrParam::Full => ByteViewMode::FullSlice,
                    ByteStrParam::Sub => ByteViewMode::VarSlice,
                };
                if views.get(&param).map(|v| v.mode()) != Some(expected) {
                    failed.push((item, pos));
                }
            }
            drop(cand_probed);
            failed
        })
        .into_iter()
        .flatten()
        .collect()
    }

    fn collect_all_direct_sites(&self) -> BTreeMap<ItemId, Vec<DirectCallSite>> {
        let mut all_sites_by_callee: BTreeMap<ItemId, Vec<DirectCallSite>> = BTreeMap::new();
        for (caller_name, res) in self.cx.funcs {
            let Ok(caller_func) = res else { continue };
            let caller_func: &Func = caller_func.borrow();
            let tracked_caller = caller_func.sig.abi.caller_location;
            for (block_id, block) in caller_func.blocks.iter_enumerated() {
                for (op_idx, op) in block.all_ops().enumerate() {
                    if let OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        semantic,
                        ..
                    } = &op.kind
                    {
                        if !semantic.is_host() && self.cands.contains_key(item) {
                            all_sites_by_callee
                                .entry(*item)
                                .or_default()
                                .push(DirectCallSite {
                                    caller_name: caller_name.clone(),
                                    site: CallSiteKey {
                                        block: block_id,
                                        op_idx,
                                    },
                                    tracked_caller,
                                });
                        }
                    }
                }
            }
        }
        all_sites_by_callee
    }

    fn solve_in_place_gfp(
        &self,
        selected: &SelectedMap,
        all_sites_by_callee: &BTreeMap<ItemId, Vec<DirectCallSite>>,
        matched_by_callee_canon: &BTreeMap<ItemId, BTreeSet<(JsName, CallSiteKey)>>,
        matched_by_callee_spec: &BTreeMap<ItemId, BTreeSet<(ItemId, CallSiteKey)>>,
    ) -> BTreeSet<ItemId> {
        let mut in_place_set: BTreeSet<ItemId> = selected
            .keys()
            .copied()
            .filter(|id| self.cands[id].placement.in_place_eligible())
            .collect();
        loop {
            let before = in_place_set.len();
            let snap_in_place = in_place_set.clone();
            in_place_set.retain(|&callee| {
                let Some(sites) = all_sites_by_callee.get(&callee) else {
                    return false;
                };
                if sites.is_empty() {
                    return false;
                }
                sites.iter().all(|call_site| {
                    if call_site.tracked_caller {
                        return false;
                    }
                    let caller_item = self.name_to_item.get(&call_site.caller_name).copied();
                    // A caller replaces its canonical body iff it is in-place AND did NOT keep a
                    // canonical copy for `abi_flat`.
                    if let Some(cid) = caller_item.filter(|id| {
                        snap_in_place.contains(id)
                            && self.cands[id].placement.replaces_canonical_when_in_place()
                    }) {
                        matched_by_callee_spec
                            .get(&callee)
                            .is_some_and(|s| s.contains(&(cid, call_site.site)))
                    } else {
                        let canon_ok = matched_by_callee_canon.get(&callee).is_some_and(|s| {
                            s.contains(&(call_site.caller_name.clone(), call_site.site))
                        });
                        let spec_ok = match caller_item {
                            Some(cid) if selected.contains_key(&cid) => matched_by_callee_spec
                                .get(&callee)
                                .is_some_and(|s| s.contains(&(cid, call_site.site))),
                            _ => true,
                        };
                        canon_ok && spec_ok
                    }
                })
            });
            if in_place_set.len() == before {
                break;
            }
        }
        in_place_set
    }

    /// 5. Materialize selected in-place and cloned ByteStr specializations into `plan` via its
    ///    transactional mutation API.
    fn commit_to_plan(
        &self,
        solution: ConsistencySolution,
        pool: &mut NamePool,
        plan: &mut PlannedAbi,
    ) {
        let ConsistencySolution {
            selected,
            in_place_set,
            all_sites_by_callee,
            canon_matches,
            clone_matches,
        } = solution;

        let mut clone_info: BTreeMap<ItemId, (ItemId, JsName)> = BTreeMap::new();
        let mut next_synth_hash: u64 = 1;
        let existing_items: BTreeSet<ItemId> = self
            .cx
            .funcs
            .values()
            .filter_map(|r| r.as_ref().ok().map(|f| f.borrow().item))
            .chain(plan.flat_map().keys().copied())
            .collect();

        // Register in-place and cloned callees.
        for (&callee, params) in &selected {
            let cand = &self.cands[&callee];
            let mut sig = plan.flat_map().get(&callee).cloned().unwrap_or_else(|| {
                FlatSig::from_parts(
                    vec![None; cand.func.params().len()],
                    FlatReturnMode::Canonical,
                )
            });
            for (&pos, &mode) in params {
                let param_ty = cand.func.values[cand.func.params()[pos]].ty;
                sig.params[pos] = Some(FlatParam::byte_str_param(param_ty, cand.usize_ty, mode));
            }

            if in_place_set.contains(&callee) {
                plan.register_in_place_bstr(callee, &cand.name, sig);
            } else {
                let Ok(clone_name) = pool.alloc_native_version(cand.name.as_str()) else {
                    continue;
                };
                let synth_id = loop {
                    let id = ItemId {
                        definition: DefinitionId {
                            crate_id: u64::MAX - 1,
                            local_hash: next_synth_hash,
                        },
                        instantiation: 0,
                    };
                    next_synth_hash += 1;
                    if !existing_items.contains(&id) && !plan.flat_map().contains_key(&id) {
                        break id;
                    }
                };
                plan.register_clone_bstr(callee, &cand.name, clone_name.clone(), synth_id, sig);
                clone_info.insert(callee, (synth_id, clone_name));
            }
        }

        // 5a. Callers of in-place callees (canonical callers + pre-existing `abi_flat` clones +
        // ByteStr clones).
        for &callee in &in_place_set {
            if let Some(sites) = all_sites_by_callee.get(&callee) {
                for call_site in sites {
                    let caller_name = &call_site.caller_name;
                    plan.add_in_place_caller(callee, caller_name.clone());
                    if let Some(abi_clone) = self.abi_clone_by_source.get(caller_name) {
                        plan.add_in_place_caller(callee, abi_clone.clone());
                    }
                    if let Some(&caller_item) = self.name_to_item.get(caller_name) {
                        if let Some((_, caller_clone)) = clone_info.get(&caller_item) {
                            plan.add_in_place_caller(callee, caller_clone.clone());
                        }
                    }
                }
            }
        }

        // 5b. Canonical callers calling a cloned ByteStr callee at matched sites.
        for ((caller_name, site), callee) in &canon_matches {
            let Some(&(synth_id, ref clone_name)) = clone_info.get(callee) else {
                continue;
            };
            let caller_item = self.name_to_item.get(caller_name).copied();
            let replaced_canonical = caller_item.is_some_and(|id| {
                in_place_set.contains(&id)
                    && self.cands[&id].placement.replaces_canonical_when_in_place()
            });
            if replaced_canonical {
                continue;
            }
            plan.add_site_retarget(
                caller_name.clone(),
                site.block,
                site.op_idx,
                synth_id,
                clone_name.clone(),
            );

            // Mirror canonical site retargets onto a pre-existing `abi_flat` clone that is NOT
            // itself specialized by `bstr_abi`.
            if let Some(abi_clone) = self.abi_clone_by_source.get(caller_name) {
                let caller_is_bstr_in_place =
                    caller_item.is_some_and(|id| in_place_set.contains(&id));
                if !caller_is_bstr_in_place {
                    plan.add_site_retarget(
                        abi_clone.clone(),
                        site.block,
                        site.op_idx,
                        synth_id,
                        clone_name.clone(),
                    );
                }
            }
        }

        // 5c. Specialized callers calling a cloned ByteStr callee.
        for ((caller_item, site), callee) in &clone_matches {
            let Some(&(synth_id, ref clone_name)) = clone_info.get(callee) else {
                continue;
            };
            let caller_target_name = if in_place_set.contains(caller_item) {
                plan.target_name(*caller_item)
                    .cloned()
                    .unwrap_or_else(|| self.cands[caller_item].name.clone())
            } else if let Some((_, caller_clone)) = clone_info.get(caller_item) {
                caller_clone.clone()
            } else {
                continue;
            };
            plan.add_site_retarget(
                caller_target_name,
                site.block,
                site.op_idx,
                synth_id,
                clone_name.clone(),
            );
        }
    }
}

fn collect_called_cands(func: &Func, cands: &BTreeMap<ItemId, Candidate<'_>>) -> BTreeSet<ItemId> {
    let mut called_cands: BTreeSet<ItemId> = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { item, .. },
                semantic,
                ..
            } = &op.kind
            {
                if !semantic.is_host() && cands.contains_key(item) {
                    called_cands.insert(*item);
                }
            }
        }
    }
    called_cands
}

fn run_probe_optimizer(
    func: &Func,
    interns: &Interns,
    probe_opts: &Opts,
    cands: &BTreeMap<ItemId, Candidate<'_>>,
) -> (Func, Vec<(CallSiteKey, ItemId)>) {
    let mut scratch = func.clone();
    let orig_sites = stamp_candidate_call_sites(&mut scratch, cands);
    let mut stats = crate::opt::OptStats::default();
    if crate::opt::optimize_for_probe(
        &mut scratch,
        &interns.types,
        interns,
        probe_opts,
        &mut stats,
    )
    .is_err()
    {
        // Fall back to stamped un-optimized copy + slice_iter if probe opt declined.
        scratch = func.clone();
        let _ = stamp_candidate_call_sites(&mut scratch, cands);
        let _ = crate::opt::slice_iter::run(&mut scratch, &interns.types);
    }
    (scratch, orig_sites)
}

/// Runs the lane's intra-procedural probe optimizer on one function, stamping each direct call to
/// a candidate with its original `(block, op_idx)` in `op.origin`.
fn probe_one_func(
    func: &Func,
    interns: &Interns,
    probe_opts: &Opts,
    cands: &BTreeMap<ItemId, Candidate<'_>>,
) -> ProbedFunc {
    let (scratch, orig_sites) = run_probe_optimizer(func, interns, probe_opts, cands);
    let probe_plan =
        crate::lower::fuse::plan_raw(&scratch, None, &interns.types, interns, probe_opts);
    ProbedFunc {
        scratch,
        probe_plan,
        orig_sites,
    }
}

fn summarize_probed_func(
    probed: &ProbedFunc,
    interns: &Interns,
    cands: &BTreeMap<ItemId, Candidate<'_>>,
) -> FuncSummary {
    let called_cands = collect_called_cands(&probed.scratch, cands);
    let cand_safety = cands
        .get(&probed.scratch.item)
        .map(|cand| summarize_cand_safety(probed, cand, interns, cands));
    let canon_caller = if called_cands.is_empty() {
        CanonCallerSummary::Inert
    } else {
        summarize_canon_caller(probed, interns, cands)
    };
    FuncSummary {
        item: probed.scratch.item,
        called_cands,
        cand_safety,
        canon_caller,
    }
}

/// Computes a candidate's optimistic local safety fixpoint under `accepts_all_cands` and records
/// the exact `(callee, arg_idx)` pairs queried as accepted on the converged iteration.
fn summarize_cand_safety(
    probed: &ProbedFunc,
    cand: &Candidate<'_>,
    interns: &Interns,
    cands: &BTreeMap<ItemId, Candidate<'_>>,
) -> CandSafetySummary {
    let mut local_safety: BTreeMap<usize, ByteStrSafety> = cand
        .byte_slice_params
        .iter()
        .map(|&(pos, _)| (pos, ByteStrSafety::Both))
        .collect();
    let mut last_deps: BTreeSet<(ItemId, usize)>;
    loop {
        let deps_cell = std::cell::RefCell::new(BTreeSet::new());
        let accepts_all = |op: &Op, arg_idx: usize| -> Option<ByteStrParam> {
            let OpKind::Call {
                callee: RCallee::Direct { item, .. },
                semantic,
                ..
            } = &op.kind
            else {
                return None;
            };
            if semantic.is_host() {
                return None;
            }
            let callee_cand = cands.get(item)?;
            if callee_cand
                .byte_slice_params
                .iter()
                .any(|&(p, _)| p == arg_idx)
            {
                deps_cell.borrow_mut().insert((*item, arg_idx));
                Some(ByteStrParam::Sub)
            } else {
                None
            }
        };

        let mut weaken: Vec<(usize, ByteStrParam)> = Vec::new();
        for (mode, expected) in [
            (ByteStrParam::Sub, ByteViewMode::VarSlice),
            (ByteStrParam::Full, ByteViewMode::FullSlice),
        ] {
            let seeds: Vec<(usize, ByteStrParam)> = cand
                .byte_slice_params
                .iter()
                .filter(|&&(pos, _)| {
                    local_safety.get(&pos).is_some_and(|s| match mode {
                        ByteStrParam::Sub => s.supports_sub(),
                        ByteStrParam::Full => s.supports_full(),
                    })
                })
                .map(|&(pos, _)| (pos, mode))
                .collect();
            if seeds.is_empty() {
                continue;
            }
            let views = analyze_with(
                &probed.scratch,
                Some(&probed.probe_plan),
                &interns.types,
                interns,
                &seeds,
                false,
                &accepts_all,
            );
            for &(pos, _) in &seeds {
                let param = probed.scratch.params()[pos];
                if views.get(&param).map(|v| v.mode()) != Some(expected) {
                    weaken.push((pos, mode));
                }
            }
        }

        let mut changed = false;
        for (pos, mode) in weaken {
            if let Some(&cur) = local_safety.get(&pos) {
                let next = cur.without(mode);
                if next != Some(cur) {
                    match next {
                        Some(updated) => {
                            local_safety.insert(pos, updated);
                        }
                        None => {
                            local_safety.remove(&pos);
                        }
                    }
                    changed = true;
                }
            }
        }
        last_deps = deps_cell.into_inner();
        if !changed || local_safety.is_empty() {
            break;
        }
    }
    if local_safety.is_empty() {
        last_deps.clear();
    }
    CandSafetySummary {
        init_safety: local_safety,
        deps: last_deps,
    }
}

/// Computes a caller's optimistic canonical (`seeds = &[]`) summary under `accepts_all_cands`.
/// Because `analyze_with` is monotone in `call_accepts`, any caller with zero candidate-arg slice
/// views under `accepts_all_cands` is permanently [`CanonCallerSummary::Inert`] across Phases 2–3.
fn summarize_canon_caller(
    probed: &ProbedFunc,
    interns: &Interns,
    cands: &BTreeMap<ItemId, Candidate<'_>>,
) -> CanonCallerSummary {
    let deps_cell = std::cell::RefCell::new(BTreeSet::new());
    let accepts_all = |op: &Op, arg_idx: usize| -> Option<ByteStrParam> {
        let OpKind::Call {
            callee: RCallee::Direct { item, .. },
            semantic,
            ..
        } = &op.kind
        else {
            return None;
        };
        if semantic.is_host() {
            return None;
        }
        let callee_cand = cands.get(item)?;
        if callee_cand
            .byte_slice_params
            .iter()
            .any(|&(p, _)| p == arg_idx)
        {
            deps_cell.borrow_mut().insert((*item, arg_idx));
            Some(ByteStrParam::Sub)
        } else {
            None
        }
    };

    let views = analyze_with(
        &probed.scratch,
        Some(&probed.probe_plan),
        &interns.types,
        interns,
        &[],
        false,
        &accepts_all,
    );
    if views.is_empty() {
        return CanonCallerSummary::Inert;
    }

    let mut demand_edges: BTreeSet<(ItemId, usize, SliceViewMode)> = BTreeSet::new();
    let mut site_ok_params: Vec<Option<BTreeSet<usize>>> = vec![None; probed.orig_sites.len()];
    for block in &probed.scratch.blocks {
        for op in block.all_ops() {
            let OpKind::Call {
                callee: RCallee::Direct { item: callee, .. },
                semantic,
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            if semantic.is_host() {
                continue;
            }
            let Some(callee_cand) = cands.get(callee) else {
                continue;
            };
            for &(pos, _) in &callee_cand.byte_slice_params {
                if let Some(mode) = args
                    .get(pos)
                    .and_then(|arg| views.get(arg))
                    .and_then(|bv| SliceViewMode::from_byte_view_mode(bv.mode()))
                {
                    demand_edges.insert((*callee, pos, mode));
                }
            }
            let sidx = op.origin.0 as usize;
            let Some(&(_, orig_callee)) = probed.orig_sites.get(sidx) else {
                continue;
            };
            if orig_callee != *callee {
                continue;
            }
            let op_ok: BTreeSet<usize> = callee_cand
                .byte_slice_params
                .iter()
                .filter_map(|&(pos, _)| {
                    args.get(pos)
                        .and_then(|arg| views.get(arg))
                        .and_then(|bv| SliceViewMode::from_byte_view_mode(bv.mode()))
                        .map(|_| pos)
                })
                .collect();
            site_ok_params[sidx] = Some(match site_ok_params[sidx].take() {
                None => op_ok,
                Some(prev) => prev.intersection(&op_ok).copied().collect(),
            });
        }
    }

    let sites: Vec<CanonMatchedSite> = site_ok_params
        .into_iter()
        .enumerate()
        .filter_map(|(sidx, opt_ok)| {
            let ok = opt_ok?;
            if ok.is_empty() {
                return None;
            }
            let (site, callee) = probed.orig_sites[sidx];
            Some(CanonMatchedSite {
                site,
                callee,
                ok_params: ok.into_iter().collect(),
            })
        })
        .collect();

    if demand_edges.is_empty() && sites.is_empty() {
        return CanonCallerSummary::Inert;
    }
    CanonCallerSummary::Active {
        deps: deps_cell.into_inner(),
        demand_edges,
        sites,
    }
}

/// Stamps every direct call to a candidate in `scratch` with its sequential index in `op.origin`
/// (and `u32::MAX` on all other ops), returning the indexed `(CallSiteKey, callee_item)` table.
fn stamp_candidate_call_sites(
    scratch: &mut Func,
    cands: &BTreeMap<ItemId, Candidate<'_>>,
) -> Vec<(CallSiteKey, ItemId)> {
    let mut orig_sites = Vec::new();
    for (block_id, block) in scratch.blocks.iter_enumerated_mut() {
        for (op_idx, mut op) in block.all_ops_mut().enumerate() {
            if let OpKind::Call {
                callee: RCallee::Direct { item, .. },
                semantic,
                ..
            } = &op.kind
            {
                let item = *item;
                if !semantic.is_host() && cands.contains_key(&item) {
                    let site_idx = orig_sites.len() as u32;
                    orig_sites.push((
                        CallSiteKey {
                            block: block_id,
                            op_idx,
                        },
                        item,
                    ));
                    *op.origin_mut() = OriginId(site_idx);
                    continue;
                }
            }
            *op.origin_mut() = OriginId(u32::MAX);
        }
    }
    orig_sites
}

/// Collects every original call site `(CallSiteKey, callee)` in `probed_caller` whose arguments
/// satisfy every ByteStr parameter required by `selected[callee]` under `views`.
fn collect_matched_sites(
    probed_caller: &ProbedFunc,
    views: &BTreeMap<ValueId, ByteView>,
    selected: &SelectedMap,
) -> Vec<(CallSiteKey, ItemId)> {
    if views.is_empty() {
        return Vec::new();
    }
    let mut site_ok: Vec<Option<bool>> = vec![None; probed_caller.orig_sites.len()];
    for block in &probed_caller.scratch.blocks {
        for op in block.all_ops() {
            let OpKind::Call {
                callee: RCallee::Direct { item: callee, .. },
                semantic,
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            if semantic.is_host() {
                continue;
            }
            let Some(req_params) = selected.get(callee) else {
                continue;
            };
            let sidx = op.origin.0 as usize;
            let Some(&(_, orig_callee)) = probed_caller.orig_sites.get(sidx) else {
                continue;
            };
            if orig_callee != *callee {
                continue;
            }
            let all_match = req_params.keys().all(|&pos| {
                args.get(pos)
                    .and_then(|arg| views.get(arg))
                    .is_some_and(|bv| {
                        matches!(bv.mode(), ByteViewMode::FullSlice | ByteViewMode::VarSlice)
                    })
            });
            site_ok[sidx] = Some(site_ok[sidx].unwrap_or(true) && all_match);
        }
    }
    site_ok
        .into_iter()
        .enumerate()
        .filter(|&(_, ok)| ok == Some(true))
        .map(|(sidx, _)| probed_caller.orig_sites[sidx])
        .collect()
}

fn bstr_semantic_allowed(semantic: Option<BodySemantic>) -> bool {
    !matches!(
        semantic,
        Some(
            BodySemantic::DropGlue { .. }
                | BodySemantic::PanicImpl
                | BodySemantic::JsExport
                | BodySemantic::JsExportUnchecked
                | BodySemantic::JsExportOut
                | BodySemantic::JsMarshalToJs
                | BodySemantic::JsMarshalFromJs
                | BodySemantic::JsCodecToJs
                | BodySemantic::JsCodecFromJs
        )
    ) && !matches!(
        semantic,
        Some(BodySemantic::Standard(operation))
            if crate::lower::semantic_ops::fmt_kernel::is_format_machinery(operation)
                || crate::lower::semantic_ops::num::is_float_from_str(operation)
                || matches!(
                    operation,
                    mires_object::jir::semantic::StandardOperation::SliceSort
                        | mires_object::jir::semantic::StandardOperation::SliceSortCmp
                )
                || operation.is_typed_heap()
                || operation.is_str()
    )
}

fn find_usize_ty(table: &TypeTable) -> Option<TypeId> {
    table.iter().find_map(|d| {
        matches!(
            d.kind,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            }
        )
        .then_some(d.id)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::item::{ItemMap, LinkJir};
    use mires_jir_ssa::repr::{FuncBuilder, Proj, RTerm, Root};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::StrId;
    use mires_object::jir::origin::{CallerLocation, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, BinaryOp, Body, CallSemantic, CastKind, ConstTree, FnBody,
        Signature, Terminator,
    };
    use mires_object::jir::summary::{ItemClass, ItemSummary, PhysicalSummary};
    use mires_object::jir::types::{IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor};

    struct TestTypes {
        interns: Interns,
        t_u8: TypeId,
        t_ref_slice_u8: TypeId,
        t_ref_str: TypeId,
        t_ref_u8: TypeId,
    }

    fn make_test_types() -> TestTypes {
        let mut interns = Interns::default();
        let t_u8 = TypeId(10);
        let t_usize = TypeId(11);
        let t_slice_u8 = TypeId(12);
        let t_ref_slice_u8 = TypeId(13);
        let t_str = TypeId(14);
        let t_ref_str = TypeId(15);
        let t_ref_u8 = TypeId(16);

        interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                byte_element: true,
                shape: mires_object::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                ..JsFacts::plain(t_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_usize,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_usize)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_u8,
            name: None,
            kind: TypeKind::Slice(t_u8),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_slice_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_slice_u8,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_slice_u8,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_ref_slice_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_str,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_ref_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_u8,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_u8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_ref_u8)
            },
        });
        TestTypes {
            interns,
            t_u8,
            t_ref_slice_u8,
            t_ref_str,
            t_ref_u8,
        }
    }

    fn item_id(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

    fn mk_link_item(
        name: &str,
        id: ItemId,
        sig: Signature,
        exported: bool,
        refs: &[&str],
        shared: &std::sync::Arc<Interns>,
    ) -> LinkItem {
        let linkage = if exported {
            Linkage::exported(name.into())
        } else {
            Linkage::internal()
        };
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
            zombies: Vec::new(),
            linkage,
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            synthesized: None,
            jir: LinkJir::from_decoded(summary, body, OriginTable::empty(StrId(0)), shared.clone()),
        }
    }

    fn mk_forward_fn(
        id: ItemId,
        sig: Signature,
        param_ty: TypeId,
        ret_ty: TypeId,
        callee: ItemId,
        callee_name: StrId,
    ) -> Func {
        let mut b = FuncBuilder::new(id, sig);
        let s = b.param(param_ty, OriginId(0));
        let v = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee,
                    link_name: callee_name,
                },
                args: vec![s],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            ret_ty,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
        b.finish()
    }

    fn mk_str_bytes_call(
        b: &mut FuncBuilder,
        tt: &TestTypes,
        lit: StrId,
        callee: ItemId,
        callee_name: StrId,
    ) -> ValueId {
        let s = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Str(lit)))),
            tt.t_ref_str,
            OriginId(0),
        );
        let bs = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s,
                from: tt.t_ref_str,
                to: tt.t_ref_slice_u8,
            },
            tt.t_ref_slice_u8,
            OriginId(0),
        );
        b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee,
                    link_name: callee_name,
                },
                args: vec![bs],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            tt.t_u8,
            OriginId(0),
        )
    }

    #[test]
    fn streaming_summaries_propagate_multihop_safety_and_demand_fixpoints() {
        let mut tt = make_test_types();
        let s_leaf = tt.interns.intern_str("leaf");
        let s_mid = tt.interns.intern_str("mid");
        let s_top = tt.interns.intern_str("top");
        let s_escape = tt.interns.intern_str("escape");
        let s_bad_caller = tt.interns.intern_str("bad_caller");
        let s_lit = tt.interns.intern_str("hello");

        let id_leaf = item_id(1001);
        let id_mid = item_id(1002);
        let id_top = item_id(1003);
        let id_escape = item_id(1004);
        let id_bad_caller = item_id(1005);
        let id_entry = item_id(1006);
        let id_inert_caller = item_id(1007);

        let sig_slice_u8 = Signature {
            arguments: vec![tt.t_ref_slice_u8],
            result: tt.t_u8,
            abi: AbiSignature::default(),
        };

        // `leaf(s: &[u8]) -> u8`: reads `s[0]` (safe ByteStr leaf).
        let f_leaf = {
            let mut b = FuncBuilder::new(id_leaf, sig_slice_u8.clone());
            let s = b.param(tt.t_ref_slice_u8, OriginId(0));
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 0,
                            min_length: 1,
                            from_end: false,
                        },
                    ],
                    mutable: false,
                },
                tt.t_ref_u8,
                OriginId(0),
            );
            let v = b.op(FuncBuilder::ENTRY, OpKind::Deref(r), tt.t_u8, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
            b.finish()
        };

        // 3-hop safe chain: `top -> mid -> leaf`.
        let f_mid = mk_forward_fn(
            id_mid,
            sig_slice_u8.clone(),
            tt.t_ref_slice_u8,
            tt.t_u8,
            id_leaf,
            s_leaf,
        );
        let f_top = mk_forward_fn(
            id_top,
            sig_slice_u8.clone(),
            tt.t_ref_slice_u8,
            tt.t_u8,
            id_mid,
            s_mid,
        );

        // `escape(s: &[u8]) -> &[u8]`: returns `s` directly (escapes, so unsafe in Phase 1).
        let f_escape = {
            let sig = Signature {
                arguments: vec![tt.t_ref_slice_u8],
                result: tt.t_ref_slice_u8,
                abi: AbiSignature::default(),
            };
            let mut b = FuncBuilder::new(id_escape, sig);
            let s = b.param(tt.t_ref_slice_u8, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
            b.finish()
        };

        // `bad_caller(s: &[u8]) -> u8`: forwards `s` to `escape(s)` (optimistically safe in
        // Phase 0 until Phase 1 GFP weakens `escape` and propagates to `bad_caller`).
        let f_bad_caller = {
            let mut b = FuncBuilder::new(id_bad_caller, sig_slice_u8.clone());
            let s = b.param(tt.t_ref_slice_u8, OriginId(0));
            let _escaped = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id_escape,
                        link_name: s_escape,
                    },
                    args: vec![s],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                tt.t_ref_slice_u8,
                OriginId(0),
            );
            let z = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                tt.t_u8,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(z)));
            b.finish()
        };

        // `entry() -> u8`: active non-candidate caller feeding `"hello".as_bytes()` to `top` and
        // `bad_caller`.
        let f_entry = {
            let sig = Signature {
                arguments: Vec::new(),
                result: tt.t_u8,
                abi: AbiSignature::default(),
            };
            let mut b = FuncBuilder::new(id_entry, sig);
            let r1 = mk_str_bytes_call(&mut b, &tt, s_lit, id_top, s_top);
            let r2 = mk_str_bytes_call(&mut b, &tt, s_lit, id_bad_caller, s_bad_caller);
            let sum = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: r1,
                    r: r2,
                    ty: tt.t_u8,
                },
                tt.t_u8,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
            b.finish()
        };

        // `inert_caller(raw: &[u8]) -> u8`: exported caller with no `&str`-backed views calling
        // `leaf(raw)`, forcing `leaf` to stay cloned while `top`/`mid` specialize in place.
        let f_inert_caller = mk_forward_fn(
            id_inert_caller,
            sig_slice_u8,
            tt.t_ref_slice_u8,
            tt.t_u8,
            id_leaf,
            s_leaf,
        );

        let shared = std::sync::Arc::new(tt.interns);
        let mut table = BTreeMap::new();
        for (name, id, func, exported, refs) in [
            ("leaf", id_leaf, &f_leaf, false, &[][..]),
            ("mid", id_mid, &f_mid, false, &["leaf"][..]),
            ("top", id_top, &f_top, false, &["mid"][..]),
            ("escape", id_escape, &f_escape, false, &[][..]),
            (
                "bad_caller",
                id_bad_caller,
                &f_bad_caller,
                false,
                &["escape"][..],
            ),
            (
                "entry",
                id_entry,
                &f_entry,
                true,
                &["top", "bad_caller"][..],
            ),
            (
                "inert_caller",
                id_inert_caller,
                &f_inert_caller,
                true,
                &["leaf"][..],
            ),
        ] {
            table.insert(
                JsName::new(name.to_owned()),
                mk_link_item(name, id, func.sig.clone(), exported, refs, &shared),
            );
        }

        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for (name, func) in [
            ("leaf", f_leaf),
            ("mid", f_mid),
            ("top", f_top),
            ("escape", f_escape),
            ("bad_caller", f_bad_caller),
            ("entry", f_entry),
            ("inert_caller", f_inert_caller),
        ] {
            funcs.insert(JsName::new(name.to_owned()), Ok(func));
        }

        let opts = Opts::default().with_optimized();
        let empty = BTreeSet::new();
        // Exclude `inert_caller` from candidates so it exercises the non-candidate inert caller path.
        let excluded = BTreeSet::from([id_inert_caller]);
        let cx = BstrAugmentCx {
            table: &table,
            funcs: &funcs,
            opts: &opts,
            excluded: &excluded,
            ineligible: &empty,
            pinned_by_tracked_caller: &empty,
            fat_str: false,
            host_str: HostStrMask::None,
        };

        let mut planner = BstrPlanner::new(cx, &PlannedAbi::default());
        planner.scan_summaries();
        assert!(matches!(
            planner.summaries[&JsName::new("inert_caller".to_owned())].canon_caller,
            CanonCallerSummary::Inert
        ));
        assert!(matches!(
            planner.summaries[&JsName::new("entry".to_owned())].canon_caller,
            CanonCallerSummary::Active { .. }
        ));

        let safety = planner.solve_callee_safety_gfp();
        assert!(safety.contains_key(&(id_leaf, 0)));
        assert!(safety.contains_key(&(id_mid, 0)));
        assert!(safety.contains_key(&(id_top, 0)));
        assert!(!safety.contains_key(&(id_escape, 0)));
        assert!(
            !safety.contains_key(&(id_bad_caller, 0)),
            "GFP must propagate safety weakening from `escape` to `bad_caller`"
        );

        let selected = planner.solve_demand_lfp(&safety);
        assert!(selected.contains_key(&id_top));
        assert!(selected.contains_key(&id_mid));
        assert!(selected.contains_key(&id_leaf));
        assert!(!selected.contains_key(&id_bad_caller));

        let solution = planner.solve_consistency_fixpoint(selected);
        assert!(solution.in_place_set.contains(&id_top));
        assert!(solution.in_place_set.contains(&id_mid));
        assert!(
            !solution.in_place_set.contains(&id_leaf),
            "`leaf` has an unmatched call from `inert_caller` so it must clone instead of specializing in place"
        );

        let mut pool = NamePool::from_table(&table);
        let mut planned = PlannedAbi::default();
        planner.commit_to_plan(solution, &mut pool, &mut planned);
        assert!(planned.flat_map().contains_key(&id_top));
        assert!(planned.flat_map().contains_key(&id_mid));
        assert!(
            !planned.flat_map().contains_key(&id_leaf),
            "cloned `leaf` keeps its canonical ABI while allocating a synthetic clone"
        );
        assert!(planned.clones().values().any(|src| src.as_str() == "leaf"));

        // Verify `probed_cache` retained only active/candidate entries (never `escape` or
        // `inert_caller`) and that clearing the cache produces an identical `PlannedAbi`.
        assert!(!planner.probed_cache.contains_key("escape"));
        assert!(!planner.probed_cache.contains_key("inert_caller"));
        assert!(planner.probed_cache.contains_key("entry"));
        assert!(planner.probed_cache.contains_key("leaf"));
        planner.probed_cache.clear();
        let safety_uncached = planner.solve_callee_safety_gfp();
        let selected_uncached = planner.solve_demand_lfp(&safety_uncached);
        let solution_uncached = planner.solve_consistency_fixpoint(selected_uncached);
        let mut pool_uncached = NamePool::from_table(&table);
        let mut planned_uncached = PlannedAbi::default();
        planner.commit_to_plan(solution_uncached, &mut pool_uncached, &mut planned_uncached);
        assert_eq!(planned.flat_map(), planned_uncached.flat_map());
        assert_eq!(planned.clones(), planned_uncached.clones());
        for name in table.keys() {
            assert_eq!(
                planned.caller_site_retargets(name),
                planned_uncached.caller_site_retargets(name)
            );
        }
    }

    fn mk_leaf_read_first_byte_fn(id: ItemId, tt: &TestTypes) -> Func {
        let sig = Signature {
            arguments: vec![tt.t_ref_slice_u8],
            result: tt.t_u8,
            abi: AbiSignature::default(),
        };
        let mut b = FuncBuilder::new(id, sig);
        let s = b.param(tt.t_ref_slice_u8, OriginId(0));
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(s),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 1,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            tt.t_ref_u8,
            OriginId(0),
        );
        let v = b.op(FuncBuilder::ENTRY, OpKind::Deref(r), tt.t_u8, OriginId(0));
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
        b.finish()
    }

    fn mk_const_slice_caller_fn(
        id: ItemId,
        tt: &TestTypes,
        t_pair: Option<TypeId>,
        bytes: &[u8],
        callee: ItemId,
        callee_name: StrId,
    ) -> Func {
        let sig = Signature {
            arguments: Vec::new(),
            result: tt.t_u8,
            abi: AbiSignature::default(),
        };
        let elems: Vec<ConstTree> = bytes
            .iter()
            .map(|&ch| ConstTree::Scalar {
                bits: u128::from(ch),
                width: IntWidth::W8,
            })
            .collect();
        let slice_tree = ConstTree::Reference(Box::new(ConstTree::Slice(elems)));
        let mut b = FuncBuilder::new(id, sig);
        let bs = match t_pair {
            None => b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(slice_tree),
                tt.t_ref_slice_u8,
                OriginId(0),
            ),
            Some(pair_ty) => {
                let pair = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Aggregate(vec![
                        slice_tree,
                        ConstTree::Scalar {
                            bits: 1,
                            width: IntWidth::W8,
                        },
                    ])),
                    pair_ty,
                    OriginId(0),
                );
                b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Field {
                        base: pair,
                        variant: None,
                        field: 0,
                    },
                    tt.t_ref_slice_u8,
                    OriginId(0),
                )
            }
        };
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee,
                    link_name: callee_name,
                },
                args: vec![bs],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            tt.t_u8,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        b.finish()
    }

    #[test]
    fn const_ref_slice_caller_fails_closed_in_prefilter_and_matches_uncached_plan() {
        let mut tt = make_test_types();
        let t_pair = TypeId(20);
        tt.interns.types.insert(TypeDescriptor {
            id: t_pair,
            name: None,
            kind: TypeKind::Tuple(vec![tt.t_ref_slice_u8, tt.t_u8]),
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: mires_object::jir::types::JsShape::PositionalFields(IndexVec::from(vec![
                    mires_object::jir::types::FieldDescriptor {
                        key: mires_object::jir::types::FieldKey::Index(0),
                        ty: tt.t_ref_slice_u8,
                        offset: 0,
                    },
                    mires_object::jir::types::FieldDescriptor {
                        key: mires_object::jir::types::FieldKey::Index(1),
                        ty: tt.t_u8,
                        offset: 8,
                    },
                ])),
                ..JsFacts::plain(t_pair)
            },
        });
        let s_leaf = tt.interns.intern_str("leaf_const");
        let id_leaf = item_id(2001);
        let id_direct_caller = item_id(2002);
        let id_nested_caller = item_id(2003);
        let id_inert_caller = item_id(2004);

        let sig_slice_u8 = Signature {
            arguments: vec![tt.t_ref_slice_u8],
            result: tt.t_u8,
            abi: AbiSignature::default(),
        };

        let f_leaf = mk_leaf_read_first_byte_fn(id_leaf, &tt);
        // Direct `ConstTree::Reference(Slice(..))` and nested `ConstTree::Aggregate` callers.
        let f_direct_caller =
            mk_const_slice_caller_fn(id_direct_caller, &tt, None, b"hi", id_leaf, s_leaf);
        let f_nested_caller =
            mk_const_slice_caller_fn(id_nested_caller, &tt, Some(t_pair), b"z", id_leaf, s_leaf);

        // Inert non-candidate caller excluded from candidates.
        let f_inert_caller = mk_forward_fn(
            id_inert_caller,
            sig_slice_u8,
            tt.t_ref_slice_u8,
            tt.t_u8,
            id_leaf,
            s_leaf,
        );

        let shared = std::sync::Arc::new(tt.interns);
        let mut table = BTreeMap::new();
        for (name, id, func, exported, refs) in [
            ("leaf_const", id_leaf, &f_leaf, false, &[][..]),
            (
                "direct_caller",
                id_direct_caller,
                &f_direct_caller,
                true,
                &["leaf_const"][..],
            ),
            (
                "nested_caller",
                id_nested_caller,
                &f_nested_caller,
                true,
                &["leaf_const"][..],
            ),
            (
                "inert_caller",
                id_inert_caller,
                &f_inert_caller,
                true,
                &["leaf_const"][..],
            ),
        ] {
            table.insert(
                JsName::new(name.to_owned()),
                mk_link_item(name, id, func.sig.clone(), exported, refs, &shared),
            );
        }

        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for (name, func) in [
            ("leaf_const", f_leaf),
            ("direct_caller", f_direct_caller),
            ("nested_caller", f_nested_caller),
            ("inert_caller", f_inert_caller),
        ] {
            funcs.insert(JsName::new(name.to_owned()), Ok(func));
        }

        let opts = Opts::default().with_optimized();
        let empty = BTreeSet::new();
        let excluded = BTreeSet::from([id_inert_caller]);
        let make_cx = || BstrAugmentCx {
            table: &table,
            funcs: &funcs,
            opts: &opts,
            excluded: &excluded,
            ineligible: &empty,
            pinned_by_tracked_caller: &empty,
            fat_str: false,
            host_str: HostStrMask::None,
        };

        // Run with cached probes + pre-filter.
        let mut planner_cached = BstrPlanner::new(make_cx(), &PlannedAbi::default());
        planner_cached.scan_summaries();
        assert!(matches!(
            planner_cached.summaries[&JsName::new("direct_caller".to_owned())].canon_caller,
            CanonCallerSummary::Active { .. }
        ));
        assert!(matches!(
            planner_cached.summaries[&JsName::new("nested_caller".to_owned())].canon_caller,
            CanonCallerSummary::Active { .. }
        ));
        assert!(matches!(
            planner_cached.summaries[&JsName::new("inert_caller".to_owned())].canon_caller,
            CanonCallerSummary::Inert
        ));
        let mut pool_cached = NamePool::from_table(&table);
        let mut plan_cached = PlannedAbi::default();
        let safety = planner_cached.solve_callee_safety_gfp();
        let selected = planner_cached.solve_demand_lfp(&safety);
        let solution = planner_cached.solve_consistency_fixpoint(selected);
        planner_cached.commit_to_plan(solution, &mut pool_cached, &mut plan_cached);

        // Both `direct_caller` and `nested_caller` must retarget their calls to the ByteStr clone.
        assert!(plan_cached
            .clones()
            .values()
            .any(|src| src.as_str() == "leaf_const"));
        assert!(plan_cached
            .caller_site_retargets(&JsName::new("direct_caller".to_owned()))
            .is_some());
        assert!(plan_cached
            .caller_site_retargets(&JsName::new("nested_caller".to_owned()))
            .is_some());
        assert!(plan_cached
            .caller_site_retargets(&JsName::new("inert_caller".to_owned()))
            .is_none());

        // Compare against completely uncached, unfiltered full probing.
        let mut planner_full = BstrPlanner::new(make_cx(), &PlannedAbi::default());
        for (name, res) in &funcs {
            let Ok(func) = res else { continue };
            let interns = planner_full.interns_map[name];
            let probed =
                probe_one_func(func, interns, &planner_full.probe_opts, &planner_full.cands);
            let summary = summarize_probed_func(&probed, interns, &planner_full.cands);
            planner_full.summaries.insert(name.clone(), summary);
        }
        assert!(planner_full.probed_cache.is_empty());
        let mut pool_full = NamePool::from_table(&table);
        let mut plan_full = PlannedAbi::default();
        let safety_full = planner_full.solve_callee_safety_gfp();
        let selected_full = planner_full.solve_demand_lfp(&safety_full);
        let solution_full = planner_full.solve_consistency_fixpoint(selected_full);
        planner_full.commit_to_plan(solution_full, &mut pool_full, &mut plan_full);

        assert_eq!(plan_cached.flat_map(), plan_full.flat_map());
        assert_eq!(plan_cached.clones(), plan_full.clones());
        for name in table.keys() {
            assert_eq!(
                plan_cached.caller_site_retargets(name),
                plan_full.caller_site_retargets(name)
            );
        }
    }
}
